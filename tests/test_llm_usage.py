import json
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from agents import Agent
from openai import APITimeoutError
from psycopg import OperationalError
from structlog.contextvars import bound_contextvars

from app.core.config import ModelRate, settings
from app.core.db import connection
from app.core.migrate import apply_migrations
from app.eval_cards import usage_for
from app.llm import client, usage
from app.services import pipeline


def test_cost_uses_decimal_and_distinguishes_missing_usage():
    rate = ModelRate(input_per_million="2.15", output_per_million="8.70")
    assert usage.cost_usd(rate, 18, 2) == Decimal("0.00005610")
    assert usage.cost_usd(rate, 0, 0) == Decimal(0)
    assert usage.cost_usd(rate, None, 2) is None
    assert usage.cost_usd(None, 18, 2) is None


@pytest.mark.asyncio
async def test_aux_calls_track_retry_and_all_provider_responses(database, monkeypatch):
    apply_migrations(database)
    monkeypatch.setattr(settings, "llm_aux_model", "small")
    monkeypatch.setattr(settings, "llm_rates", {"small": ModelRate(input_per_million=2, output_per_million=5)})
    monkeypatch.setattr(settings, "llm_max_retries", 2)
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    sent = []

    async def provider(_client, request, **_kwargs):
        sent.append(json.loads(request.content)["model"])
        if len(sent) == 1:
            raise httpx.ReadTimeout("Таймаут провайдера", request=request)
        body = {"usage": {"prompt_tokens": 18, "completion_tokens": 2}} if len(sent) == 2 else {}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(usage.DefaultAsyncHttpxClient, "send", provider)
    async with usage.MeteredHttpClient() as http:
        async def run(agent, prompt):
            url = "http://model.test/v1/chat/completions"
            try:
                await http.post(url, json={"model": agent.model})
            except httpx.ReadTimeout as error:
                raise APITimeoutError(request=error.request) from error
            await http.post(url, json={"model": agent.model})
            return SimpleNamespace(final_output="ok")

        monkeypatch.setattr(client.Runner, "run", run)
        original = Agent(name="test", model="main")
        with bound_contextvars(request_id="request-x", job_id="job-x"):
            assert await client.run_agent(original, "test", role="aux") == "ok"

    assert sent == ["small", "small", "small"]
    assert original.model == "main"
    with connection() as conn:
        assert conn.execute(
            """
            SELECT request_id, job_id, model, role, input_tokens, output_tokens, cost_usd, outcome
            FROM llm_usage ORDER BY id
            """,
        ).fetchall() == [
            ("request-x", "job-x", "small", "aux", None, None, None, "error"),
            ("request-x", "job-x", "small", "aux", 18, 2, Decimal("0.000046"), "response"),
            ("request-x", "job-x", "small", "aux", None, None, None, "response"),
        ]
    aggregate = json.loads(json.dumps(usage_for("job-x")))[0]
    assert aggregate.pop("duration_ms") >= 0
    assert aggregate == {
        "model": "small", "role": "aux", "calls": 3, "input_tokens": 18, "output_tokens": 2,
        "unknown_cost": 2, "known_cost_usd": "0.000046",
    }


@pytest.mark.asyncio
async def test_usage_write_error_does_not_repeat_model(monkeypatch):
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    count = 0

    async def run(agent, prompt):
        nonlocal count
        count += 1
        usage.calls.get().append(usage.ModelCall("main", 1, 2, 50, "response", datetime.now(UTC)))
        return SimpleNamespace(final_output="ok")

    async def fail(_rows):
        raise OperationalError("База недоступна")

    monkeypatch.setattr(client.Runner, "run", run)
    monkeypatch.setattr(usage, "_write_rows", fail)
    assert await client.run_agent(Agent(name="test", model="main"), "test") == "ok"
    assert count == 1


@pytest.mark.asyncio
async def test_extractor_routes_to_aux(monkeypatch):
    async def run(agent, prompt):
        assert agent.name == "Extractor"
        assert agent.model == "aux-for-test"
        return SimpleNamespace(final_output='{"product_name":"Блендер","characteristics":{}}')

    monkeypatch.setattr(settings, "llm_aux_model", "aux-for-test")
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    monkeypatch.setattr(client.Runner, "run", run)
    assert (await pipeline.extract("Блендер")).product_name == "Блендер"


@pytest.mark.asyncio
async def test_slow_usage_write_keeps_completed_card_in_http_and_temporal(monkeypatch):
    import asyncio
    from dataclasses import replace
    from datetime import timedelta
    from unittest.mock import AsyncMock

    from structlog.testing import capture_logs
    from temporalio.testing import ActivityEnvironment

    from app.main import app
    from app.schemas import CritiqueReport, SupplierFacts
    from app.services.structured import build_card
    from app.temporal.activities import generate_structured_activity

    facts = SupplierFacts(product_name="Чайник тестовый", characteristics={"Мощность": "2200 Вт"},
                          evidence={"Мощность": "Мощность 2200 Вт"})
    expected = build_card(facts)
    finished = []

    async def writer(_rows):
        try:
            await asyncio.Event().wait()
        finally:
            finished.append(True)

    async def run(_agent, _prompt):
        usage.calls.get().append(usage.ModelCall("main", 1, 2, 1, "response", datetime.now(UTC)))
        return SimpleNamespace(final_output=expected.model_dump_json())

    model = AsyncMock(side_effect=run)
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    monkeypatch.setattr(settings, "llm_timeout_s", .10)
    monkeypatch.setattr(usage, "WRITE_TIMEOUT_S", .25)
    monkeypatch.setattr(usage, "_write_rows", writer)
    monkeypatch.setattr(client.Runner, "run", model)
    monkeypatch.setattr(pipeline, "extract_verified", AsyncMock(return_value=facts))
    monkeypatch.setattr(pipeline, "critique", AsyncMock(return_value=CritiqueReport(verdict="approve")))

    with capture_logs() as logs:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as http:
            response = await http.post("/cards", json={"supplier_text": "Тест"})
        assert response.status_code == 200 and response.json() == expected.model_dump()
        assert model.await_count == 1

        environment = ActivityEnvironment()
        environment.info = replace(
            environment.info, start_to_close_timeout=timedelta(seconds=2), heartbeat_timeout=timedelta(seconds=1),
        )
        result = await environment.run(generate_structured_activity, facts.model_dump_json())
        assert json.loads(result) == expected.model_dump()

    assert model.await_count == 2 and len(finished) == 2
    assert sum(event["event"] == "llm_usage_write_failed" for event in logs) == 2


@pytest.mark.asyncio
async def test_usage_concurrent_writes_preserve_all_results(monkeypatch):
    import asyncio

    from structlog.testing import capture_logs

    tasks_ready = asyncio.Event()
    release = asyncio.Event()
    writes = 0

    async def writer(_rows):
        nonlocal writes
        writes += 1
        if writes == 3:
            tasks_ready.set()
        await release.wait()

    async def run(_agent, _prompt):
        usage.calls.get().append(usage.ModelCall("main", 1, 2, 1, "response", datetime.now(UTC)))
        return SimpleNamespace(final_output="ok")

    monkeypatch.setattr(client, "setup_llm", lambda: None)
    monkeypatch.setattr(client.Runner, "run", run)
    monkeypatch.setattr(usage, "_write_rows", writer)
    agent = Agent(name="test", model="main")

    with capture_logs() as logs:
        pending = [asyncio.create_task(client.run_agent(agent, "test")) for _ in range(3)]
        try:
            await asyncio.wait_for(tasks_ready.wait(), timeout=1)
            assert writes == 3
        finally:
            release.set()
            assert await asyncio.gather(*pending) == ["ok"] * 3
    assert [event["event"] for event in logs].count("llm_call") == 3


@pytest.mark.asyncio
async def test_usage_lock_timeout_releases_capacity_and_recording_recovers(database):
    from structlog.testing import capture_logs

    apply_migrations(database)
    call = usage.ModelCall("main", 1, 2, 1, "response", datetime.now(UTC))
    with capture_logs() as logs, bound_contextvars(job_id="lock-test"):
        with connection() as conn, conn.transaction():
            conn.execute("LOCK TABLE llm_usage IN ACCESS EXCLUSIVE MODE")
            await usage.record_calls([call], "main")
        await usage.record_calls([call], "main")

    assert any(event["event"] == "llm_usage_write_failed" and event["error_type"] == "LockNotAvailable"
               for event in logs)
    with connection() as conn:
        assert conn.execute("SELECT job_id, input_tokens, output_tokens FROM llm_usage").fetchall() == [
            ("lock-test", 1, 2),
        ]


@pytest.mark.asyncio
async def test_usage_retries_only_known_rollbacks(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    call = usage.ModelCall("main", 1, 2, 1, "response", datetime.now(UTC))
    for failure in (usage.PoolTimeout(), usage.LockNotAvailable(), OperationalError(), asyncio.CancelledError()):
        write = AsyncMock(side_effect=[failure, None])
        monkeypatch.setattr(usage, "_write_rows", write)
        if isinstance(failure, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await usage.record_calls([call], "main")
        else:
            await usage.record_calls([call], "main")
        if isinstance(failure, (usage.PoolTimeout, usage.LockNotAvailable)):
            assert write.await_count == 2 and write.await_args_list[0] == write.await_args_list[1]
        else:
            assert write.await_count == 1
