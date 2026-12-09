import asyncio
import contextlib
import json
import os
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4

import httpx
import pytest
from openai import BadRequestError
from temporalio.exceptions import ActivityError, ApplicationError, RetryState
from temporalio.testing import ActivityEnvironment

from app.core.config import settings
from app.core.migrate import apply_migrations
from app.main import app
from app.schemas import CardDraft, CritiqueReport, SupplierFacts
from app.services import pipeline, structured
from app.services.card_facts import verify_source_facts
from app.temporal import activities, workflows
from app.temporal.client import connect
from app.temporal_worker import main as run_worker

FACTS = SupplierFacts(product_name="Бас").model_dump_json()
DRAFT = CardDraft(title="Бас", description="Гриф: сквозной").model_dump_json()


POWER_SOURCE = "Блендер. Мощность — 800 Вт, только в турборежиме."


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", [0.1, 0.6])
@pytest.mark.parametrize("supplier_text, field, value", [
    ("текст", None, None),
    (POWER_SOURCE, None, None),
    (POWER_SOURCE, "characteristics", "900 Вт, только в турборежиме"),
    (POWER_SOURCE, "characteristics", "800 Вт"),
    (POWER_SOURCE, "description", "800 Вт"),
], ids=["empty", "supported", "invented-power", "lost-field-condition", "lost-description-condition"])
async def test_cards_and_jobs_verify_power_claims(database, monkeypatch, threshold, supplier_text, field, value):
    temporal_host = os.getenv("HEXLET_TEST_TEMPORAL_HOST")
    if not temporal_host:
        pytest.skip("Для сквозного теста нужен HEXLET_TEST_TEMPORAL_HOST")

    apply_migrations(database)
    monkeypatch.setattr(settings, "temporal_host", temporal_host)
    monkeypatch.setattr(settings, "temporal_task_queue", f"test-text-card-{uuid4().hex}")
    monkeypatch.setattr(settings, "card_confidence_threshold", threshold)
    agents = []
    proposed = SupplierFacts(product_name="Блендер", characteristics={"Мощность": "800 Вт", "Питание": "220 В"})

    async def proposed_facts(agent, _prompt, **_kwargs):
        agents.append(agent.name)
        if agent.name == "Critic":
            return CritiqueReport(verdict="approve")
        return proposed

    async def structured_reply(_prompt, _schema, _deadline):
        agents.append("StructuredGenerator")
        verified = verify_source_facts(supplier_text, proposed)
        reply = structured.build_card(verified).model_dump()
        if field == "characteristics":
            reply[field]["Мощность"] = value
        elif field == "description":
            reply[field] = f"Мощность: {value}"
        return json.dumps(reply, ensure_ascii=False)

    monkeypatch.setattr(pipeline, "run_agent", proposed_facts)
    monkeypatch.setattr(structured.llm, "run_structured", structured_reply)
    client = await connect()
    worker = asyncio.create_task(run_worker())
    handle = None
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            body = {"supplier_text": supplier_text}
            sync = await api.post("/cards", json=body)
            if field:
                assert sync.status_code == 502, sync.text
                assert "Critic" not in agents
            else:
                assert sync.status_code == 200, sync.text
                card = sync.json()
                if supplier_text == POWER_SOURCE:
                    assert card["characteristics"] == {"Мощность": "800 Вт, только в турборежиме"}
                    assert any("только в турборежиме" in item["quote"] for item in card["sources"])
                    assert 0.1 <= card["confidence"] < 0.6
                else:
                    assert card["characteristics"] == {} and card["sources"] == []
                    assert card["confidence"] == 0 and card["missing_fields"]
                    assert agents == ["Extractor"]
                assert ("Critic" in agents) == (card["confidence"] >= threshold)
            agents.clear()
            response = await api.post("/jobs", json=body)
            assert response.status_code == 202, response.text
            job_id = response.json()["id"]
            handle = client.get_workflow_handle(f"card-job-{job_id}")
            async with asyncio.timeout(30):
                while True:
                    state = (await api.get(f"/jobs/{job_id}")).raise_for_status().json()
                    if state["status"] in {"awaiting_approval", "done", "approved", "rejected", "failed"}:
                        break
                    await asyncio.sleep(0.1)

            if field:
                assert state["status"] == "rejected", state
                assert state["result"] is None
                assert await asyncio.wait_for(handle.result(), 15) is None
                assert "Critic" not in agents
                return

            assert state["status"] == "awaiting_approval", state
            card = state["result"]
            assert card == sync.json()
            assert ("Critic" in agents) == (card["confidence"] >= threshold)

            response = await api.post(f"/workflows/{handle.id}/request-changes")
            assert response.status_code == 200, response.text
            await asyncio.wait_for(handle.result(), 15)
            final = (await api.get(f"/jobs/{job_id}")).raise_for_status().json()
            assert final["status"] == "rejected" and final["result"] == card
    finally:
        try:
            if handle and (await handle.describe()).status.name == "RUNNING":
                await handle.terminate(reason="Тест текстовой карточки завершён")
        finally:
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker


@pytest.fixture
def execution(monkeypatch):
    subject = workflows.JobCardWorkflow()
    writes = []
    calls = []
    reports = []

    async def execute(stage, *, args, **options):
        if stage is activities.write_job_status:
            writes.append(tuple(args))
        else:
            assert options["start_to_close_timeout"] == timedelta(seconds=390)
            assert options["heartbeat_timeout"] == timedelta(seconds=15)
            assert options["retry_policy"].maximum_attempts == 2
            calls.append((stage, tuple(args)))
        if stage is activities.extract_activity:
            return FACTS
        if stage is activities.generate_structured_activity:
            response = reports[0]
            if isinstance(response, ActivityError):
                raise response
            return json.dumps({"confidence": reports.pop(0), "schema_version": 2})
        if stage is activities.generate_activity:
            return DRAFT
        if stage is activities.critique_activity:
            report = reports.pop(0)
            if isinstance(report, Exception):
                raise report
            return report.model_dump_json()
        return None

    monkeypatch.setattr(workflows.workflow, "execute_activity", execute)
    return subject, writes, calls, reports


@pytest.mark.asyncio
@pytest.mark.parametrize("first, repeated, expected", [
    ("approve", "request_changes", "approved"),
    ("request_changes", "approve", "rejected"),
])
async def test_job_workflow_reworks_and_preserves_first_human_signal(monkeypatch, execution, first, repeated, expected):
    subject, writes, calls, reports = execution
    reports.extend([
        CritiqueReport(verdict="regenerate", issues=["Уточни порядок"]),
        CritiqueReport(verdict="approve"),
    ])

    async def wait_for_decision(ready):
        assert subject.current_status() == "awaiting_approval"
        assert not ready()
        getattr(subject, first)()
        getattr(subject, repeated)()
        assert ready()

    monkeypatch.setattr(workflows.workflow, "wait_condition", wait_for_decision)

    assert await subject.run("job-1", "Бас", 390) == DRAFT
    assert subject.current_status() == expected
    assert [state for _, _, state, *_ in writes] == [
        "extracting", "generating", "critiquing", "regenerating",
        "generating", "critiquing", "awaiting_approval", expected,
    ]
    assert [rev for _, rev, *_ in writes] == list(range(1, 9))
    assert [items[3] for items in writes if items[2] == "generating"] == [1, 2]
    assert [args[1] and json.loads(args[1]) for stage, args in calls if stage is activities.generate_activity] == [
        None, ["Уточни порядок"],
    ]
    assert [stage for stage, _ in calls].count(activities.extract_activity) == 1
    assert writes[-1][3:5] == (2, DRAFT)


@pytest.mark.asyncio
async def test_job_workflow_rejects_after_three_rounds_even_with_an_early_approval(execution):
    subject, writes, calls, reports = execution
    reports.extend(CritiqueReport(verdict="regenerate") for _ in range(3))
    subject.approve()

    assert await subject.run("job-1", "Бас", 390) == DRAFT
    assert subject.current_status() == "rejected"
    assert sum(stage is activities.generate_activity for stage, _ in calls) == 3
    assert "awaiting_approval" not in [row[2] for row in writes]
    assert writes[-1][2:5] == ("rejected", 3, DRAFT)


@pytest.mark.asyncio
async def test_job_workflow_records_model_failure(execution):
    subject, writes, _, reports = execution
    reports.append(ActivityError(
        "Этап завершился с ошибкой", scheduled_event_id=1, started_event_id=2,
        identity="worker", activity_type="critique_activity", activity_id="3",
        retry_state=RetryState.NON_RETRYABLE_FAILURE,
    ))

    with pytest.raises(ActivityError):
        await subject.run("job-1", "Бас", 390)

    assert subject.current_status() == "failed"
    assert writes[-1][2:5] == ("failed", 1, DRAFT)


@pytest.mark.asyncio
async def test_activity_marks_permanent_provider_error_non_retryable(monkeypatch):
    async def extract(_supplier_text):
        request = httpx.Request("POST", "http://localhost/v1/chat/completions")
        response = httpx.Response(400, request=request)
        raise BadRequestError("Постоянная ошибка", response=response, body=None)

    monkeypatch.setattr(pipeline, "extract", extract)
    environment = ActivityEnvironment()
    environment.info = replace(environment.info, heartbeat_timeout=timedelta(seconds=15))

    with pytest.raises(ApplicationError) as error:
        await environment.run(activities.extract_activity, "Бас")

    assert error.value.non_retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("confidence,run_critic", [(0, False), (0.2, False), (0.6, True), (1, True)])
async def test_new_workflow_gates_review_and_uses_strict_threshold(monkeypatch, execution, confidence, run_critic):
    subject, writes, calls, reports = execution
    reports.extend([confidence, CritiqueReport(verdict="approve")])
    subject.approve()

    async def review(condition):
        assert subject.can_accept_decision()
        assert not condition()
        subject.request_changes()
        assert not subject.can_accept_decision()
        subject.approve()
        assert condition()

    monkeypatch.setattr(workflows.workflow, "wait_condition", review)
    await subject.run("job-1", "Бас", 390, 0.6)

    assert (activities.critique_activity in [stage for stage, _ in calls]) is run_critic
    assert writes[-2][2] == "awaiting_approval"
    assert writes[-1][2] == "rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,final", [
    (structured.UNVERIFIED_FACTS, "rejected"),
    (structured.INVALID_RESPONSE, "failed"),
])
async def test_unsafe_or_exhausted_draft_never_waits_for_approval(execution, reason, final):
    subject, writes, _, reports = execution
    error = ActivityError(
        "Этап завершился", scheduled_event_id=1, started_event_id=2,
        identity="worker", activity_type="generate_structured_activity", activity_id="3",
        retry_state=RetryState.NON_RETRYABLE_FAILURE,
    )
    error.__cause__ = ApplicationError("Тестовая ошибка", type=reason, non_retryable=True)
    reports.append(error)
    if final == "rejected":
        assert await subject.run("job-1", "Бас", 390, 0.6) is None
    else:
        with pytest.raises(ActivityError):
            await subject.run("job-1", "Бас", 390, 0.6)
    assert writes[-1][2] == final
    assert "awaiting_approval" not in [row[2] for row in writes]
    assert writes[-1][4] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error_class,expected_type", [
    (structured.StructuredOutputError, structured.INVALID_RESPONSE),
    (structured.CardFactsError, structured.UNVERIFIED_FACTS),
])
async def test_new_activity_does_not_restart_the_repair_cycle(monkeypatch, error_class, expected_type):
    async def generate(*_args, **_kwargs):
        raise error_class("Ошибка проверочного сценария")

    monkeypatch.setattr(structured, "generate_structured", generate)
    environment = ActivityEnvironment()
    environment.info = replace(environment.info, heartbeat_timeout=timedelta(seconds=15))

    with pytest.raises(ApplicationError) as error:
        await environment.run(activities.generate_structured_activity, FACTS)

    assert error.value.non_retryable and error.value.type == expected_type
