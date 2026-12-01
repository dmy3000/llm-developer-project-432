import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from uuid import uuid4

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from kombu.exceptions import OperationalError
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core.config import settings
from app.core.db import close_pool, connection, pool
from app.core.migrate import apply_migrations
from app.repositories import jobs as jobs_repo
from app.routers import jobs
from app.schemas import CardDraft, CritiqueReport, SupplierFacts
from app.workers import tasks
from app.workers.execution import ExecutionLost, acquire_execution, execution_connection


@pytest.fixture
def client(monkeypatch):
    database_url = os.getenv("HEXLET_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Для тестов jobs нужен HEXLET_TEST_DATABASE_URL")

    schema = f"test_jobs_{uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            monkeypatch.setattr(
                settings, "database_url", make_conninfo(database_url, options=f"-c search_path={schema}")
            )
            apply_migrations(settings.database_url)
            app = FastAPI()
            app.include_router(jobs.router)
            with TestClient(app) as http:
                yield http
        finally:
            close_pool()
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_parallel_requests_publish_once(client, monkeypatch):
    published = []

    def publish(_name, *, kwargs, **_options):
        published.append(kwargs)

    monkeypatch.setattr(jobs.celery_app, "send_task", publish)
    barrier = Barrier(2, timeout=5)

    def submit():
        barrier.wait()
        return client.post(
            "/jobs", json={"supplier_text": "Бас"}, headers={"Idempotency-Key": "same"}
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit)
        second = pool.submit(submit)
        responses = [first.result(timeout=10), second.result(timeout=10)]

    assert [response.status_code for response in responses] == [202, 202]
    assert responses[0].json() == responses[1].json()
    job_id = responses[0].json()["id"]
    assert published == [{"job_id": job_id, "supplier_text": "Бас"}]
    with connection() as conn:
        assert conn.execute("SELECT count(*) FROM jobs").fetchone() == (1,)


def test_retry_after_broker_failure_uses_saved_job(client, monkeypatch):
    calls = []

    def publish(_name, *, kwargs, **_options):
        calls.append(kwargs)
        if len(calls) == 1:
            raise OperationalError("учебный отказ брокера")

    monkeypatch.setattr(jobs.celery_app, "send_task", publish)
    headers = {"Idempotency-Key": "retry"}
    first = client.post("/jobs", json={"supplier_text": "Бас"}, headers=headers)
    second = client.post("/jobs", json={"supplier_text": "Другой товар"}, headers=headers)
    third = client.post("/jobs", json={"supplier_text": "Бас"}, headers=headers)

    assert first.status_code == 503
    assert second.status_code == third.status_code == 202
    assert second.json() == third.json()
    expected = {"job_id": second.json()["id"], "supplier_text": "Бас"}
    assert calls == [expected, expected]


def test_get_job_reads_jsonb_result_and_returns_404_for_unknown_id(client):
    with connection() as conn:
        job_id = jobs_repo.create_job(conn, {"supplier_text": "Бас"}, None)
        draft = CardDraft(title="Бас", description="Пять струн")
        jobs_repo.set_status(conn, job_id, "generating", bump_attempts=True)
        jobs_repo.set_status(conn, job_id, "approved", result=draft)

    response = client.get(f"/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json() == {
        "id": job_id,
        "status": "approved",
        "attempts": 1,
        "result": draft.model_dump(),
        "error": None,
    }
    assert client.get("/jobs/unknown").status_code == 404


@pytest.fixture
def prepared_critique(client):
    with connection() as conn:
        job_id = jobs_repo.create_job(conn, {"supplier_text": "Бас"}, None)
        jobs_repo.set_status(conn, job_id, "critiquing", bump_attempts=True)
    facts = SupplierFacts(product_name="Бас", characteristics={"струны": "5"})
    draft = CardDraft(title="Первый черновик", description="Пять струн")
    return {
        "job_id": job_id, "supplier_text": "Бас",
        "facts_json": facts.model_dump_json(), "draft_json": draft.model_dump_json(),
    }


def test_critique_approves_legacy_message_once(client, prepared_critique, monkeypatch):
    checked = []

    async def critique(facts, draft):
        checked.append((facts.product_name, draft.title))
        return CritiqueReport(verdict="approve")

    monkeypatch.setattr(tasks.pipeline, "critique", critique)
    tasks.critique_card.run(**prepared_critique)
    tasks.critique_card.run(**prepared_critique)

    job = client.get(f"/jobs/{prepared_critique['job_id']}").json()
    assert (job["status"], job["attempts"], job["result"]["title"]) == (
        "approved", 1, "Первый черновик",
    )
    assert checked == [("Бас", "Первый черновик")]


def test_parallel_critics_hold_no_connection_during_model_call(client, prepared_critique, monkeypatch):
    first_started = Event()
    release_first = Event()
    checked = []
    pool().resize(1, 1)

    async def critique(_facts, _draft):
        checked.append(True)
        first_started.set()
        assert release_first.wait(8)
        return CritiqueReport(verdict="approve")

    monkeypatch.setattr(tasks.pipeline, "critique", critique)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(tasks.critique_card.run, **prepared_critique)
        try:
            assert first_started.wait(5)
            duplicate = executor.submit(tasks.critique_card.run, **prepared_critique)
            job = client.get(f"/jobs/{prepared_critique['job_id']}").json()
            assert job["status"] == "critiquing"
        finally:
            release_first.set()
        first.result(timeout=5)
        duplicate.result(timeout=5)
    assert checked == [True]
    assert client.get(f"/jobs/{prepared_critique['job_id']}").json()["status"] == "approved"


def test_expired_claim_is_replaced_and_late_result_is_fenced(client):
    with connection() as conn:
        job_id = jobs_repo.create_job(conn, {"supplier_text": "Бас"}, None)

    previous = acquire_execution(job_id, lambda *_: True)
    assert previous is not None
    with connection() as conn:
        conn.execute(
            "UPDATE jobs SET execution_until = clock_timestamp() - interval '1 second' WHERE id = %s",
            (job_id,),
        )
    recovered = acquire_execution(job_id, lambda *_: True)
    assert recovered is not None and recovered.token != previous.token

    with pytest.raises(ExecutionLost), execution_connection(previous) as conn:
        jobs_repo.set_status(conn, job_id, "failed")
    with connection() as conn:
        jobs_repo.release_execution(conn, job_id, previous.token)
    with execution_connection(recovered) as conn:
        jobs_repo.set_status(conn, job_id, "approved")
    assert client.get(f"/jobs/{job_id}").json()["status"] == "approved"


def test_critic_sends_unsupported_description_back_without_calling_model(
    client, prepared_critique, monkeypatch,
):
    called = []
    published = []
    facts = SupplierFacts(
        product_name="Блендер",
        characteristics={"Материал ножки": "нержавеющая сталь"},
        evidence={"Материал ножки": "Материал ножки — нержавеющая сталь."},
    )
    draft = CardDraft(
        title="Блендер",
        description="Корпус изготовлен из нержавеющей стали.",
        characteristics=facts.characteristics,
        benefits=["Материал ножки: нержавеющая сталь"],
    )

    async def approve(*_args):
        called.append(True)
        return CritiqueReport(verdict="approve")

    def publish(name, *, kwargs, queue, **_options):
        published.append((name, queue, kwargs))

    monkeypatch.setattr(tasks.pipeline, "run_agent", approve)
    monkeypatch.setattr(tasks.celery_app, "send_task", publish)
    tasks.critique_card.run(**{
        **prepared_critique,
        "facts_json": facts.model_dump_json(),
        "draft_json": draft.model_dump_json(),
    })

    assert called == []
    [(name, queue, kwargs)] = published
    assert name == "app.workers.tasks.generate_card"
    assert queue == "card.generate"
    assert kwargs["job_id"] == prepared_critique["job_id"]
    assert kwargs["previous_attempt"] == 1
    assert kwargs["feedback"] == [
        "Источник не подтверждает строку описания «Корпус изготовлен из нержавеющей стали.».",
    ]
    assert client.get(f"/jobs/{kwargs['job_id']}").json()["status"] == "regenerating"


@pytest.mark.parametrize("approve_on_second", [True, False])
def test_rework_delivers_feedback_and_respects_budget(
    client, prepared_critique, monkeypatch, approve_on_second,
):
    messages = []
    feedback_received = []
    verdicts = iter(["regenerate", "approve"] if approve_on_second else ["regenerate"] * 3)

    def publish(name, *, kwargs, queue, **_options):
        assert name.rsplit(".", 1)[-1] == {
            "card.generate": "generate_card", "card.critique": "critique_card",
        }[queue]
        messages.append((queue, kwargs))

    async def critique(_facts, _draft):
        verdict = next(verdicts)
        issues = [f"Замечание {len(feedback_received) + 1}"] if verdict == "regenerate" else []
        return CritiqueReport(verdict=verdict, issues=issues)

    async def generate(facts, feedback):
        assert facts.characteristics == {"струны": "5"}
        feedback_received.append(feedback)
        return CardDraft(title=f"Доработка {len(feedback_received)}", description="Пять струн")

    async def extract(_text):
        pytest.fail("Переделка должна использовать факты из сообщения")

    monkeypatch.setattr(tasks.celery_app, "send_task", publish)
    monkeypatch.setattr(tasks.pipeline, "critique", critique)
    monkeypatch.setattr(tasks.pipeline, "generate", generate)
    monkeypatch.setattr(tasks.pipeline, "extract", extract)

    tasks.critique_card.run(**prepared_critique)
    reworks = 1 if approve_on_second else 2
    for attempt in range(2, reworks + 2):
        queue, generation = messages.pop(0)
        assert queue == "card.generate"
        assert generation["previous_attempt"] == attempt - 1
        tasks.generate_card.apply(kwargs=generation, throw=True)
        queue, review = messages.pop(0)
        assert queue == "card.critique"
        assert review["attempt"] == attempt
        tasks.critique_card.run(**prepared_critique)
        tasks.critique_card.run(**{**review, "attempt": attempt - 1})
        tasks.critique_card.run(**review)

    assert messages == []
    assert feedback_received == [[f"Замечание {number}"] for number in range(1, reworks + 1)]
    job = client.get(f"/jobs/{prepared_critique['job_id']}").json()
    expected = "approved" if approve_on_second else "rejected"
    assert (job["status"], job["attempts"], job["result"]["title"]) == (
        expected, reworks + 1, f"Доработка {reworks}",
    )


def test_critique_saves_draft_when_broker_rejects_rework(client, prepared_critique, monkeypatch):
    async def critique(_facts, _draft):
        return CritiqueReport(verdict="regenerate", issues=["Сократить заголовок"])

    def publish(*_args, **_kwargs):
        raise OperationalError("учебный отказ брокера")

    monkeypatch.setattr(tasks.pipeline, "critique", critique)
    monkeypatch.setattr(tasks.celery_app, "send_task", publish)
    with pytest.raises(OperationalError):
        tasks.critique_card.run(**prepared_critique)

    job = client.get(f"/jobs/{prepared_critique['job_id']}").json()
    assert (job["status"], job["error"], job["result"]["title"]) == (
        "failed", "OperationalError", "Первый черновик",
    )


def test_redelivered_generation_stops_when_budget_is_exhausted(client, monkeypatch):
    with connection() as conn:
        job_id = jobs_repo.create_job(conn, {"supplier_text": "Бас"}, None)
        for _ in range(3):
            jobs_repo.set_status(conn, job_id, "generating", bump_attempts=True, generation_task_id="lost")

    async def extract(_text):
        pytest.fail("Лимит исчерпан, извлечение и генерация не должны запускаться")

    monkeypatch.setattr(tasks.pipeline, "extract", extract)
    task = tasks.generate_card
    task.push_request(id="lost", delivery_info={"redelivered": True})
    try:
        task.run(job_id, "Бас", previous_attempt=2)
    finally:
        task.pop_request()

    job = client.get(f"/jobs/{job_id}").json()
    assert (job["status"], job["attempts"]) == ("failed", 3)
