import asyncio
from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError, RPCStatusCode

from app.core.db import connection, pool
from app.core.migrate import MIGRATIONS_DIR, apply_migrations
from app.repositories import jobs as jobs_repo
from app.routers import health, jobs
from app.schemas import CardDraft, SupplierFacts
from app.services.structured import build_card
from app.temporal import client as temporal_client


def _app():
    app = FastAPI()
    app.include_router(jobs.router)
    app.include_router(health.router)
    return app


@pytest.fixture
def client(database):
    apply_migrations(database)
    with TestClient(_app()) as http:
        yield http


@pytest.fixture
def fake_temporal(monkeypatch):
    def install(start):
        async def connect():
            return SimpleNamespace(start_workflow=start)

        monkeypatch.setattr(temporal_client, "connect", connect)

    return install


def test_retry_after_temporal_accepts_start_but_response_is_lost(client, fake_temporal):
    executions = {}

    async def start(workflow, *, id, args, **options):
        assert workflow == "JobCardWorkflow"
        assert options["id_conflict_policy"].name == "USE_EXISTING"
        assert options["id_reuse_policy"].name == "REJECT_DUPLICATE"
        if id not in executions:
            executions[id] = args
            raise RPCError("Ответ потерян после запуска", RPCStatusCode.DEADLINE_EXCEEDED, b"")
        assert args == executions[id]

    fake_temporal(start)
    headers = {"Idempotency-Key": "lost-reply"}

    first = client.post("/jobs", json={"supplier_text": "Бас"}, headers=headers)
    second = client.post("/jobs", json={"supplier_text": "Другой текст"}, headers=headers)
    third = client.post("/jobs", json={"supplier_text": "Бас"}, headers=headers)

    assert first.status_code == 503
    assert second.status_code == third.status_code == 202
    assert second.json() == third.json()
    job_id = second.json()["id"]
    assert list(executions) == [f"card-job-{job_id}"]
    assert executions[f"card-job-{job_id}"][:2] == [job_id, "Бас"]
    with connection() as conn:
        assert conn.execute("SELECT id, status FROM jobs").fetchall() == [(job_id, "queued")]


def test_parallel_requests_start_same_execution_and_release_db_connection(client, fake_temporal):
    pool().resize(1, 1)
    arrived = asyncio.Event()
    calls = []

    async def start(_workflow, *, id, args, **options):
        assert options["id_conflict_policy"].name == "USE_EXISTING"
        calls.append((id, args))
        if len(calls) == 2:
            arrived.set()
        await asyncio.wait_for(arrived.wait(), timeout=6)

    fake_temporal(start)

    def submit():
        return client.post("/jobs", json={"supplier_text": "Бас"}, headers={"Idempotency-Key": "same"})

    with ThreadPoolExecutor(max_workers=2) as threads:
        first = threads.submit(submit)
        second = threads.submit(submit)
        responses = [first.result(timeout=10), second.result(timeout=10)]

    assert [response.status_code for response in responses] == [202, 202]
    assert responses[0].json() == responses[1].json()
    job_id = responses[0].json()["id"]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0][0] == f"card-job-{job_id}"
    with connection() as conn:
        assert conn.execute("SELECT count(*) FROM jobs").fetchone() == (1,)


def test_dispatch_ack_preserves_progress_already_written_by_worker(client, fake_temporal):
    async def start(_workflow, *, id, args, **_options):
        with connection() as conn:
            assert jobs_repo.write_status(conn, args[0], id, 1, "extracting", 0, None, None)

    fake_temporal(start)
    response = client.post("/jobs", json={"supplier_text": "Бас"})

    assert response.status_code == 202
    assert client.get(f"/jobs/{response.json()['id']}").json()["status"] == "extracting"


def test_already_closed_workflow_is_recognized_on_retry(client, fake_temporal):
    async def start(workflow, *, id, **_options):
        raise WorkflowAlreadyStartedError(id, workflow)

    fake_temporal(start)
    response = client.post("/jobs", json={"supplier_text": "Бас"})
    assert response.status_code == 202


def test_legacy_job_remains_readable_and_is_not_resubmitted(client, fake_temporal):
    draft = CardDraft(title="Бас", description="Пять струн")
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, idempotency_key, status, payload, attempts, result)
            VALUES ('legacy', 'original', 'approved', '{}', 1, %s)
            """,
            (Jsonb(draft.model_dump()),),
        )

    async def unexpected_start(*args, **kwargs):
        pytest.fail("Запущен процесс для старой задачи Celery")

    fake_temporal(unexpected_start)
    repeated = client.post("/jobs", json={"supplier_text": "Бас"}, headers={"Idempotency-Key": "original"})
    assert repeated.status_code == 202
    assert repeated.json()["id"] == "legacy"
    response = client.get("/jobs/legacy")
    assert response.status_code == 200
    assert response.json() == {
        "id": "legacy", "status": "approved", "attempts": 1,
        "result": draft.model_dump(), "error": None,
    }
    assert client.get("/jobs/unknown").status_code == 404


def test_legacy_unfinished_job_does_not_claim_successful_dispatch(client, fake_temporal):
    with connection() as conn:
        conn.execute(
            "INSERT INTO jobs (id, idempotency_key, status, payload) VALUES ('old', 'old', 'pending', '{}')"
        )

    async def unexpected_start(*args, **kwargs):
        pytest.fail("Запущен процесс для незавершённой задачи Celery")

    fake_temporal(unexpected_start)
    response = client.post("/jobs", json={"supplier_text": "Бас"}, headers={"Idempotency-Key": "old"})
    assert response.status_code == 409
    assert client.get("/jobs/old").json()["status"] == "pending"


def test_new_postgres_result_round_trips_structured_fields(client):
    card = build_card(SupplierFacts(product_name="Бас"))
    with connection() as conn:
        job = jobs_repo.create_job(conn, "Бас", None)
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 3, "awaiting_approval", 1, card, None)

    response = client.get(f"/jobs/{job.id}")
    assert response.status_code == 200
    assert response.json()["result"] == card.model_dump()


def test_duplicate_and_late_status_writes_preserve_round_and_final_state(client):
    draft = CardDraft(title="Бас", description="Гриф: сквозной")
    with connection() as conn:
        job = jobs_repo.create_job(conn, "Бас", None)
        assert not jobs_repo.write_status(conn, job.id, "foreign", 1, "extracting", 0, None, None)
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 2, "generating", 1, None, None)
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 2, "generating", 1, None, None)
        assert jobs_repo.get_job(conn, job.id)["attempts"] == 1
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 5, "critiquing", 2, draft, None)
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 4, "generating", 1, None, None)
        assert jobs_repo.get_job(conn, job.id)["status"] == "critiquing"
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 7, "approved", 2, draft, None)
        assert jobs_repo.write_status(conn, job.id, job.workflow_id, 8, "failed", 3, None, "Поздняя запись")

    assert client.get(f"/jobs/{job.id}").json() == {
        "id": job.id, "status": "approved", "attempts": 2,
        "result": draft.model_dump(), "error": None,
    }


def test_readiness_distinguishes_schema_versions(database, tmp_path):
    for name in ("0001_vector.sql", "0002_jobs.sql"):
        copyfile(MIGRATIONS_DIR / name, tmp_path / name)
    assert apply_migrations(database, tmp_path) == ["0001_vector", "0002_jobs"]

    with TestClient(_app()) as http:
        assert http.get("/health/live").status_code == 200
        assert http.get("/health/ready").status_code == 503
        copyfile(MIGRATIONS_DIR / "0003_job_workflows.sql", tmp_path / "0003_job_workflows.sql")
        assert apply_migrations(database, tmp_path) == ["0003_job_workflows"]
        assert http.get("/health/ready").status_code == 503
        old_card = CardDraft(title="Бас", description="Пять струн").model_dump()
        with connection() as conn:
            conn.execute(
                "INSERT INTO jobs (id, status, payload, result) VALUES ('before-documents', 'approved', '{}', %s)",
                (Jsonb(old_card),),
            )
        copyfile(MIGRATIONS_DIR / "0004_documents.sql", tmp_path / "0004_documents.sql")
        assert apply_migrations(database, tmp_path) == ["0004_documents"]
        assert http.get("/health/ready").status_code == 503
        copyfile(MIGRATIONS_DIR / "0005_fragment_search.sql", tmp_path / "0005_fragment_search.sql")
        assert apply_migrations(database, tmp_path) == ["0005_fragment_search"]
        assert http.get("/health/ready").status_code == 503
        for name in ("0006_embedding_revision", "0007_document_jobs", "0008_document_decisions"):
            copyfile(MIGRATIONS_DIR / f"{name}.sql", tmp_path / f"{name}.sql")
        assert apply_migrations(database, tmp_path) == [
            "0006_embedding_revision", "0007_document_jobs", "0008_document_decisions",
        ]
        assert http.get("/health/ready").status_code == 503
        for name in ("0009_llm_usage", "0010_document_security"):
            copyfile(MIGRATIONS_DIR / f"{name}.sql", tmp_path / f"{name}.sql")
        assert apply_migrations(database, tmp_path) == ["0009_llm_usage", "0010_document_security"]
        assert http.get("/health/ready").status_code == 503
        assert apply_migrations(database) == ["0011_hexlet_contract"]
        assert apply_migrations(database) == []
        assert http.get("/health/ready").status_code == 200
        assert http.get("/jobs/before-documents").json()["result"] == old_card
