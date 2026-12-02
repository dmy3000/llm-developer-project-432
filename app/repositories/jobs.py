"""Хранение задач и их состояния в PostgreSQL."""
from dataclasses import dataclass
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.schemas import CardResult
from app.schemas.cards import read_card_result
from app.schemas.jobs import DocumentJobIn


@dataclass(frozen=True)
class JobStart:
    id: str
    status: str
    workflow_id: str | None
    supplier_text: str | None


@dataclass(frozen=True)
class DocumentJobStart:
    id: str
    status: str
    workflow_id: str


class DocumentJobConflict(ValueError):
    """Ключ уже использован для другого запроса по документам."""


def create_job(conn: psycopg.Connection, supplier_text: str, idempotency_key: str | None) -> JobStart:
    job_id = uuid4().hex[:12]
    workflow_id = f"card-job-{job_id}"
    row = conn.execute(
        """
        INSERT INTO jobs (id, idempotency_key, payload, workflow_id) VALUES (%s, %s, %s, %s)
        ON CONFLICT (idempotency_key) DO NOTHING
        RETURNING id, status, workflow_id, payload ->> 'supplier_text'
        """,
        (job_id, idempotency_key, Jsonb({"supplier_text": supplier_text}), workflow_id),
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT id, status, workflow_id, payload ->> 'supplier_text' FROM jobs WHERE idempotency_key = %s",
            (idempotency_key,),
        ).fetchone()
    if row is None:
        raise RuntimeError("Запись задачи исчезла после конфликта ключа")
    return JobStart(*row)


def mark_dispatched(conn: psycopg.Connection, job_id: str, workflow_id: str) -> None:
    conn.execute(
        """
        UPDATE jobs SET status = 'queued', updated_at = clock_timestamp()
        WHERE id = %s AND workflow_id = %s AND status = 'pending' AND status_revision = 0
        """,
        (job_id, workflow_id),
    )


def create_document_job(
    conn: psycopg.Connection, request: DocumentJobIn, idempotency_key: str | None,
) -> DocumentJobStart:
    job_id = uuid4().hex[:12]
    workflow_id = f"card-job-doc-{job_id}"
    payload = request.model_dump()
    row = conn.execute(
        """
        INSERT INTO jobs (id, document_idempotency_key, payload, workflow_id) VALUES (%s, %s, %s, %s)
        ON CONFLICT (document_idempotency_key) DO NOTHING
        RETURNING id, status, workflow_id, payload
        """,
        (job_id, idempotency_key, Jsonb(payload), workflow_id),
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT id, status, workflow_id, payload FROM jobs WHERE document_idempotency_key = %s",
            (idempotency_key,),
        ).fetchone()
    if row is None:
        raise RuntimeError("Задача по документам отсутствует после конфликта ключа")
    stored_id, status, stored_workflow, stored_payload = row
    if stored_payload != payload:
        raise DocumentJobConflict("Ключ идемпотентности уже использован для другого запроса")
    return DocumentJobStart(stored_id, status, stored_workflow)


def write_status(
    conn: psycopg.Connection, job_id: str, workflow_id: str, revision: int, status: str,
    attempts: int, result: CardResult | None, error: str | None,
) -> bool:
    updated = conn.execute(
        """
        UPDATE jobs
        SET status = %s, status_revision = %s, attempts = %s,
            result = COALESCE(%s, result), error = %s, updated_at = clock_timestamp()
        WHERE id = %s AND workflow_id = %s AND status_revision < %s
          AND status NOT IN ('approved', 'rejected', 'failed')
        """,
        (status, revision, attempts, Jsonb(result.model_dump()) if result else None,
         error, job_id, workflow_id, revision),
    ).rowcount
    if updated:
        return True
    # Повтор или опоздавшая запись допустимы только для существующей задачи этого процесса.
    return conn.execute(
        "SELECT 1 FROM jobs WHERE id = %s AND workflow_id = %s", (job_id, workflow_id),
    ).fetchone() is not None


def get_job(conn: psycopg.Connection, job_id: str) -> dict | None:
    row = conn.execute(
        "SELECT id, status, attempts, result, error FROM jobs WHERE id = %s",
        (job_id,),
    ).fetchone()
    if row is None:
        return None
    stored_id, status, attempts, result, error = row
    if result is not None:
        result = read_card_result(result)
    return {
        "id": stored_id,
        "status": "pending" if status == "queued" else status,
        "attempts": attempts,
        "result": result,
        "error": error,
    }


def document_decision(conn: psycopg.Connection, workflow_id: str) -> tuple[str, str | None] | None:
    return conn.execute(
        "SELECT status, decision_id FROM jobs WHERE workflow_id = %s",
        (workflow_id,),
    ).fetchone()


def write_document_decision(
    conn: psycopg.Connection, job_id: str, workflow_id: str, revision: int,
    decision_id: str, status: str, result: CardResult | None,
) -> bool:
    updated = conn.execute(
        """
        UPDATE jobs
        SET status = %s, status_revision = %s, decision_id = %s,
            result = COALESCE(%s, result), updated_at = clock_timestamp()
        WHERE id = %s AND workflow_id = %s AND status_revision < %s AND decision_id IS NULL
          AND (status = 'awaiting_approval' OR (status = 'needs_review' AND %s = 'rejected'))
        """,
        (status, revision, decision_id, Jsonb(result.model_dump()) if result else None,
         job_id, workflow_id, revision, status),
    ).rowcount
    return bool(updated) or document_decision(conn, workflow_id) == (status, decision_id)
