"""Хранение задач и их состояния в PostgreSQL."""
from dataclasses import dataclass
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.schemas import CardDraft


@dataclass(frozen=True)
class JobStart:
    id: str
    status: str
    workflow_id: str | None
    supplier_text: str | None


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


def write_status(
    conn: psycopg.Connection, job_id: str, workflow_id: str, revision: int, status: str,
    attempts: int, result: CardDraft | None, error: str | None,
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
    if isinstance(result, str):
        result = CardDraft.model_validate_json(result)
    elif result is not None:
        result = CardDraft.model_validate(result)
    return {
        "id": stored_id,
        "status": "pending" if status == "queued" else status,
        "attempts": attempts,
        "result": result,
        "error": error,
    }
