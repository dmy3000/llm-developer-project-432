"""Repository-слой: таблица jobs в Postgres.

Единственный владелец SQL. Статусная машина:
pending → extracting → generating → critiquing → (regenerating) → approved | rejected | failed
"""
import json
import uuid
from datetime import UTC, datetime

import psycopg

from app.schemas import CardDraft


def _now() -> str:
    return datetime.now(UTC).isoformat()


def create_job(conn: psycopg.Connection, payload: dict, idempotency_key: str | None) -> str:
    """INSERT pending. При повторном idempotency_key возвращает существующий id."""
    row = conn.execute(
        """
        INSERT INTO jobs (id, idempotency_key, payload) VALUES (%s, %s, %s)
        ON CONFLICT (idempotency_key) DO NOTHING
        RETURNING id
        """,
        (uuid.uuid4().hex[:12], idempotency_key, json.dumps(payload)),
    ).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT id FROM jobs WHERE idempotency_key = %s", (idempotency_key,)
        ).fetchone()
    if row is None:
        raise RuntimeError("Запись задачи исчезла после конфликта ключа")
    return row[0]


def claim_execution(conn: psycopg.Connection, job_id: str, token: str, seconds: int) -> bool:
    return conn.execute(
        """
        UPDATE jobs
        SET execution_token = %s, execution_until = clock_timestamp() + %s * interval '1 second'
        WHERE id = %s AND (execution_token IS NULL OR execution_until <= clock_timestamp())
        """,
        (token, seconds, job_id),
    ).rowcount == 1


def renew_execution(conn: psycopg.Connection, job_id: str, token: str, seconds: int) -> bool:
    return conn.execute(
        """
        UPDATE jobs SET execution_until = clock_timestamp() + %s * interval '1 second'
        WHERE id = %s AND execution_token = %s
        """,
        (seconds, job_id, token),
    ).rowcount == 1


def owns_execution(conn: psycopg.Connection, job_id: str, token: str) -> bool:
    row = conn.execute(
        "SELECT execution_token FROM jobs WHERE id = %s FOR UPDATE", (job_id,)
    ).fetchone()
    return row is not None and row[0] == token


def release_execution(conn: psycopg.Connection, job_id: str, token: str) -> None:
    conn.execute(
        "UPDATE jobs SET execution_token = NULL, execution_until = NULL "
        "WHERE id = %s AND execution_token = %s",
        (job_id, token),
    )


def lock_job(conn: psycopg.Connection, job_id: str) -> tuple[str, dict, int] | None:
    """Читает данные задачи с блокировкой строки до конца транзакции."""
    return conn.execute(
        "SELECT status, payload, attempts FROM jobs WHERE id = %s FOR UPDATE", (job_id,)
    ).fetchone()


def set_status(
    conn: psycopg.Connection, job_id: str, status: str, *, result: CardDraft | None = None,
    error: str | None = None, bump_attempts: bool = False,
    generation_task_id: str | None = None,
) -> None:
    assignments = ["status = %s", "updated_at = %s"]
    values = [status, _now()]
    if result is not None:
        assignments.append("result = %s")
        values.append(result.model_dump_json())
    if error is not None:
        assignments.append("error = %s")
        values.append(error)
    if bump_attempts:
        assignments.append("attempts = attempts + 1")
    if generation_task_id is not None:
        assignments.append("payload = jsonb_set(payload, '{generation_task_id}', to_jsonb(%s::text))")
        values.append(generation_task_id)
    conn.execute(
        f"UPDATE jobs SET {', '.join(assignments)} WHERE id = %s",
        (*values, job_id),
    )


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
        # queued отмечает подтверждение публикации. Для клиента задача ещё ожидает воркер.
        "status": "pending" if status == "queued" else status,
        "attempts": attempts,
        "result": result,
        "error": error,
    }
