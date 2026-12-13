"""Запись и чтение статистики вызовов моделей."""
import asyncio

from psycopg import Connection
from psycopg.rows import dict_row

from app.core.db import connection


async def write_rows(rows: list[tuple]) -> None:
    await asyncio.to_thread(_insert_calls, rows)


def _insert_calls(rows: list[tuple]) -> None:
    with connection(timeout=1) as conn, conn.transaction(), conn.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = '750ms'")
        cursor.execute("SET LOCAL lock_timeout = '250ms'")
        cursor.executemany(
            """
            INSERT INTO llm_usage
              (job_id, request_id, model, role, input_tokens, output_tokens, cost_usd,
               duration_ms, outcome, created_at, operation)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            rows,
        )


def usage_for_job(conn: Connection, job_id: str) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            """
            SELECT model, role, count(*) AS calls, sum(input_tokens) AS input_tokens,
                   sum(output_tokens) AS output_tokens, count(*) FILTER (WHERE cost_usd IS NULL) AS unknown_cost,
                   sum(cost_usd)::text AS known_cost_usd, sum(duration_ms) AS duration_ms
            FROM llm_usage WHERE job_id = %s GROUP BY model, role ORDER BY role, model
            """,
            (job_id,),
        ).fetchall()
