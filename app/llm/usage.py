"""Учёт ответов провайдера на границе HTTP-клиента."""
import asyncio
import json
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from threading import BoundedSemaphore
from time import monotonic
from typing import Literal

from httpx import Request, Response
from openai import DefaultAsyncHttpxClient
from psycopg import AsyncConnection, Error
from structlog.contextvars import get_contextvars

from app.core.config import ModelRate, settings
from app.core.logging import get_logger

Role = Literal["main", "aux", "judge"]
Operation = Literal["injection_detector"]
log = get_logger(__name__)
WRITE_TIMEOUT_S = 1.0
_write_slots = BoundedSemaphore(2)


@dataclass
class ModelCallBudget:
    limit: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used


@dataclass(frozen=True)
class ModelCall:
    model: str
    input_tokens: int | None
    output_tokens: int | None
    duration_ms: int
    outcome: str
    created_at: datetime


calls: ContextVar[list[ModelCall] | None] = ContextVar("llm_calls", default=None)


def cost_usd(rate: ModelRate | None, inputs: int | None, outputs: int | None) -> Decimal | None:
    if rate is None or inputs is None or outputs is None:
        return None
    with localcontext(prec=50):
        return (rate.input_per_million * inputs + rate.output_per_million * outputs) / Decimal(1_000_000)


def _token_count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


class MeteredHttpClient(DefaultAsyncHttpxClient):
    async def send(self, request: Request, **kwargs) -> Response:
        recording = calls.get()
        if recording is None or not request.url.path.endswith("/chat/completions"):
            return await super().send(request, **kwargs)
        try:
            payload = json.loads(request.content)
        except ValueError:
            return await super().send(request, **kwargs)
        if not isinstance(payload, dict) or payload.get("stream") or not isinstance(payload.get("model"), str):
            return await super().send(request, **kwargs)

        started = monotonic()
        created_at = datetime.now(UTC)
        inputs = outputs = None
        outcome = "error"
        try:
            response = await super().send(request, **kwargs)
            if response.is_success:
                try:
                    await response.aread()
                except BaseException:
                    await response.aclose()
                    raise
                outcome = "response"
                try:
                    body = response.json()
                except ValueError:
                    body = None
                usage = body.get("usage") if isinstance(body, dict) else None
                if isinstance(usage, dict):
                    inputs = _token_count(usage.get("prompt_tokens"))
                    outputs = _token_count(usage.get("completion_tokens"))
            return response
        finally:
            recording.append(ModelCall(payload["model"], inputs, outputs, round((monotonic() - started) * 1000),
                                       outcome, created_at))


async def _write_rows(rows: list[tuple]) -> None:
    async with await AsyncConnection.connect(settings.database_url, connect_timeout=1) as conn, conn.cursor() as cursor:
        await cursor.execute("SET LOCAL statement_timeout = '750ms'")
        await cursor.execute("SET LOCAL lock_timeout = '250ms'")
        await cursor.executemany(
            """
            INSERT INTO llm_usage
              (job_id, request_id, model, role, input_tokens, output_tokens, cost_usd,
               duration_ms, outcome, created_at, operation)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            rows,
        )


async def record_calls(recording: list[ModelCall], role: Role, operation: Operation | None = None) -> None:
    if not recording:
        return
    context = get_contextvars()
    rows = []
    for call in recording:
        cost = cost_usd(settings.llm_rates.get(call.model), call.input_tokens, call.output_tokens)
        log.info("llm_call", model=call.model, role=role, operation=operation, input_tokens=call.input_tokens,
                 output_tokens=call.output_tokens, duration_ms=call.duration_ms, outcome=call.outcome)
        rows.append((context.get("job_id"), context.get("request_id"), call.model, role,
                     call.input_tokens, call.output_tokens, cost, call.duration_ms, call.outcome, call.created_at,
                     operation))
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        log.warning("llm_usage_write_skipped", call_count=len(rows), reason="cancelled")
        return
    if not _write_slots.acquire(blocking=False):
        log.warning("llm_usage_write_skipped", call_count=len(rows), reason="capacity")
        return
    try:
        async with asyncio.timeout(WRITE_TIMEOUT_S):
            await _write_rows(rows)
    except (Error, TimeoutError) as error:
        log.error("llm_usage_write_failed", call_count=len(rows), error_type=type(error).__name__)
    finally:
        _write_slots.release()
