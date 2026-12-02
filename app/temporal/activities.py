"""Temporal-activities: те же стадии пайплайна из app/services.

Activities выполняются БЕЗ песочницы — здесь можно импортировать конфиг,
LLM-клиент, ходить в сеть. Данные передаём JSON-строками: Temporal
сериализует их в историю workflow, Pydantic-валидация — на границе.
"""
import asyncio
import json
from collections.abc import Awaitable
from contextlib import suppress

from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.core.db import connection
from app.llm.client import is_permanent_model_error
from app.repositories import jobs
from app.schemas import CardDraft, SupplierFacts
from app.services import pipeline


async def _heartbeat() -> None:
    while True:
        activity.heartbeat()
        await asyncio.sleep(5)


async def _model_activity(call: Awaitable) -> str:
    if activity.info().heartbeat_timeout is None:
        return (await call).model_dump_json()
    heartbeat = asyncio.create_task(_heartbeat())
    try:
        return (await call).model_dump_json()
    except Exception as error:
        if is_permanent_model_error(error):
            raise ApplicationError("Провайдер отклонил запрос к модели", non_retryable=True) from None
        raise
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat


@activity.defn
async def extract_activity(supplier_text: str) -> str:
    return await _model_activity(pipeline.extract(supplier_text))


@activity.defn
async def generate_activity(facts_json: str, feedback_json: str | None = None) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    feedback = json.loads(feedback_json) if feedback_json else None
    return await _model_activity(pipeline.generate(facts, feedback))


@activity.defn
async def critique_activity(facts_json: str, draft_json: str) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    draft = CardDraft.model_validate_json(draft_json)
    return await _model_activity(pipeline.critique(facts, draft))


@activity.defn
def write_job_status(
    job_id: str, revision: int, status: str, attempts: int, draft_json: str | None, error: str | None,
) -> None:
    workflow_id = activity.info().workflow_id
    draft = CardDraft.model_validate_json(draft_json) if draft_json is not None else None
    with connection() as conn:
        found = jobs.write_status(conn, job_id, workflow_id, revision, status, attempts, draft, error)
    if not found:
        raise ApplicationError("Задача не связана с этим процессом", non_retryable=True)
