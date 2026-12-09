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
from app.core.logging import get_logger
from app.llm.client import is_permanent_model_error
from app.repositories import jobs
from app.schemas import SupplierFacts
from app.schemas.cards import read_card_result
from app.services import pipeline, structured

log = get_logger(__name__)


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
    except structured.CardFactsError as error:
        raise ApplicationError(str(error), type=structured.UNVERIFIED_FACTS, non_retryable=True) from None
    except structured.StructuredOutputError:
        raise ApplicationError(
            "Модель не вернула валидную карточку", type=structured.INVALID_RESPONSE, non_retryable=True,
        ) from None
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
    return await _model_activity(pipeline.extract_verified(supplier_text))


@activity.defn
async def generate_activity(facts_json: str, feedback_json: str | None = None) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    feedback = json.loads(feedback_json) if feedback_json else None
    return await _model_activity(pipeline.generate(facts, feedback))


@activity.defn
async def generate_structured_activity(facts_json: str, feedback_json: str | None = None) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    feedback = json.loads(feedback_json) if feedback_json else None
    timeout = activity.info().start_to_close_timeout
    return await _model_activity(structured.generate_structured(
        facts, feedback, activity_budget=timeout.total_seconds() if timeout else None,
    ))


@activity.defn
async def critique_activity(facts_json: str, draft_json: str) -> str:
    facts = SupplierFacts.model_validate_json(facts_json)
    draft = read_card_result(draft_json)
    return await _model_activity(pipeline.critique(facts, draft))


@activity.defn
def write_job_status(
    job_id: str, revision: int, status: str, attempts: int, draft_json: str | None, error: str | None,
) -> None:
    workflow_id = activity.info().workflow_id
    draft = read_card_result(draft_json) if draft_json is not None else None
    with connection() as conn:
        found = jobs.write_status(conn, job_id, workflow_id, revision, status, attempts, draft, error)
    if not found:
        raise ApplicationError("Задача не связана с этим процессом", non_retryable=True)
    log.info("job_status_written", job_id=job_id, status=status, revision=revision)
