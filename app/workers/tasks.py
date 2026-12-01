"""Мульти-агент через брокер: две очереди, две таски, петля регенерации.

generate_card (очередь card.generate):
    extract → generate → UPDATE jobs → отправить critique_card.

critique_card (очередь card.critique):
    critique → approve: финализировать; regenerate и attempts < 3:
    отправить generate_card с feedback; иначе rejected.

Стадии Agents SDK выполняются через цикл событий процесса Celery.
Статус и бюджет хранятся в PostgreSQL, факты и черновики передаются через RabbitMQ.
"""
import asyncio
from contextvars import copy_context

from celery.signals import worker_process_init, worker_process_shutdown
from structlog.contextvars import bind_contextvars, reset_contextvars

from app.core.db import close_pool, pool
from app.core.logging import get_logger
from app.repositories import jobs as jobs_repo
from app.schemas import CardDraft, SupplierFacts
from app.services import pipeline
from app.workers.celery_app import celery_app
from app.workers.execution import (
    ExecutionLost,
    acquire_execution,
    execution_connection,
    keep_execution,
)

log = get_logger(__name__)

MAX_ATTEMPTS = 3

# Клиент LLM переиспользует HTTP-соединения в пределах одного цикла событий.
_stage_runner = asyncio.Runner()


@worker_process_init.connect
def open_worker_pool(**_kwargs):
    pool()


@worker_process_shutdown.connect
def close_worker_resources(**_kwargs):
    _stage_runner.close()
    close_pool()


@celery_app.task(name="app.workers.tasks.generate_card", bind=True, max_retries=2)
def generate_card(
    self, job_id: str, supplier_text: str, feedback: list[str] | None = None,
    facts_json: str | None = None, previous_attempt: int = 0,
):
    tokens = bind_contextvars(job_id=job_id)
    try:
        redelivered = bool((self.request.delivery_info or {}).get("redelivered"))

        def eligible(status: str, payload: dict, attempts: int) -> bool:
            first = status in {"pending", "queued"} and attempts == previous_attempt == 0
            rework = status == "regenerating" and attempts == previous_attempt
            interrupted = (
                redelivered
                and status in {"extracting", "generating"}
                and payload.get("generation_task_id") == self.request.id
            )
            return first or rework or interrupted

        def mark(conn, attempts: int):
            if attempts >= MAX_ATTEMPTS:
                jobs_repo.set_status(conn, job_id, "failed", error="Лимит генераций исчерпан после сбоя")
            else:
                jobs_repo.set_status(
                    conn, job_id, "extracting" if facts_json is None else "generating",
                    generation_task_id=self.request.id,
                )

        execution = acquire_execution(job_id, eligible, mark)
        if execution is None:
            log.info("generate_skipped")
            return
        with keep_execution(execution):
            if execution.attempts >= MAX_ATTEMPTS:
                log.error("generation_budget_exhausted", attempt=execution.attempts)
                return
            try:
                context = copy_context()
                if facts_json is None:
                    facts = _stage_runner.run(pipeline.extract(supplier_text), context=context)
                else:
                    facts = SupplierFacts.model_validate_json(facts_json)
                attempt = execution.attempts + 1
                with execution_connection(execution) as conn:
                    jobs_repo.set_status(conn, job_id, "generating", bump_attempts=True)
                log.info("step_generate_start", attempt=attempt, feedback=bool(feedback), redelivered=redelivered)
                draft = _stage_runner.run(pipeline.generate(facts, feedback), context=context)
                with execution_connection(execution) as conn:
                    jobs_repo.set_status(conn, job_id, "critiquing")
                    celery_app.send_task(
                        "app.workers.tasks.critique_card",
                        kwargs={
                            "job_id": job_id,
                            "supplier_text": supplier_text,
                            "facts_json": facts.model_dump_json(),
                            "draft_json": draft.model_dump_json(),
                            "attempt": attempt,
                        },
                        queue="card.critique",
                        retry=False,
                        confirm_timeout=5.0,
                    )
                log.info("job_sent_to_critique", attempt=attempt)
            except ExecutionLost:
                raise
            except Exception as error:
                log.error("generate_failed", error_type=type(error).__name__)
                with execution_connection(execution) as conn:
                    jobs_repo.set_status(conn, job_id, "failed", error=type(error).__name__)
                raise
    finally:
        reset_contextvars(**tokens)


@celery_app.task(name="app.workers.tasks.critique_card", max_retries=2)
def critique_card(
    job_id: str, supplier_text: str, facts_json: str, draft_json: str,
    attempt: int | None = None,
):
    tokens = bind_contextvars(job_id=job_id)
    try:
        def eligible(status: str, payload: dict, current_attempt: int) -> bool:
            legacy = attempt is None and "generation_task_id" not in payload
            return status == "critiquing" and (legacy or attempt == current_attempt)

        execution = acquire_execution(job_id, eligible)
        if execution is None:
            log.info("critique_skipped", attempt=attempt)
            return
        current_attempt = execution.attempts
        with keep_execution(execution):
            draft = None
            try:
                draft = CardDraft.model_validate_json(draft_json)
                facts = SupplierFacts.model_validate_json(facts_json)
                log.info("step_critique_start", attempt=current_attempt)
                report = _stage_runner.run(pipeline.critique(facts, draft), context=copy_context())
                with execution_connection(execution) as conn:
                    if report.verdict == "approve":
                        jobs_repo.set_status(conn, job_id, "approved", result=draft)
                        event = "job_approved"
                    elif current_attempt >= MAX_ATTEMPTS:
                        jobs_repo.set_status(
                            conn, job_id, "rejected", result=draft,
                            error="Критик отклонил черновик после трёх генераций",
                        )
                        event = "job_rejected"
                    else:
                        jobs_repo.set_status(conn, job_id, "regenerating", result=draft)
                        celery_app.send_task(
                            "app.workers.tasks.generate_card",
                            kwargs={
                                "job_id": job_id,
                                "supplier_text": supplier_text,
                                "feedback": report.issues,
                                "facts_json": facts_json,
                                "previous_attempt": current_attempt,
                            },
                            queue="card.generate",
                            retry=False,
                            confirm_timeout=5.0,
                        )
                        event = "job_regenerate"
                log.info(event, attempt=current_attempt, issues_count=len(report.issues))
            except ExecutionLost:
                raise
            except Exception as error:
                log.error("critique_failed", attempt=current_attempt, error_type=type(error).__name__)
                with execution_connection(execution) as conn:
                    jobs_repo.set_status(conn, job_id, "failed", result=draft, error=type(error).__name__)
                raise
    finally:
        reset_contextvars(**tokens)
