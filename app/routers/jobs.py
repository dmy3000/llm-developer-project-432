"""Приём фоновой задачи и чтение её состояния из PostgreSQL."""
from collections.abc import Awaitable
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from structlog.contextvars import bound_contextvars
from temporalio.service import RPCError, RPCStatusCode

from app.core.db import connection
from app.core.logging import get_logger
from app.repositories import documents
from app.repositories import jobs as jobs_repo
from app.schemas import JobIn, JobOut
from app.schemas.jobs import DocumentJobAccepted, DocumentJobIn
from app.temporal.client import start_document_card_workflow, start_job_workflow

router = APIRouter(tags=["jobs"])
log = get_logger(__name__)


def _reserve_job(supplier_text: str, idempotency_key: str | None) -> jobs_repo.JobStart:
    with connection() as conn:
        return jobs_repo.create_job(conn, supplier_text, idempotency_key)


def _mark_dispatched(job_id: str, workflow_id: str) -> None:
    with connection() as conn:
        jobs_repo.mark_dispatched(conn, job_id, workflow_id)


def _reserve_document_job(body: DocumentJobIn, idempotency_key: str | None) -> jobs_repo.DocumentJobStart:
    with connection() as conn, conn.transaction():
        job = jobs_repo.create_document_job(conn, body, idempotency_key)
        if len(documents.get_many(conn, body.document_ids)) != len(body.document_ids):
            raise HTTPException(404, "Один или несколько документов не найдены")
        return job


async def _dispatch(job_id: str, workflow_id: str, start: Awaitable[None]) -> None:
    with bound_contextvars(job_id=job_id, workflow_id=workflow_id):
        await _start_workflow(start)
        await run_in_threadpool(_mark_dispatched, job_id, workflow_id)
        log.info("job_dispatched")


async def _start_workflow(start: Awaitable[None]) -> None:
    try:
        await start
    except RPCError as error:
        retryable = error.status in (
            RPCStatusCode.UNAVAILABLE,
            RPCStatusCode.DEADLINE_EXCEEDED,
            RPCStatusCode.CANCELLED,
            RPCStatusCode.RESOURCE_EXHAUSTED,
        )
        raise HTTPException(503 if retryable else 502, "Temporal не подтвердил запуск") from error
    except RuntimeError as error:
        raise HTTPException(503, "Сервер Temporal недоступен") from error


@router.post("/jobs", status_code=202)
async def create_job(
    body: JobIn,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    try:
        job = await run_in_threadpool(_reserve_job, body.supplier_text, idempotency_key)
        if job.workflow_id is None and job.status not in {"approved", "rejected", "failed"}:
            raise HTTPException(409, "Задача создана прежним обработчиком и ещё не завершена")
        if job.workflow_id is not None and job.status == "pending":
            if job.supplier_text is None:
                raise ValueError("У фоновой задачи отсутствует исходный текст")
            await _dispatch(job.id, job.workflow_id, start_job_workflow(job.id, job.workflow_id, job.supplier_text))
    except (OperationalError, PoolTimeout) as error:
        raise HTTPException(503, "PostgreSQL недоступен") from error
    return {"id": job.id, "status": "pending"}


@router.post("/jobs/from-documents", status_code=202)
async def create_document_job(
    body: DocumentJobIn,
    idempotency_key: Annotated[
        str | None, Header(alias="Idempotency-Key", min_length=1, max_length=255, pattern=r"^[^\x00]*$"),
    ] = None,
) -> DocumentJobAccepted:
    try:
        job = await run_in_threadpool(_reserve_document_job, body, idempotency_key)
        if job.status == "pending":
            await _dispatch(
                job.id,
                job.workflow_id,
                start_document_card_workflow(job.id, job.workflow_id, body.document_ids, body.hint),
            )
    except jobs_repo.DocumentJobConflict as error:
        raise HTTPException(409, str(error)) from error
    except (OperationalError, PoolTimeout) as error:
        raise HTTPException(503, "PostgreSQL недоступен") from error
    return DocumentJobAccepted(id=job.id, workflow_id=job.workflow_id)


@router.get("/jobs/{job_id}", response_model=JobOut, response_model_exclude_unset=True)
def get_job(job_id: str):
    with connection() as conn:
        job = jobs_repo.get_job(conn, job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    return job
