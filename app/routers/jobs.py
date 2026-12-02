"""Приём фоновой задачи и чтение её состояния из PostgreSQL."""
from fastapi import APIRouter, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from temporalio.service import RPCError, RPCStatusCode

from app.core.db import connection
from app.repositories import jobs as jobs_repo
from app.schemas import JobIn, JobOut
from app.temporal.client import start_job_workflow

router = APIRouter(tags=["jobs"])


def _reserve_job(supplier_text: str, idempotency_key: str | None) -> jobs_repo.JobStart:
    with connection() as conn:
        return jobs_repo.create_job(conn, supplier_text, idempotency_key)


def _mark_dispatched(job_id: str, workflow_id: str) -> None:
    with connection() as conn:
        jobs_repo.mark_dispatched(conn, job_id, workflow_id)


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
            try:
                await start_job_workflow(job.id, job.workflow_id, job.supplier_text)
            except RPCError as error:
                retryable = error.status in (
                    RPCStatusCode.UNAVAILABLE, RPCStatusCode.DEADLINE_EXCEEDED,
                    RPCStatusCode.CANCELLED, RPCStatusCode.RESOURCE_EXHAUSTED,
                )
                raise HTTPException(503 if retryable else 502, "Temporal не подтвердил запуск") from error
            except RuntimeError as error:
                raise HTTPException(503, "Сервер Temporal недоступен") from error
            await run_in_threadpool(_mark_dispatched, job.id, job.workflow_id)
    except (OperationalError, PoolTimeout) as error:
        raise HTTPException(503, "PostgreSQL недоступен") from error
    return {"id": job.id, "status": "pending"}


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str):
    with connection() as conn:
        job = jobs_repo.get_job(conn, job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    return job
