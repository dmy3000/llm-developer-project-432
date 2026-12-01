"""Фоновый вариант: job в RabbitMQ → Celery-воркер (шаги 2-3 практики)."""
from amqp.exceptions import MessageNacked
from fastapi import APIRouter, Header, HTTPException
from kombu.exceptions import OperationalError

from app.core.db import connection
from app.repositories import jobs as jobs_repo
from app.schemas import JobIn, JobOut
from app.workers.celery_app import celery_app

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=202)
def create_job(
    body: JobIn,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    with connection() as conn:
        job_id = jobs_repo.create_job(conn, {"supplier_text": body.supplier_text}, idempotency_key)
        try:
            with conn.transaction():
                job = jobs_repo.lock_job(conn, job_id)
                if job is None:
                    raise RuntimeError("Запись задачи исчезла перед публикацией")
                status, payload, _attempts = job
                if status == "pending":
                    celery_app.send_task(
                        "app.workers.tasks.generate_card",
                        kwargs={"job_id": job_id, "supplier_text": payload["supplier_text"]},
                        queue="card.generate",
                        retry=False,
                        confirm_timeout=5.0,
                    )
                    jobs_repo.set_status(conn, job_id, "queued")
        except (OperationalError, MessageNacked, TimeoutError) as error:
            # Строка остаётся pending, поэтому повтор запроса может опубликовать её.
            raise HTTPException(503, "Брокер не подтвердил постановку задачи") from error
    return {"id": job_id, "status": "pending"}


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str):
    with connection() as conn:
        job = jobs_repo.get_job(conn, job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    return job
