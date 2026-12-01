"""Захват задачи на время работы процесса Celery."""
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, Thread
from time import sleep
from uuid import uuid4

from psycopg import Connection, Error
from psycopg_pool import PoolTimeout

from app.core.config import settings
from app.core.db import connection
from app.core.logging import get_logger
from app.repositories import jobs

log = get_logger(__name__)


@dataclass(frozen=True)
class JobExecution:
    job_id: str
    token: str
    attempts: int


class ExecutionLost(Exception):
    """Запись задачи уже принадлежит другой попытке."""


def acquire_execution(
    job_id: str,
    eligible: Callable[[str, dict, int], bool],
    mark: Callable[[Connection, int], None] | None = None,
) -> JobExecution | None:
    token = uuid4().hex
    while True:
        with connection() as conn, conn.transaction():
            row = jobs.lock_job(conn, job_id)
            if row is None:
                raise RuntimeError("Задача не найдена")
            if not eligible(*row):
                return None
            if jobs.claim_execution(conn, job_id, token, settings.job_lease_s):
                attempts = row[2]
                if mark is not None:
                    mark(conn, attempts)
                return JobExecution(job_id, token, attempts)
        sleep(0.25)


@contextmanager
def execution_connection(execution: JobExecution):
    with connection() as conn, conn.transaction():
        if not jobs.owns_execution(conn, execution.job_id, execution.token):
            raise ExecutionLost
        yield conn


def _renew_until_stopped(execution: JobExecution, stop: Event) -> None:
    while not stop.wait(settings.job_lease_s / 3):
        try:
            with connection(timeout=2) as conn:
                if not jobs.renew_execution(conn, execution.job_id, execution.token, settings.job_lease_s):
                    return
        except (Error, PoolTimeout):
            log.warning("job_execution_renewal_failed", job_id=execution.job_id)


@contextmanager
def keep_execution(execution: JobExecution):
    stop = Event()
    renewal = Thread(target=_renew_until_stopped, args=(execution, stop), daemon=True)
    renewal.start()
    try:
        yield
    except ExecutionLost:
        log.info("job_execution_lost", job_id=execution.job_id)
    finally:
        stop.set()
        renewal.join(timeout=2)
        try:
            with connection(timeout=2) as conn:
                jobs.release_execution(conn, execution.job_id, execution.token)
        except (Error, PoolTimeout):
            log.warning("job_execution_release_failed", job_id=execution.job_id)
