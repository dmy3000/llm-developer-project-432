"""Точка входа Temporal-воркера: регистрирует workflows + activities."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

from temporalio.worker import Worker

from app.core.config import settings
from app.core.db import close_pool, pool
from app.core.logging import get_logger, setup_logging
from app.temporal.activities import (
    critique_activity,
    extract_activity,
    generate_activity,
    generate_structured_activity,
    write_job_status,
)
from app.temporal.client import connect
from app.temporal.document_activities import (
    fail_document_activity,
    process_document_activity,
)
from app.temporal.document_card_activities import (
    check_document_card_activity,
    check_document_power_sources,
    document_card_inputs_ready,
    find_document_card_sources,
    find_screened_document_card_sources,
    generate_document_card_activity,
    index_document_card_inputs,
    persist_document_card_decision,
    record_document_security_review,
    screen_document_card_inputs,
)
from app.temporal.document_card_workflow import DocumentCardWorkflow
from app.temporal.document_workflow import DocumentWorkflow
from app.temporal.embedding_activity import index_document_activity
from app.temporal.tracing import TraceWorker
from app.temporal.workflows import CardWorkflow, JobCardWorkflow

log = get_logger(__name__)


async def main():
    setup_logging()
    client = await connect()
    pool()
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            worker = Worker(
                client,
                task_queue=settings.temporal_task_queue,
                workflows=[CardWorkflow, JobCardWorkflow, DocumentWorkflow, DocumentCardWorkflow],
                activities=[
                    extract_activity, generate_activity, generate_structured_activity, critique_activity,
                    write_job_status, process_document_activity, fail_document_activity, index_document_activity,
                    document_card_inputs_ready, index_document_card_inputs, find_document_card_sources,
                    check_document_power_sources, generate_document_card_activity, check_document_card_activity,
                    persist_document_card_decision,
                    screen_document_card_inputs, find_screened_document_card_sources, record_document_security_review,
                ],
                activity_executor=executor,
                max_concurrent_activities=4,
                interceptors=[TraceWorker()],
            )
            log.info("temporal_worker_started", task_queue=settings.temporal_task_queue)
            await worker.run()
    finally:
        close_pool()


if __name__ == "__main__":
    asyncio.run(main())
