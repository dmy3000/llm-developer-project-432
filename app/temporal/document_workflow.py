"""Отдельный процесс фонового разбора документа."""
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError

with workflow.unsafe.imports_passed_through():
    from app.temporal.document_activities import (
        fail_document_activity,
        process_document_activity,
    )


@workflow.defn
class DocumentWorkflow:
    @workflow.run
    async def run(self, document_id: str) -> None:
        try:
            await workflow.execute_activity(
                process_document_activity,
                document_id,
                start_to_close_timeout=timedelta(minutes=2),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
        except ActivityError:
            await workflow.execute_activity(
                fail_document_activity,
                document_id,
                start_to_close_timeout=timedelta(seconds=10),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
            raise
