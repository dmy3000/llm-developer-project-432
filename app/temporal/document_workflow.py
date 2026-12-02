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
    from app.temporal.embedding_activity import index_document_activity


@workflow.defn
class DocumentWorkflow:
    @workflow.run
    async def run(self, document_id: str) -> None:
        try:
            parsed = await workflow.execute_activity(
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

        if parsed and workflow.patched("document-embeddings-v1"):
            await workflow.execute_activity(
                index_document_activity,
                document_id,
                start_to_close_timeout=timedelta(minutes=3),
                retry_policy=RetryPolicy(maximum_attempts=3),
            )
