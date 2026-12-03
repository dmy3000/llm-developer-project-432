"""Подключение к Temporal и идемпотентный запуск фоновой задачи."""
from datetime import timedelta
from math import ceil

from temporalio.client import Client
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError

from app.core.config import settings
from app.llm.privacy import ContactMasker
from app.temporal.tracing import TraceClient

RPC_TIMEOUT = timedelta(seconds=5)


async def connect() -> Client:
    return await Client.connect(settings.temporal_host, connect_timeout=RPC_TIMEOUT, interceptors=[TraceClient()])


async def start_job_workflow(job_id: str, workflow_id: str, supplier_text: str) -> None:
    client = await connect()
    # На каждую попытку клиента приходится не более 10 секунд задержки и запаса.
    model_budget = ceil((settings.llm_timeout_s + 10) * settings.llm_max_retries)
    try:
        await client.start_workflow(
            "JobCardWorkflow", args=[job_id, supplier_text, model_budget, settings.card_confidence_threshold],
            id=workflow_id,
            task_queue=settings.temporal_task_queue, rpc_timeout=RPC_TIMEOUT,
            id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        )
    except WorkflowAlreadyStartedError:
        # Ответ на первый запуск мог потеряться, а процесс уже завершиться.
        return


async def start_document_workflow(document_id: str) -> None:
    client = await connect()
    try:
        await client.start_workflow(
            "DocumentWorkflow", document_id, id=f"document-{document_id}",
            task_queue=settings.temporal_task_queue, rpc_timeout=RPC_TIMEOUT,
            id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        )
    except WorkflowAlreadyStartedError:
        # При повторной загрузке мог уже завершиться прежний процесс с этим ID.
        return


async def start_document_card_workflow(job_id: str, workflow_id: str, document_ids: list[str], hint: str | None) -> None:
    client = await connect()
    model_budget = ceil((settings.llm_timeout_s + 10) * settings.llm_max_retries)
    try:
        await client.start_workflow(
            "DocumentCardWorkflow", args=[job_id, document_ids, ContactMasker().payload(hint), model_budget],
            id=workflow_id, task_queue=settings.temporal_task_queue, rpc_timeout=RPC_TIMEOUT,
            id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        )
    except WorkflowAlreadyStartedError:
        return
