"""Temporal-вариант через FastAPI: старт workflow, статус, сигналы."""
import uuid
from datetime import timedelta

from fastapi import APIRouter, HTTPException
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from app.core.config import settings
from app.schemas import CardDraft, JobIn

router = APIRouter(tags=["workflows"])
RPC_TIMEOUT = timedelta(seconds=5)


async def _client() -> Client:
    try:
        return await Client.connect(settings.temporal_host, connect_timeout=RPC_TIMEOUT)
    except RuntimeError as error:
        raise HTTPException(503, "Сервер Temporal недоступен") from error


def _http_error(error: RPCError) -> HTTPException:
    if error.status == RPCStatusCode.NOT_FOUND:
        return HTTPException(404, "Процесс не найден")
    if error.status in (
        RPCStatusCode.UNAVAILABLE,
        RPCStatusCode.DEADLINE_EXCEEDED,
        RPCStatusCode.CANCELLED,
    ):
        return HTTPException(503, "Сервер или воркер Temporal недоступен")
    return HTTPException(502, "Temporal не выполнил запрос")


@router.post("/workflows", status_code=202)
async def start_workflow(body: JobIn):
    workflow_id = f"card-{uuid.uuid4().hex[:12]}"
    try:
        client = await _client()
        await client.start_workflow(
            "CardWorkflow", args=[body.supplier_text, 3], id=workflow_id,
            task_queue=settings.temporal_task_queue, rpc_timeout=RPC_TIMEOUT,
        )
    except RPCError as error:
        raise _http_error(error) from error
    return {"id": workflow_id, "status": "started"}


@router.get("/workflows/{wf_id}")
async def workflow_status(wf_id: str):
    try:
        client = await _client()
        handle = client.get_workflow_handle(wf_id)
        description = await handle.describe(rpc_timeout=RPC_TIMEOUT)
        status = await handle.query("current_status", rpc_timeout=RPC_TIMEOUT)
    except RPCError as error:
        raise _http_error(error) from error
    return {"id": wf_id, "run_status": description.status.name, "status": status}


async def _signal(wf_id: str, signal: str):
    try:
        client = await _client()
        await client.get_workflow_handle(wf_id).signal(signal, rpc_timeout=RPC_TIMEOUT)
    except RPCError as error:
        raise _http_error(error) from error
    return {"id": wf_id, "signal": signal}


@router.post("/workflows/{wf_id}/approve")
async def approve(wf_id: str):
    return await _signal(wf_id, "approve")


@router.post("/workflows/{wf_id}/request-changes")
async def request_changes(wf_id: str):
    return await _signal(wf_id, "request_changes")


@router.get("/workflows/{wf_id}/result", response_model=CardDraft)
async def workflow_result(wf_id: str):
    try:
        client = await _client()
        handle = client.get_workflow_handle(wf_id, result_type=str)
        description = await handle.describe(rpc_timeout=RPC_TIMEOUT)
        if description.status == WorkflowExecutionStatus.RUNNING:
            raise HTTPException(409, "Процесс ещё выполняется")
        if description.status != WorkflowExecutionStatus.COMPLETED:
            raise HTTPException(409, "Процесс завершился без результата")
        result = await handle.result(follow_runs=False, rpc_timeout=RPC_TIMEOUT)
    except RPCError as error:
        raise _http_error(error) from error
    return CardDraft.model_validate_json(result)
