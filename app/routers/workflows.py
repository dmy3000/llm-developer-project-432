"""Temporal-вариант через FastAPI: старт workflow, статус, сигналы."""
import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from app.core.config import settings
from app.core.db import connection
from app.repositories import jobs
from app.schemas import CardResult, JobIn
from app.schemas.cards import read_card_result
from app.temporal.client import RPC_TIMEOUT, connect

router = APIRouter(tags=["workflows"])
DECISION_ACK_TIMEOUT = 5.0
DecisionKey = Annotated[str | None, Header(alias="Idempotency-Key", max_length=128, pattern=r"^[!-~]+$")]


async def _client() -> Client:
    try:
        return await connect()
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
        handle = client.get_workflow_handle(wf_id)
        if wf_id.startswith("card-job-") and not await handle.query("can_accept_decision", rpc_timeout=RPC_TIMEOUT):
            raise HTTPException(409, "Процесс сейчас не ожидает решения по карточке")
        await handle.signal(signal, rpc_timeout=RPC_TIMEOUT)
    except RPCError as error:
        raise _http_error(error) from error
    return {"id": wf_id, "signal": signal}


def _read_document_decision(wf_id: str) -> tuple[str, str | None]:
    with connection(timeout=1) as conn:
        row = jobs.document_decision(conn, wf_id)
    if row is None:
        raise HTTPException(404, "Процесс не найден")
    return row


def _decision_response(
    wf_id: str, signal: str, decision_id: str, expected: str, stored: tuple[str, str | None],
) -> dict[str, str] | None:
    status, stored_id = stored
    if (status, stored_id) == (expected, decision_id):
        return {"id": wf_id, "signal": signal, "decision_id": decision_id, "status": status}
    if status in {"approved", "rejected", "failed"}:
        raise HTTPException(409, "Процесс уже завершён другим решением")
    return None


async def _document_signal(wf_id: str, signal: str, key: str | None) -> dict[str, str]:
    decision_id = key or uuid.uuid4().hex
    expected = "approved" if signal == "approve" else "rejected"
    unknown = {
        "message": "Сохранение решения не подтверждено. Повторите запрос с тем же Idempotency-Key",
        "decision_id": decision_id,
    }
    try:
        state = await run_in_threadpool(_read_document_decision, wf_id)
        if response := _decision_response(wf_id, signal, decision_id, expected, state):
            return response
        allowed = {"awaiting_approval"} if expected == "approved" else {"awaiting_approval", "needs_review"}
        if state[0] not in allowed:
            raise HTTPException(409, "Процесс сейчас не ожидает такого решения")

        try:
            client = await _client()
            await client.get_workflow_handle(wf_id).signal(
                "decide", args=[decision_id, expected], rpc_timeout=RPC_TIMEOUT,
            )
        except HTTPException as error:
            raise HTTPException(503, unknown) from error
        except RPCError as error:
            if error.status not in (
                RPCStatusCode.NOT_FOUND, RPCStatusCode.UNAVAILABLE, RPCStatusCode.DEADLINE_EXCEEDED,
                RPCStatusCode.CANCELLED, RPCStatusCode.RESOURCE_EXHAUSTED,
            ):
                raise _http_error(error) from error

        async with asyncio.timeout(DECISION_ACK_TIMEOUT):
            while True:
                state = await run_in_threadpool(_read_document_decision, wf_id)
                if response := _decision_response(wf_id, signal, decision_id, expected, state):
                    return response
                await asyncio.sleep(0.1)
    except (TimeoutError, OperationalError, PoolTimeout) as error:
        raise HTTPException(503, unknown) from error


@router.post("/workflows/{wf_id}/approve")
async def approve(wf_id: str, decision_key: DecisionKey = None):
    if wf_id.startswith("card-job-doc-"):
        return await _document_signal(wf_id, "approve", decision_key)
    return await _signal(wf_id, "approve")


@router.post("/workflows/{wf_id}/request-changes")
async def request_changes(wf_id: str, decision_key: DecisionKey = None):
    if wf_id.startswith("card-job-doc-"):
        return await _document_signal(wf_id, "request_changes", decision_key)
    return await _signal(wf_id, "request_changes")


@router.get("/workflows/{wf_id}/result", response_model=CardResult)
async def workflow_result(wf_id: str):
    try:
        client = await _client()
        handle = client.get_workflow_handle(wf_id)
        description = await handle.describe(rpc_timeout=RPC_TIMEOUT)
        if description.status == WorkflowExecutionStatus.RUNNING:
            raise HTTPException(409, "Процесс ещё выполняется")
        if description.status != WorkflowExecutionStatus.COMPLETED:
            raise HTTPException(409, "Процесс завершился без результата")
        result = await handle.result(follow_runs=False, rpc_timeout=RPC_TIMEOUT)
    except RPCError as error:
        raise _http_error(error) from error
    if result is None:
        raise HTTPException(409, "Процесс завершился без карточки")
    return read_card_result(result)
