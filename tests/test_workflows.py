from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from temporalio.client import WorkflowExecutionStatus, WorkflowHandle
from temporalio.service import RPCError, RPCStatusCode

from app.routers import workflows
from app.schemas import CardDraft, SupplierFacts
from app.services.structured import build_card


@pytest.fixture
def api(monkeypatch):
    handle = AsyncMock(spec=WorkflowHandle)
    temporal = Mock()
    temporal.get_workflow_handle.return_value = handle
    monkeypatch.setattr(workflows, "_client", AsyncMock(return_value=temporal))
    app = FastAPI()
    app.include_router(workflows.router)
    with TestClient(app) as client:
        yield client, handle


def test_running_workflow_returns_409_without_waiting_for_result(api):
    client, handle = api
    handle.describe.return_value = SimpleNamespace(status=WorkflowExecutionStatus.RUNNING)

    response = client.get("/workflows/card-test/result")

    assert response.status_code == 409
    handle.result.assert_not_awaited()


def test_completed_workflow_returns_card_draft(api):
    client, handle = api
    draft = CardDraft(title="Бас", description="Пять струн")
    handle.describe.return_value = SimpleNamespace(status=WorkflowExecutionStatus.COMPLETED)
    handle.result.return_value = draft.model_dump_json()

    response = client.get("/workflows/card-test/result")

    assert response.status_code == 200
    assert response.json() == draft.model_dump()


def test_completed_workflow_returns_structured_card(api):
    client, handle = api
    draft = build_card(SupplierFacts(product_name="Бас"))
    handle.describe.return_value = SimpleNamespace(status=WorkflowExecutionStatus.COMPLETED)
    handle.result.return_value = draft.model_dump_json()

    response = client.get("/workflows/card-job-test/result")

    assert response.status_code == 200 and response.json() == draft.model_dump()


def test_approval_is_rejected_before_review_and_dispatched_when_allowed(api):
    client, handle = api
    handle.query.side_effect = [False, True]

    early = client.post("/workflows/card-job-test/approve")
    assert early.status_code == 409
    handle.signal.assert_not_awaited()

    reviewed = client.post("/workflows/card-job-test/approve")
    assert reviewed.status_code == 200
    assert handle.signal.await_args.args == ("approve",)


@pytest.mark.parametrize("rpc_status, http_status", [
    (RPCStatusCode.NOT_FOUND, 404), (RPCStatusCode.UNAVAILABLE, 503),
])
def test_workflow_status_distinguishes_unknown_id_and_outage(api, rpc_status, http_status):
    client, handle = api
    handle.describe.side_effect = RPCError("test", rpc_status, b"")

    assert client.get("/workflows/card-test").status_code == http_status
    handle.query.assert_not_awaited()


def test_status_query_timeout_returns_503(api):
    client, handle = api
    handle.describe.return_value = SimpleNamespace(status=WorkflowExecutionStatus.RUNNING)
    handle.query.side_effect = RPCError("Timeout expired", RPCStatusCode.CANCELLED, b"")

    assert client.get("/workflows/card-test").status_code == 503
