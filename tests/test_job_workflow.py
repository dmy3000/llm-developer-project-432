import json
from dataclasses import replace
from datetime import timedelta

import httpx
import pytest
from openai import BadRequestError
from temporalio.exceptions import ActivityError, ApplicationError, RetryState
from temporalio.testing import ActivityEnvironment

from app.schemas import CardDraft, CritiqueReport, SupplierFacts
from app.services import pipeline
from app.temporal import activities, workflows

FACTS = SupplierFacts(product_name="Бас").model_dump_json()
DRAFT = CardDraft(title="Бас", description="Гриф: сквозной").model_dump_json()


@pytest.fixture
def execution(monkeypatch):
    subject = workflows.JobCardWorkflow()
    writes = []
    calls = []
    reports = []

    async def execute(stage, *, args, **options):
        if stage is activities.write_job_status:
            writes.append(tuple(args))
        else:
            assert options["start_to_close_timeout"] == timedelta(seconds=390)
            assert options["heartbeat_timeout"] == timedelta(seconds=15)
            assert options["retry_policy"].maximum_attempts == 2
            calls.append((stage, tuple(args)))
        if stage is activities.extract_activity:
            return FACTS
        if stage is activities.generate_activity:
            return DRAFT
        if stage is activities.critique_activity:
            report = reports.pop(0)
            if isinstance(report, Exception):
                raise report
            return report.model_dump_json()
        return None

    monkeypatch.setattr(workflows.workflow, "execute_activity", execute)
    return subject, writes, calls, reports


@pytest.mark.asyncio
@pytest.mark.parametrize("first, repeated, expected", [
    ("approve", "request_changes", "approved"),
    ("request_changes", "approve", "rejected"),
])
async def test_job_workflow_reworks_and_preserves_first_human_signal(monkeypatch, execution, first, repeated, expected):
    subject, writes, calls, reports = execution
    reports.extend([
        CritiqueReport(verdict="regenerate", issues=["Уточни порядок"]),
        CritiqueReport(verdict="approve"),
    ])

    async def wait_for_decision(ready):
        assert subject.current_status() == "awaiting_approval"
        assert not ready()
        getattr(subject, first)()
        getattr(subject, repeated)()
        assert ready()

    monkeypatch.setattr(workflows.workflow, "wait_condition", wait_for_decision)

    assert await subject.run("job-1", "Бас", 390) == DRAFT
    assert subject.current_status() == expected
    assert [state for _, _, state, *_ in writes] == [
        "extracting", "generating", "critiquing", "regenerating",
        "generating", "critiquing", "awaiting_approval", expected,
    ]
    assert [rev for _, rev, *_ in writes] == list(range(1, 9))
    assert [items[3] for items in writes if items[2] == "generating"] == [1, 2]
    assert [args[1] and json.loads(args[1]) for stage, args in calls if stage is activities.generate_activity] == [
        None, ["Уточни порядок"],
    ]
    assert [stage for stage, _ in calls].count(activities.extract_activity) == 1
    assert writes[-1][3:5] == (2, DRAFT)


@pytest.mark.asyncio
async def test_job_workflow_rejects_after_three_rounds_even_with_an_early_approval(execution):
    subject, writes, calls, reports = execution
    reports.extend(CritiqueReport(verdict="regenerate") for _ in range(3))
    subject.approve()

    assert await subject.run("job-1", "Бас", 390) == DRAFT
    assert subject.current_status() == "rejected"
    assert sum(stage is activities.generate_activity for stage, _ in calls) == 3
    assert "awaiting_approval" not in [row[2] for row in writes]
    assert writes[-1][2:5] == ("rejected", 3, DRAFT)


@pytest.mark.asyncio
async def test_job_workflow_records_model_failure(execution):
    subject, writes, _, reports = execution
    reports.append(ActivityError(
        "Этап завершился с ошибкой", scheduled_event_id=1, started_event_id=2,
        identity="worker", activity_type="critique_activity", activity_id="3",
        retry_state=RetryState.NON_RETRYABLE_FAILURE,
    ))

    with pytest.raises(ActivityError):
        await subject.run("job-1", "Бас", 390)

    assert subject.current_status() == "failed"
    assert writes[-1][2:5] == ("failed", 1, DRAFT)


@pytest.mark.asyncio
async def test_activity_marks_permanent_provider_error_non_retryable(monkeypatch):
    async def extract(_supplier_text):
        request = httpx.Request("POST", "http://localhost/v1/chat/completions")
        response = httpx.Response(400, request=request)
        raise BadRequestError("Постоянная ошибка", response=response, body=None)

    monkeypatch.setattr(pipeline, "extract", extract)
    environment = ActivityEnvironment()
    environment.info = replace(environment.info, heartbeat_timeout=timedelta(seconds=15))

    with pytest.raises(ApplicationError) as error:
        await environment.run(activities.extract_activity, "Бас")

    assert error.value.non_retryable
