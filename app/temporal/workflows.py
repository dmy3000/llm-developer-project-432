"""CardWorkflow: extract → (generate → critique)* → сигнал оператора → финал.

Правила детерминизма workflow-кода:
- никаких datetime.now / random / HTTP / чтения конфига — только логика;
- все side-effects — в activities (app/temporal/activities.py);
- таймауты и лимиты — константы модуля, не settings (конфиг меняется
  между реплеями и ломает воспроизведение истории).

Песочница воркфлоу запрещает тяжёлые импорты, поэтому app.schemas
и activities проходят через workflow.unsafe.imports_passed_through().
"""
import json
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from app.schemas import CritiqueReport
    from app.services.structured import INVALID_RESPONSE, UNVERIFIED_FACTS
    from app.temporal.activities import (
        critique_activity,
        extract_activity,
        generate_activity,
        generate_structured_activity,
        write_job_status,
    )

ACTIVITY_TIMEOUT = timedelta(seconds=300)
ACTIVITY_RETRY = RetryPolicy(maximum_attempts=3)


@workflow.defn
class CardWorkflow:
    def __init__(self) -> None:
        self._status = "starting"
        self._human_decision: str | None = None

    @workflow.run
    async def run(self, supplier_text: str, max_attempts: int = 3) -> str:
        if max_attempts < 1:
            raise ApplicationError("Нужна хотя бы одна попытка генерации", non_retryable=True)

        self._status = "extracting"
        facts_json = await workflow.execute_activity(
            extract_activity, supplier_text, start_to_close_timeout=ACTIVITY_TIMEOUT,
            retry_policy=ACTIVITY_RETRY,
        )
        feedback_json = None
        for attempt in range(1, max_attempts + 1):
            self._status = f"generating (attempt {attempt})"
            draft_json = await workflow.execute_activity(
                generate_activity, args=[facts_json, feedback_json],
                start_to_close_timeout=ACTIVITY_TIMEOUT, retry_policy=ACTIVITY_RETRY,
            )
            self._status = f"critiquing (attempt {attempt})"
            report_json = await workflow.execute_activity(
                critique_activity, args=[facts_json, draft_json],
                start_to_close_timeout=ACTIVITY_TIMEOUT, retry_policy=ACTIVITY_RETRY,
            )
            report = CritiqueReport.model_validate_json(report_json)
            if report.verdict == "approve":
                break
            feedback_json = json.dumps(report.issues, ensure_ascii=False)

        self._status = "awaiting human decision"
        await workflow.wait_condition(lambda: self._human_decision is not None)
        self._status = "completed" if self._human_decision == "approve" else "rejected by human"
        return draft_json

    @workflow.signal
    def approve(self) -> None:
        if self._human_decision is None:
            self._human_decision = "approve"

    @workflow.signal
    def request_changes(self) -> None:
        if self._human_decision is None:
            self._human_decision = "regenerate"

    @workflow.query
    def current_status(self) -> str:
        return self._status


@workflow.defn
class JobCardWorkflow:
    MAX_ROUNDS = 3
    MODEL_RETRY = RetryPolicy(maximum_attempts=2)
    HEARTBEAT_TIMEOUT = timedelta(seconds=15)
    STATUS_TIMEOUT = timedelta(seconds=15)
    STATUS_RETRY = RetryPolicy(maximum_interval=timedelta(seconds=10))

    def __init__(self) -> None:
        self._status = "pending"
        self._decision: str | None = None
        self._revision = 0
        self._round = 0
        self._draft: str | None = None
        self._structured: bool | None = None

    @workflow.run
    async def run(
        self, job_id: str, supplier_text: str, model_budget_s: int, confidence_threshold: float | None = None,
    ) -> str | None:
        self._job_id = job_id
        self._model_timeout = timedelta(seconds=model_budget_s)
        # Истории шага 3 содержат три аргумента. Четвёртый включает контракт шага 4.
        self._structured = confidence_threshold is not None
        if self._structured:
            self._decision = None
        await self._write_status("extracting")
        facts_json = await self._run_model(extract_activity, supplier_text)
        feedback_json = None

        for round_number in range(1, self.MAX_ROUNDS + 1):
            self._round = round_number
            await self._write_status("generating")
            generate = generate_structured_activity if self._structured else generate_activity
            try:
                self._draft = await self._run_model(generate, facts_json, feedback_json)
            except ActivityError:
                if self._status == "rejected":
                    return self._draft
                raise
            if confidence_threshold is not None and json.loads(self._draft)["confidence"] < confidence_threshold:
                await self._await_decision()
                return self._draft
            await self._write_status("critiquing")
            report_json = await self._run_model(critique_activity, facts_json, self._draft)
            report = CritiqueReport.model_validate_json(report_json)
            if report.verdict == "approve":
                await self._await_decision()
                return self._draft
            if round_number < self.MAX_ROUNDS:
                await self._write_status("regenerating")
                feedback_json = json.dumps(report.issues, ensure_ascii=False)

        await self._write_status("rejected", "Критик отклонил черновик после трёх раундов")
        return self._draft

    async def _await_decision(self) -> None:
        await self._write_status("awaiting_approval")
        await workflow.wait_condition(lambda: self._decision is not None)
        await self._write_status(self._decision)

    async def _run_model(self, stage, *args) -> str:
        try:
            return await workflow.execute_activity(
                stage, args=args, start_to_close_timeout=self._model_timeout,
                heartbeat_timeout=self.HEARTBEAT_TIMEOUT, retry_policy=self.MODEL_RETRY,
            )
        except ActivityError as error:
            reason = getattr(error.cause, "type", None)
            if self._structured and reason == UNVERIFIED_FACTS:
                await self._write_status("rejected", "Карточка содержит неподтверждённое утверждение")
            elif self._structured and reason == INVALID_RESPONSE:
                await self._write_status("failed", "Модель не вернула валидную карточку")
            else:
                await self._write_status("failed", "Не удалось выполнить этап обработки модели")
            raise

    async def _write_status(self, status: str, error: str | None = None) -> None:
        self._revision += 1
        await workflow.execute_activity(
            write_job_status, args=[self._job_id, self._revision, status, self._round, self._draft, error],
            start_to_close_timeout=self.STATUS_TIMEOUT, retry_policy=self.STATUS_RETRY,
        )
        self._status = status

    @workflow.signal
    def approve(self) -> None:
        if self._decision is None and (self._structured is not True or self.can_accept_decision()):
            self._decision = "approved"

    @workflow.signal
    def request_changes(self) -> None:
        if self._decision is None and (self._structured is not True or self.can_accept_decision()):
            self._decision = "rejected"

    @workflow.query
    def current_status(self) -> str:
        return self._status

    @workflow.query
    def can_accept_decision(self) -> bool:
        return self._structured is False or (
            self._status == "awaiting_approval" and self._decision is None
        )
