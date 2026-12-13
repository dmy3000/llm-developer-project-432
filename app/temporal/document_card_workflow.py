"""Устойчивое создание карточки из выбранных документов."""
import json
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from app.schemas.security import SecurityReason
    from app.temporal.activities import write_job_status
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

STATUS_TIMEOUT = timedelta(seconds=15)
STATUS_RETRY = RetryPolicy(maximum_interval=timedelta(seconds=10))
INPUT_TIMEOUT = timedelta(minutes=10)
ACTIVITY_RETRY = RetryPolicy(maximum_attempts=2)


@workflow.defn
class DocumentCardWorkflow:
    def __init__(self) -> None:
        self._status = "pending"
        self._decision: str | None = None
        self._decision_id: str | None = None
        self._review_status: str | None = None
        self._revision = 0
        self._attempt = 0
        self._draft: str | None = None

    @workflow.run
    async def run(self, job_id: str, document_ids: list[str], hint: str | None, model_budget_s: int) -> str | None:
        self._job_id = job_id
        self._model_timeout = timedelta(seconds=model_budget_s)
        self._protected = workflow.patched("document-security-v1")
        try:
            await self._write_status("parsing")
            await self._wait_for_documents(document_ids)
            await self._write_status("indexing")
            await workflow.execute_activity(
                index_document_card_inputs, document_ids, start_to_close_timeout=INPUT_TIMEOUT,
                retry_policy=ACTIVITY_RETRY,
            )
            if self._protected:
                await self._screen_and_generate(document_ids, hint)
            else:
                context_json = await self._find_sources(document_ids, hint, None, [])
                await self._generate_and_check(document_ids, hint, context_json)
        except ActivityError as error:
            cause = error.cause
            message = cause.message if isinstance(cause, ApplicationError) and cause.non_retryable else None
            await self._write_status("failed", message or "Не удалось выполнить этап обработки документов или модели")
            return None
        except ApplicationError as error:
            await self._write_status("failed", error.message)
            return None

        await workflow.wait_condition(lambda: self._decision is not None)
        if self._decision_id is None:
            await self._write_status(self._decision)
        else:
            self._revision += 1
            await workflow.execute_activity(
                persist_document_card_decision,
                args=[self._job_id, self._revision, self._decision_id, self._decision, self._draft],
                start_to_close_timeout=STATUS_TIMEOUT, retry_policy=STATUS_RETRY,
            )
            self._status = self._decision
        return self._draft

    async def _wait_for_documents(self, document_ids: list[str]) -> None:
        deadline = workflow.now() + INPUT_TIMEOUT
        while workflow.now() < deadline:
            ready = await workflow.execute_activity(
                document_card_inputs_ready, document_ids, start_to_close_timeout=STATUS_TIMEOUT,
                retry_policy=ACTIVITY_RETRY,
            )
            if ready:
                return
            await workflow.sleep(2)
        raise ApplicationError("Истекло время ожидания разбора выбранных документов", non_retryable=True)

    async def _find_sources(
        self, document_ids: list[str], hint: str | None, prior_json: str | None, missing: list[str],
    ) -> str | None:
        await self._write_status("searching")
        if self._protected:
            return await workflow.execute_activity(
                find_screened_document_card_sources, args=[self._job_id, document_ids, hint, prior_json, missing],
                start_to_close_timeout=timedelta(minutes=3), retry_policy=ACTIVITY_RETRY,
            )
        return await workflow.execute_activity(
            find_document_card_sources, args=[document_ids, hint, prior_json, missing],
            start_to_close_timeout=timedelta(minutes=3), retry_policy=ACTIVITY_RETRY,
        )

    async def _screen_and_generate(self, document_ids: list[str], hint: str | None) -> None:
        try:
            report = json.loads(await workflow.execute_activity(
                screen_document_card_inputs, args=[self._job_id, document_ids],
                start_to_close_timeout=INPUT_TIMEOUT, heartbeat_timeout=timedelta(seconds=15),
                retry_policy=RetryPolicy(maximum_attempts=1),
            ))
        except ActivityError:
            await self._security_review("screening_failed")
            return
        if report["review_reason"] is not None:
            await self._security_review(report["review_reason"])
            return
        context_json = await self._find_sources(document_ids, hint, None, [])
        if context_json is None:
            await self._security_review("no_safe_sources")
            return
        await self._generate_and_check(document_ids, hint, context_json)

    async def _security_review(self, reason: SecurityReason) -> None:
        self._review_status = "needs_review"
        self._revision += 1
        await workflow.execute_activity(
            record_document_security_review, args=[self._job_id, self._revision, self._attempt, reason],
            start_to_close_timeout=STATUS_TIMEOUT, retry_policy=STATUS_RETRY,
        )
        self._status = "needs_review"

    async def _model_stage(self, stage, *args) -> str:
        return await workflow.execute_activity(
            stage, args=args, start_to_close_timeout=self._model_timeout,
            heartbeat_timeout=timedelta(seconds=15), retry_policy=ACTIVITY_RETRY,
        )

    async def _generate_and_check(self, document_ids: list[str], hint: str | None, context_json: str) -> None:
        feedback: list[str] = []
        failed_checks = 0
        supplemented = False
        precheck = self._protected and workflow.patched("document-power-precheck-v1")
        check_sources = precheck
        while True:
            if check_sources:
                conflict = await workflow.execute_activity(
                    check_document_power_sources, args=[self._job_id, document_ids, context_json],
                    start_to_close_timeout=STATUS_TIMEOUT, retry_policy=ACTIVITY_RETRY,
                )
                if conflict is not None:
                    self._review_status = "needs_review"
                    await self._write_status("needs_review", conflict)
                    return
                check_sources = False
            self._attempt += 1
            await self._write_status("generating")
            generation = await self._model_stage(generate_document_card_activity, context_json, feedback)
            if self._protected and json.loads(generation).get("security_issue"):
                await self._security_review("unsafe_output")
                return
            await self._write_status("critiquing")
            result = json.loads(await self._model_stage(check_document_card_activity, context_json, generation, document_ids))
            if self._protected and result.get("security_issue"):
                await self._security_review("unsafe_output")
                return
            card = result["card"]
            if card is None:
                failed_checks += 1
                feedback = [issue[:500] for issue in result["issues"][:4]] or ["Карточка не прошла проверку"]
                if failed_checks == 2 or (
                    result.get("source_conflict") and workflow.patched("document-card-source-conflict-v1")
                ):
                    self._review_status = "needs_review"
                    await self._write_status("needs_review", "\n".join(feedback))
                    return
                # Сохраняем состав полей только после проверки ссылок и безопасности.
                if self._protected and result.get("reviewed_fields") and workflow.patched("document-retry-fields-v1"):
                    prior = json.loads(context_json)
                    prior["profile"] = result["reviewed_fields"]
                    context_json = json.dumps(prior, ensure_ascii=False, separators=(",", ":"))
                await self._write_status("regenerating", "\n".join(feedback))
                continue
            lookup = card["missing_fields"]
            if self._protected and result.get("recheck_fields") and workflow.patched("document-recheck-recovered-v1"):
                lookup = [*lookup, *result["recheck_fields"]]
            if lookup and not supplemented:
                supplemented = True
                # Повторный поиск не должен повышать полноту из-за исчезновения пропусков из ответа модели.
                if self._protected and workflow.patched("document-expected-fields-v1"):
                    prior = json.loads(context_json)
                    if prior.get("profile") is None or workflow.patched("document-retry-fields-v1"):
                        prior["profile"] = [*card["characteristics"], *card["missing_fields"]]
                        context_json = json.dumps(prior, ensure_ascii=False, separators=(",", ":"))
                extended = await self._find_sources(document_ids, hint, context_json, lookup)
                if self._protected and extended is None:
                    await self._security_review("no_safe_sources")
                    return
                if extended != context_json:
                    context_json = extended
                    check_sources = precheck
                    feedback = ["Проверь добавленные источники по полям: " + ", ".join(lookup)]
                    continue
            self._draft = json.dumps(card, ensure_ascii=False)
            self._review_status = "awaiting_approval"
            await self._write_status("awaiting_approval")
            return

    async def _write_status(self, status: str, error: str | None = None) -> None:
        self._revision += 1
        await workflow.execute_activity(
            write_job_status, args=[self._job_id, self._revision, status, self._attempt, self._draft, error],
            start_to_close_timeout=STATUS_TIMEOUT, retry_policy=STATUS_RETRY,
        )
        self._status = status

    @workflow.query
    def current_status(self) -> str:
        return self._status

    @workflow.query
    def can_accept_decision(self) -> bool:
        return self._status in {"awaiting_approval", "needs_review"} and self._decision is None

    @workflow.query
    def can_approve(self) -> bool:
        return self._status == "awaiting_approval" and self._decision is None

    @workflow.signal
    def decide(self, decision_id: str, status: str) -> None:
        if self._decision is not None:
            return
        approve = status == "approved" and self._review_status == "awaiting_approval"
        reject = status == "rejected" and self._review_status in {"awaiting_approval", "needs_review"}
        if approve or reject:
            self._decision_id = decision_id
            self._decision = status

    @workflow.signal
    def approve(self) -> None:
        if self.can_approve():
            self._decision = "approved"

    @workflow.signal
    def request_changes(self) -> None:
        if self.can_accept_decision():
            self._decision = "rejected"
