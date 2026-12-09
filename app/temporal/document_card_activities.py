"""Активности карточки с проверяемыми источниками."""
import asyncio

from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.core.config import settings
from app.core.db import connection
from app.core.logging import get_logger
from app.llm.privacy import ContactMasker
from app.repositories import documents, jobs, search
from app.schemas.cards import read_card_result
from app.schemas.security import SecurityReason
from app.services import document_cards, document_security, embeddings, search_index
from app.temporal.activities import _model_activity

log = get_logger(__name__)


@activity.defn
def document_card_inputs_ready(document_ids: list[str]) -> bool:
    with connection() as conn:
        selected = documents.get_many(conn, document_ids)
    if len(selected) != len(document_ids):
        raise ApplicationError("Один или несколько документов отсутствуют", non_retryable=True)
    for document in selected:
        if document.status in {"rejected", "failed"}:
            message = ContactMasker().mask(f"{document.filename}: {document.error}")[0]
            raise ApplicationError(message, non_retryable=True)
    return all(document.status == "indexed" for document in selected)


@activity.defn
def index_document_card_inputs(document_ids: list[str]) -> None:
    try:
        for document_id in document_ids:
            search_index.backfill(document_id)
    except embeddings.EmbeddingError as error:
        raise ApplicationError(str(error), non_retryable=True) from None


@activity.defn
def find_document_card_sources(
    document_ids: list[str], hint: str | None, prior_json: str | None, missing: list[str],
) -> str:
    prior = document_cards.CardContext.model_validate_json(prior_json) if prior_json is not None else None
    try:
        context = document_cards.find_context(document_ids, hint, prior, missing)
    except (embeddings.EmbeddingError, document_cards.TargetArticleError) as error:
        raise ApplicationError(str(error), non_retryable=True) from None
    if not context.fragments:
        raise ApplicationError("В выбранных документах не найден подходящий контекст", non_retryable=True)
    return context.model_dump_json()


@activity.defn
async def screen_document_card_inputs(job_id: str, document_ids: list[str]) -> str:
    def load_inputs():
        with connection() as conn:
            existing = jobs.load_document_screening(conn, job_id)
            if existing is not None:
                return existing, []
            fragments = search.screening_fragments(conn, document_ids, settings.document_security_max_fragments + 1)
            return None, fragments

    def save(screening):
        with connection() as conn:
            return jobs.store_document_screening(conn, job_id, screening)

    async def screen_inputs():
        existing, fragments = await asyncio.to_thread(load_inputs)
        if existing is not None:
            return existing.report
        screening = await document_security.screen(document_ids, fragments)
        return (await asyncio.to_thread(save, screening)).report

    return await _model_activity(screen_inputs())


@activity.defn
def find_screened_document_card_sources(
    job_id: str, document_ids: list[str], hint: str | None, prior_json: str | None, missing: list[str],
) -> str | None:
    with connection() as conn:
        screening = jobs.load_document_screening(conn, job_id)
        if screening is None or screening.report.review_reason is not None:
            return None
        if hint and hint.strip() in {"[INN_1]", "[CARD_1]", "[PHONE_1]"}:
            # Числовой артикул мог совпасть с форматом контакта. Сверяем его с индексом в activity.
            original = (jobs.document_job_hint(conn, job_id) or "").strip()
            if original.isdecimal() and original in search.document_articles(conn, document_ids):
                hint = original
    prior = document_cards.CardContext.model_validate_json(prior_json) if prior_json is not None else None
    if prior is not None and (not prior.protected or not {f.id for f in prior.fragments}.issubset(screening.allowed)):
        return None
    hint, selector = document_cards.split_power_hint(hint)
    if prior is not None and prior.power_selector is not None:
        selector = prior.power_selector
    model_hint = prior.model_hint if prior is not None else None
    if prior is None and hint:
        selection = document_cards.power_evidence(document_cards.CardContext(fragments=[], model_hint=hint),
                                                  document_ids, screening)
        if selection.selected and selection.selected.model:
            model_hint = hint
    try:
        context = document_cards.find_context(document_ids, hint, prior, missing, screening=screening,
                                              model_hint=model_hint)
    except embeddings.EmbeddingError as error:
        raise ApplicationError("Поиск по документам недоступен", non_retryable=True) from error
    except document_cards.TargetArticleError as error:
        message = ContactMasker().mask(str(error))[0]
        raise ApplicationError(message, non_retryable=True) from None
    context = context.model_copy(update={
        "model_hint": model_hint, "screening_job_id": job_id, "structured_draft": True,
        "power_selector": selector, "source_claims": {}, "power_review": None,
    })
    if model_hint:
        context = document_cards.restrict_context_to_model(context, document_ids, screening)
    context = document_cards.prepare_power_claims(context, document_ids, screening)
    context = document_cards.prepare_table_quantities(context)
    return context.model_dump_json() if context.fragments else None


@activity.defn
def record_document_security_review(job_id: str, revision: int, attempts: int, reason: SecurityReason) -> None:
    with connection() as conn:
        saved = jobs.write_security_review(conn, job_id, activity.info().workflow_id, revision, attempts, reason)
    if not saved:
        raise ApplicationError("Проверка безопасности не связана с задачей", non_retryable=True)
    log.info("document_security_review", job_id=job_id, reason=reason)


@activity.defn
def check_document_power_sources(job_id: str, document_ids: list[str], context_json: str) -> str | None:
    context = document_cards.CardContext.model_validate_json(context_json)
    with connection() as conn:
        screening = jobs.load_document_screening(conn, job_id)
    if (screening is None or screening.report.review_reason is not None or not context.protected
            or not {fragment.id for fragment in context.fragments}.issubset(screening.allowed)):
        raise ApplicationError("Не подтверждены допущенные источники для проверки мощности", non_retryable=True)
    issue, fragment_ids = document_cards.power_source_review(context, document_ids, screening)
    if fragment_ids:
        log.info("document_power_source_conflict", job_id=job_id, fragment_ids=fragment_ids)
    return issue or document_cards.table_source_review(context, document_ids, screening)


@activity.defn
async def generate_document_card_activity(context_json: str, feedback: list[str]) -> str:
    context = document_cards.CardContext.model_validate_json(context_json)
    return await _model_activity(document_cards.generate_document_card(context, feedback))


@activity.defn
async def check_document_card_activity(context_json: str, generation_json: str, document_ids: list[str]) -> str:
    context = document_cards.CardContext.model_validate_json(context_json)
    generation = document_cards.Generation.model_validate_json(generation_json)
    if generation.proposal is None:
        return document_cards.Verification(issues=generation.issues).model_dump_json()
    def load_screening():
        with connection() as conn:
            return jobs.load_document_screening(conn, context.screening_job_id)

    screening = await asyncio.to_thread(load_screening) if context.screening_job_id else None
    if context.screening_job_id and screening is None:
        raise ApplicationError("Не подтверждены допущенные источники для проверки мощности", non_retryable=True)
    return await _model_activity(document_cards.verify_document_card(context, generation.proposal, document_ids, screening))


@activity.defn
def persist_document_card_decision(
    job_id: str, revision: int, decision_id: str, status: str, draft_json: str | None,
) -> None:
    result = read_card_result(draft_json) if draft_json is not None else None
    with connection() as conn:
        saved = jobs.write_document_decision(
            conn, job_id, activity.info().workflow_id, revision, decision_id, status, result,
        )
    if not saved:
        raise ApplicationError("Не удалось сохранить решение по этой задаче", non_retryable=True)
    log.info("job_status_written", job_id=job_id, status=status, revision=revision)
