"""Активности карточки с проверяемыми источниками."""
from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.core.db import connection
from app.core.logging import get_logger
from app.repositories import documents, jobs
from app.schemas.cards import read_card_result
from app.services import document_cards, embeddings, search_index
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
            raise ApplicationError(f"{document.filename}: {document.error}", non_retryable=True)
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
async def generate_document_card_activity(context_json: str, feedback: list[str]) -> str:
    context = document_cards.CardContext.model_validate_json(context_json)
    return await _model_activity(document_cards.generate_document_card(context, feedback))


@activity.defn
async def check_document_card_activity(context_json: str, generation_json: str, document_ids: list[str]) -> str:
    context = document_cards.CardContext.model_validate_json(context_json)
    generation = document_cards.Generation.model_validate_json(generation_json)
    if generation.proposal is None:
        return document_cards.Verification(issues=generation.issues).model_dump_json()
    return await _model_activity(document_cards.verify_document_card(context, generation.proposal, document_ids))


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
