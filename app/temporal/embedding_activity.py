"""Индексация фрагментов после завершения разбора."""
from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.services.embeddings import EmbeddingError
from app.services.search_index import backfill


@activity.defn
def index_document_activity(document_id: str) -> int:
    try:
        return backfill(document_id)
    except EmbeddingError as error:
        raise ApplicationError(str(error), non_retryable=True) from None
