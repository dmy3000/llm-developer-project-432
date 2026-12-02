"""Блокирующие операции обработки документов для потока воркера."""
from temporalio import activity
from temporalio.exceptions import ApplicationError

from app.core.db import connection
from app.repositories import documents
from app.services.documents.processing import process_document


@activity.defn
def process_document_activity(document_id: str) -> bool:
    try:
        return process_document(document_id)
    except LookupError as error:
        raise ApplicationError(str(error), non_retryable=True) from None


@activity.defn
def fail_document_activity(document_id: str) -> None:
    with connection() as conn:
        documents.record_error(conn, document_id, "failed", "Не удалось обработать документ после повторных попыток")
