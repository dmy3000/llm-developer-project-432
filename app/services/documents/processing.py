"""Разбор документа и публикация результатов."""
from app.core.db import connection
from app.repositories import documents
from app.services.documents.common import DocumentError
from app.services.documents.parsing import parse_document


def process_document(document_id: str) -> None:
    with connection() as conn:
        source = documents.start_processing(conn, document_id)
    if source is None:
        return

    kind, data = source
    try:
        fragments = parse_document(data, kind)
    except DocumentError as error:
        with connection() as conn:
            documents.record_error(conn, document_id, "rejected", str(error))
        return

    with connection() as conn:
        documents.publish(conn, document_id, fragments)
