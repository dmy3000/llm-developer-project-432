"""Сборка фрагментов из загруженного документа."""


def parse_to_chunks(content: bytes, kind: str, doc_id: str) -> list[dict]:
    from app.core.config import settings
    from app.parsers.chunker import chunk_blocks
    from app.parsers.normalizer import as_blocks
    from app.services.documents.parsing import (
        DocumentTooLarge,
        InvalidFormat,
        check_format,
        parse_document,
    )

    if kind not in {"pdf", "docx", "xlsx"}:
        raise InvalidFormat("Поддерживаются только PDF, DOCX и XLSX")
    if len(content) > settings.document_max_bytes:
        raise DocumentTooLarge("Документ превышает лимит размера")
    check_format(content, kind, settings.document_max_bytes)
    return chunk_blocks(as_blocks(parse_document(content, kind)), doc_id)
