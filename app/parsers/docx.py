"""Чтение блоков и строк таблиц DOCX."""
from app.parsers.normalizer import Block, as_blocks
from app.services.documents.parsing import parse_document


def parse_docx(data: bytes) -> list[Block]:
    return as_blocks(parse_document(data, "docx"))
