"""Чтение текстового PDF."""
from app.parsers.normalizer import Block, as_blocks
from app.services.documents.common import PdfNoTextLayer
from app.services.documents.parsing import parse_document

__all__ = ["PdfNoTextLayer", "parse_pdf"]


def parse_pdf(data: bytes) -> list[Block]:
    return as_blocks(parse_document(data, "pdf"))
