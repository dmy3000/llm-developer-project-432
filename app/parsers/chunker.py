"""Подготовка индексируемых фрагментов с метаданными источника."""
from collections.abc import Iterator

from app.parsers.normalizer import Block
from app.services.documents.common import table_row, text_chunks


def _chunks(block: Block) -> Iterator[tuple[str, str | None, str | None, dict]]:
    if block.kind == "text":
        for text in text_chunks(block.content):
            yield text, block.article, block.brand, block.location
    elif "row" in block.location or len(block.rows) < 2:
        yield block.content, block.article, block.brand, block.location
    else:
        headers, *rows = block.rows
        for number, row in enumerate(rows, 2):
            text, article, brand = table_row(tuple(headers), tuple(row))
            yield text, article, brand, {**block.location, "row": number}


def chunk_blocks(blocks: list[Block], doc_id: str) -> list[dict]:
    chunks = []
    for block in blocks:
        for text, article, brand, location in _chunks(block):
            if not text.strip():
                continue
            metadata = {"doc_id": doc_id, "page": block.page, "section": block.section,
                        "page_kind": block.page_kind, "location": location}
            if article:
                metadata["articul"] = article
            if brand:
                metadata["brand"] = brand
            chunks.append({"text": text, "metadata": metadata})
    return chunks
