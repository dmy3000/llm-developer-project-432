"""Чтение абзацев и целых таблиц DOCX."""
from dataclasses import replace
from itertools import groupby

from app.parsers.normalizer import Block, as_blocks
from app.services.documents.parsing import parse_document


def parse_docx(data: bytes) -> list[Block]:
    blocks = []
    fragments = as_blocks(parse_document(data, "docx"))
    for table_number, group in groupby(fragments, key=lambda block: block.location.get("table")):
        parts = list(group)
        first = parts[0]
        if table_number is None or len(first.rows) == 1:
            blocks.extend(parts)
            continue

        rows_by_number = {int(part.location["row"]): part.rows[1] for part in parts}
        # Пропуски сохраняют номера строк, даже если исходный парсер отбросил пустые ячейки.
        rows = [first.rows[0], *(rows_by_number.get(number, []) for number in range(2, max(rows_by_number) + 1))]
        blocks.append(replace(first, content="\n".join(part.content for part in parts), rows=rows,
                              location={"table": table_number}, article=None, brand=None))
    return blocks
