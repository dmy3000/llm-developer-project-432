"""Чтение абзацев и таблиц DOCX в порядке документа."""
from collections.abc import Iterator
from io import BytesIO

from docx import Document
from docx.text.paragraph import Paragraph

from app.services.documents.common import Fragment, normalize, table_row, text_chunks


def parse(data: bytes) -> Iterator[Fragment]:
    document = Document(BytesIO(data))
    page = 1
    section = "Основной текст"
    emitted = False
    paragraphs = tables = 0

    for element in document.iter_inner_content():
        if isinstance(element, Paragraph):
            paragraphs += 1
            text = normalize(element.text)
            if not text:
                continue
            if element.style.style_id.startswith("Heading") or element.style.name.startswith(("Heading ", "Заголовок ")):
                if emitted:
                    page += 1
                section = text
            emitted = True
            for chunk in text_chunks(text):
                yield Fragment(chunk, page, "logical", section, {"paragraph": paragraphs})
        else:
            tables += 1
            rows = element.rows
            if not rows:
                continue
            first_row = tuple(normalize(cell.text) for cell in rows[0].cells)
            if len(rows) == 1:
                content = " | ".join(cell for cell in first_row if cell)
                if content:
                    emitted = True
                    yield Fragment(content, page, "logical", section, {"table": tables, "row": 1}, rows=(first_row,))
                continue
            for row, item in enumerate(rows[1:], start=2):
                cells = tuple(normalize(cell.text) for cell in item.cells)
                content, article, brand = table_row(first_row, cells)
                if content:
                    emitted = True
                    yield Fragment(
                        content, page, "logical", section, {"table": tables, "row": row},
                        article, brand, (first_row, cells),
                    )
