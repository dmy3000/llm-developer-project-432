"""Чтение спецификаций XLSX с заголовками в первой строке листа."""
from collections.abc import Iterator
from io import BytesIO

from openpyxl import load_workbook

from app.services.documents.common import Fragment, normalize, table_row


def parse(data: bytes) -> Iterator[Fragment]:
    workbook = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        for page, sheet in enumerate(workbook.worksheets, start=1):
            sheet.reset_dimensions()
            rows = sheet.iter_rows(values_only=True)
            headers = tuple(normalize(str(cell)) if cell is not None else "" for cell in next(rows, ()))
            for row, cells in enumerate(rows, start=2):
                content, article, brand = table_row(headers, cells)
                if content:
                    yield Fragment(
                        content, page, "logical", sheet.title,
                        {"sheet": sheet.title, "row": row}, article, brand,
                        (headers, tuple(normalize(str(cell)) if cell is not None else "" for cell in cells)),
                    )
    finally:
        workbook.close()
