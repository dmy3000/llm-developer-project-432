"""Нормализованный фрагмент документа и правила разбиения."""
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

DocumentFormat = Literal["pdf", "docx", "xlsx"]
PageKind = Literal["physical", "logical"]
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
LIGATURES = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
    "\u00ad": None, "\x00": None,
})
SOFT_WRAP = re.compile(r"([^\W\d_])(?:\u00ad[ \t]*\n[ \t]*(?=[^\W\d_])|-[ \t]*\n[ \t]*(?=[a-zа-яё]))")
HYPHEN_WRAP = re.compile(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)")


class DocumentError(ValueError):
    """Файл нельзя разобрать. Сообщение пригодно для выдачи через API."""


class PdfNoTextLayer(DocumentError):
    """PDF без текстового слоя."""


@dataclass(frozen=True)
class Fragment:
    content: str
    page: int
    page_kind: PageKind
    section: str
    location: dict[str, int | str]
    article: str | None = None
    brand: str | None = None
    rows: tuple[tuple[str, ...], ...] = ()


def normalize(text: str) -> str:
    text = SOFT_WRAP.sub(r"\1", text.replace("\r\n", "\n"))
    text = unicodedata.normalize("NFC", HYPHEN_WRAP.sub("-", text).translate(LIGATURES))
    return " ".join(text.split())


def text_chunks(text: str) -> Iterator[str]:
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            word_end = text.rfind(" ", start + CHUNK_SIZE - CHUNK_OVERLAP, end)
            if word_end != -1:
                end = word_end
        yield text[start:end].strip()
        if end == len(text):
            break
        next_start = end - CHUNK_OVERLAP
        word_start = text.rfind(" ", next_start - 30, next_start)
        start = word_start + 1 if word_start != -1 else next_start


def table_row(headers: tuple[str, ...], cells: tuple[object, ...]) -> tuple[str, str | None, str | None]:
    fields = []
    article = brand = None
    if not any(cell is not None and normalize(str(cell)) for cell in cells):
        return "", None, None
    for index, cell in enumerate(cells + (None,) * (len(headers) - len(cells)), start=1):
        value = normalize(str(cell)) if cell is not None else ""
        header = headers[index - 1] if index <= len(headers) else ""
        if not value:
            if header:
                fields.append(f"{header.rstrip(':')}:")
            continue
        if not header:
            raise DocumentError(f"В таблице отсутствует заголовок колонки {index}")
        key = header.casefold().rstrip(":")
        if key in {"артикул", "sku"}:
            article = value
        elif key in {"бренд", "торговая марка", "brand"}:
            brand = value
        fields.append(f"{header.rstrip(':')}: {value}")
    return "; ".join(fields), article, brand
