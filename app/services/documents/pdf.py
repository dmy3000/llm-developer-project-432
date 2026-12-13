"""Постраничное чтение текстового слоя PDF."""
import re
from collections import Counter
from collections.abc import Iterator
from io import BytesIO

from pypdf import PdfReader

from app.services.documents.common import (
    DocumentError,
    Fragment,
    PdfNoTextLayer,
    normalize,
    text_chunks,
)

PAGE_NUMBER = re.compile(r"\b(?:стр\.?|страница|page)\s*\d+(?:\s+из\s+\d+)?$", re.IGNORECASE)
ARTICLE = re.compile(r"(?im)^\s*(?:артикул|sku)\b[ \t]*[:—–]?[ \t]*(?:\n[ \t]*)?([\w./-]+)[ \t]*$")
BRAND = re.compile(r"(?im)^\s*(?:бренд|торговая марка|brand)\b[ \t]*[:—–]?[ \t]*(?:\n[ \t]*)?([^\n]+)$")


def _edge_key(line: str) -> str:
    return PAGE_NUMBER.sub("страница №", normalize(line)).casefold()


def without_running_headers(pages: list[list[str]]) -> Iterator[list[str]]:
    nonempty = [lines for lines in pages if lines]
    first = Counter(_edge_key(lines[0]) for lines in nonempty)
    last = Counter(_edge_key(lines[-1]) for lines in nonempty)
    threshold = max(2, len(nonempty) // 2 + 1)
    for lines in pages:
        if len(lines) < 3:
            yield lines
            continue
        start = int(first[_edge_key(lines[0])] >= threshold)
        end = len(lines) - int(last[_edge_key(lines[-1])] >= threshold)
        yield lines[start:end]


def _single_match(pattern: re.Pattern, text: str) -> str | None:
    values = {normalize(value) for value in pattern.findall(text)}
    return next(iter(values)) if len(values) == 1 else None


def _page_text(lines: list[str]) -> str:
    # Сохраняем границы ячеек однозначной двухколоночной таблицы до свёртки пробелов.
    for index, key in enumerate(lines[:-1]):
        if key.casefold() != "параметр" or lines[index + 1].casefold() != "значение":
            continue
        cells = [normalize(line) for line in lines[index + 2:]]
        labels = cells[::2]
        if (len(cells) >= 4 and len(cells) % 2 == 0 and len(set(labels)) == len(labels)
                and all(re.fullmatch(r"[^\W\d_][\w /,()%-]{0,79}", label) for label in labels)):
            rows = [f"{label}\t{value}" for label, value in zip(labels, cells[1::2], strict=True)]
            return "\n".join([normalize("\n".join(lines[:index + 2])), *rows])
    return normalize("\n".join(lines))


def parse(data: bytes) -> Iterator[Fragment]:
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise DocumentError("PDF защищён паролем")
    pages = [[line.strip() for line in page.extract_text().splitlines() if normalize(line)] for page in reader.pages]
    if not any(pages):
        raise PdfNoTextLayer("В PDF отсутствует текстовый слой. Для скана требуется OCR")
    document_text = "\n".join(line for lines in pages for line in lines)
    article = _single_match(ARTICLE, document_text)
    brand = _single_match(BRAND, document_text)
    for page, lines in enumerate(without_running_headers(pages), start=1):
        section = next((normalize(line) for line in lines if not PAGE_NUMBER.search(line)), f"Страница {page}")
        for chunk in text_chunks(_page_text(lines)):
            yield Fragment(chunk, page, "physical", section, {"page": page}, article, brand)
