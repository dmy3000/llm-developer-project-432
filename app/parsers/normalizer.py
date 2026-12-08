"""Общая форма разобранного блока с сохранением координат источника."""
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Literal

from app.services.documents.common import Fragment, PageKind
from app.services.documents.common import normalize as clean_text
from app.services.documents.pdf import without_running_headers


@dataclass(frozen=True)
class Block:
    kind: Literal["text", "table"]
    content: str
    page: int = 1
    section: str = "Основной текст"
    rows: list[list[str]] = field(default_factory=list)
    page_kind: PageKind = "physical"
    location: dict[str, int | str] = field(default_factory=dict)
    article: str | None = None
    brand: str | None = None


def as_blocks(fragments: list[Fragment]) -> list[Block]:
    return [Block("table" if fragment.rows else "text", fragment.content, fragment.page, fragment.section,
                  [list(row) for row in fragment.rows], fragment.page_kind,
                  fragment.location, fragment.article, fragment.brand) for fragment in fragments]


def normalize(blocks: list[Block]) -> list[Block]:
    pages = defaultdict(list)
    for index, block in enumerate(blocks):
        if block.kind == "text" and block.page_kind == "physical":
            pages[block.page].append(index)
    cleaned = [replace(block, content=clean_text(block.content), section=clean_text(block.section),
                       rows=[[clean_text(cell) for cell in row] for row in block.rows]) for block in blocks]
    include = set(range(len(cleaned)))
    originals = [[cleaned[index].content for index in indices] for indices in pages.values()]
    for indices, original, kept in zip(pages.values(), originals, without_running_headers(originals), strict=True):
        if len(kept) < len(original) and kept[0] != original[0]:
            include.remove(indices[0])
        if len(kept) < len(original) and kept[-1] != original[-1]:
            include.remove(indices[-1])
    return [block for index, block in enumerate(cleaned) if index in include and (block.content or block.rows)]
