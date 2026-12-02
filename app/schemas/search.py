from typing import Literal

from pydantic import BaseModel

SearchMode = Literal["semantic", "keyword", "hybrid"]


class SearchHit(BaseModel):
    id: str
    document_id: str
    filename: str
    ordinal: int
    content: str
    score: float
    page: int
    page_kind: Literal["physical", "logical"]
    section: str
    location: dict[str, int | str]
    article: str | None
    brand: str | None
