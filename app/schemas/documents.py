from typing import Literal

from pydantic import BaseModel

DocumentStatus = Literal["pending", "processing", "indexed", "rejected", "failed"]


class DocumentAccepted(BaseModel):
    id: str
    status: DocumentStatus


class DocumentOut(DocumentAccepted):
    filename: str
    fragment_count: int
    error: str | None
