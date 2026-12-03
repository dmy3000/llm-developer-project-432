from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.schemas.cards import CardResult
from app.schemas.security import SecurityReport


class JobIn(BaseModel):
    supplier_text: str


DocumentId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[^\x00]*$")]
ProductHint = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500, pattern=r"^[^\x00]*$")]


class DocumentJobIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_ids: list[DocumentId] = Field(min_length=1, max_length=12)
    hint: ProductHint | None = None

    @field_validator("document_ids")
    @classmethod
    def normalize_ids(cls, values: list[str]) -> list[str]:
        return sorted(set(values))


class DocumentJobAccepted(BaseModel):
    id: str
    workflow_id: str


class JobOut(BaseModel):
    id: str
    status: str
    attempts: int
    result: CardResult | None = None
    error: str | None = None
    security: SecurityReport | None = None
