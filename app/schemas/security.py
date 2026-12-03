"""Данные проверки документа, которые можно хранить и показывать в API."""
from typing import Literal

from pydantic import BaseModel, Field

SecurityReason = Literal[
    "prompt_injection", "detector_unavailable", "detector_budget", "fragment_limit",
    "exclusion_threshold", "no_safe_sources", "unsafe_output", "screening_failed",
]


class DocumentSecurity(BaseModel):
    document_id: str
    checked_fragments: int = 0
    excluded_fragments: int = 0
    masked: dict[str, int] = Field(default_factory=dict)
    reasons: dict[SecurityReason, int] = Field(default_factory=dict)


class SecurityReport(BaseModel):
    documents: list[DocumentSecurity] = Field(default_factory=list)
    detector_calls: int = 0
    review_reason: SecurityReason | None = None


class SecurityScreening(BaseModel):
    report: SecurityReport
    allowed: list[str] = Field(default_factory=list)
    masked_fields: dict[str, dict] = Field(default_factory=dict)
