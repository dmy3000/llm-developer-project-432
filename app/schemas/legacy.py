"""Формат сохранённых карточек до шага 4."""
from pydantic import BaseModel, Field


class CardDraft(BaseModel):
    """Формат сохранённых карточек до шага 4."""

    title: str = Field(description="Заголовок карточки, до 60 символов")
    description: str = Field(description="Описание на 3-4 предложения")
    characteristics: dict[str, str] = Field(default_factory=dict)
    benefits: list[str] = Field(default_factory=list)
