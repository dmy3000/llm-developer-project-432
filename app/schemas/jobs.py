from pydantic import BaseModel

from app.schemas.cards import CardResult


class JobIn(BaseModel):
    supplier_text: str


class JobOut(BaseModel):
    id: str
    status: str
    attempts: int
    result: CardResult | None = None
    error: str | None = None
