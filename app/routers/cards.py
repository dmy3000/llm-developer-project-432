"""Синхронный вариант: весь пайплайн внутри запроса (шаг 1 практики)."""
from fastapi import APIRouter, HTTPException

from app.schemas import JobIn, StructuredCard
from app.services.structured import (
    CardFactsError,
    StructuredOutputError,
    run_structured_pipeline,
)

router = APIRouter(tags=["cards"])


@router.post("/cards", response_model=StructuredCard)
async def create_card(body: JobIn) -> StructuredCard:
    try:
        return await run_structured_pipeline(body.supplier_text)
    except CardFactsError as error:
        raise HTTPException(502, str(error)) from error
    except StructuredOutputError as error:
        raise HTTPException(502, str(error)) from error
