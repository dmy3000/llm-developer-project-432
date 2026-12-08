"""Стоимость вызова по тарифу без арифметики с плавающей точкой."""
from decimal import Decimal, localcontext

from app.core.config import ModelRate, settings


def cost_usd(rate: ModelRate | None, inputs: int | None, outputs: int | None) -> Decimal | None:
    if rate is None or inputs is None or outputs is None:
        return None
    with localcontext(prec=50):
        return (rate.input_per_million * inputs + rate.output_per_million * outputs) / Decimal(1_000_000)


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> Decimal | None:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Расход токенов должен быть неотрицательным")
    return cost_usd(settings.llm_rates.get(model), input_tokens, output_tokens)
