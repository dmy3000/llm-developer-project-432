"""Маскирование персональных данных без возврата исходных значений."""
from app.llm.privacy import ContactMasker, MaskedEntity


def mask_pii(text: str) -> tuple[str, list[MaskedEntity]]:
    return ContactMasker().mask_entities(text)


def contains_pii(text: str) -> bool:
    return bool(mask_pii(text)[1])
