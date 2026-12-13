"""Маскирование персональных данных без возврата исходных значений."""
from app.llm.privacy import ContactMasker, MaskedEntity, valid_inn


def _inn_checksum(digits: str) -> bool:
    return valid_inn(digits)


def mask_pii(text: str) -> tuple[str, list[MaskedEntity]]:
    return ContactMasker().mask_entities(text)


def contains_pii(text: str) -> bool:
    return bool(mask_pii(text)[1])
