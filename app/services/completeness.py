"""Оценка полноты по извлечённым полям после проверки источников."""
from collections.abc import Iterable

from app.schemas.cards import field_key


def _key(name: str) -> str:
    # Только для сравнения названий. Значения и цитаты остаются дословными.
    return field_key(name.replace("-", " ")).replace("ё", "е")


def completeness(confirmed: Iterable[str], expected: Iterable[str]) -> tuple[list[str], float]:
    known = {_key(name) for name in confirmed}
    fields = {}
    for name in expected:
        if key := _key(name):
            fields.setdefault(key, name.strip())
    missing = [name for key, name in fields.items() if key not in known]
    # Одиночное наблюдение без других ожидаемых полей не доказывает полноту спецификации.
    if len(fields) < 2:
        return missing, 0.0
    return missing, len(known.intersection(fields)) / len(fields)
