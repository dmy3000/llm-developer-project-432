"""Маскирование контактов в данных, передаваемых документным агентам."""
import re
from collections.abc import Iterator

MASK = "[***]"
SPACE = r"[\t \u00a0\u202f]"
GAP = rf"{SPACE}*-?{SPACE}*"
PHONE_BODY = rf"(?:\([0-9]{{3}}\)|[0-9]{{3}}){GAP}[0-9]{{3}}{GAP}[0-9]{{2}}{GAP}[0-9]{{2}}"
PHONE = re.compile(rf"(?<![\w+])(?:\+7{GAP}|8(?={SPACE}|-|\(){GAP})(?P<value>{PHONE_BODY})(?!\w)")
LABELED_PHONE = re.compile(
    rf"(\b(?:тел(?:ефон)?\.?|моб\.?|phone|телефон для связи){SPACE}*[:№]?{SPACE}*)"
    rf"(?P<value>(?:\+?[78]{GAP})?{PHONE_BODY})(?!\w)", re.IGNORECASE,
)
INN = re.compile(
    rf"(\bИНН(?:{SPACE}*/{SPACE}*КПП)?{SPACE}*[:№]?{SPACE}*)"
    rf"(?P<value>[0-9](?:(?:{SPACE}|-)?[0-9]){{11}}|[0-9](?:(?:{SPACE}|-)?[0-9]){{9}})"
    rf"(?!\w|(?:{SPACE}|-)?[0-9])", re.IGNORECASE,
)
EMAIL = re.compile(r"(?<![\w.+-])[\w.+%'-]+\s*@\s*(?:[\w-]+\s*\.\s*)+[\w-]{2,}(?![\w-])")


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _strings(item)


def redact_payload(payload, *, known_from: object = None):
    """Маскирует контакты, включая повтор номера без подписи в другом поле."""
    numbers = set()
    for value in _strings((payload, known_from)):
        for pattern in (PHONE, LABELED_PHONE, INN):
            for contact in pattern.finditer(value):
                digits = re.sub(r"\D", "", contact["value"])
                if pattern is not INN:
                    digits = digits[-10:]
                    numbers.update((f"7{digits}", f"8{digits}"))
                numbers.add(digits)
    alternatives = [
        r"[\s()\-]*".join(digits) for digits in sorted(numbers, key=lambda value: (-len(value), value))
    ]
    known = re.compile(r"(?<![\w+])(?:\+?(?:" + "|".join(alternatives) + r"))(?!\w)") if alternatives else None

    def redact(value):
        if isinstance(value, str):
            result = EMAIL.sub(MASK, value)
            result = PHONE.sub(MASK, result)
            for pattern in (LABELED_PHONE, INN):
                result = pattern.sub(lambda match: match[1] + MASK, result)
            return known.sub(MASK, result) if known else result
        if isinstance(value, dict):
            return {redact(key): redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    return redact(payload)
