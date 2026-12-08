"""Маскирование контактов в данных, передаваемых документным агентам."""
import re
from collections.abc import Iterator
from dataclasses import dataclass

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
EMAIL = re.compile(
    rf"(?<![\w.+-])[\w.+%'-]+{SPACE}*@{SPACE}*"
    rf"(?:(?:[\w-]+\.)+[\w-]{{2,}}|(?:[\w-]+{SPACE}*\.{SPACE}*)+[\w-]{{2,}})(?![\w-])"
)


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
                if pattern is INN and not valid_inn(digits):
                    continue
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
            result = LABELED_PHONE.sub(lambda match: match[1] + MASK, result)
            result = INN.sub(
                lambda match: match[1] + MASK if valid_inn(_digits(match["value"])) else match[0], result,
            )
            return known.sub(MASK, result) if known else result
        if isinstance(value, dict):
            return {redact(key): redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [redact(item) for item in value]
        return value

    return redact(payload)


def valid_inn(digits: str) -> bool:
    if len(digits) not in {10, 12} or not digits.isdecimal() or len(set(digits)) == 1:
        return False

    def digit(weights):
        return sum(int(number) * weight for number, weight in zip(digits, weights)) % 11 % 10

    if len(digits) == 10:
        return digit((2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(digits[-1])
    return digit((7, 2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(digits[-2]) and (
        digit((3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(digits[-1])
    )


def valid_card(digits: str) -> bool:
    if not 13 <= len(digits) <= 19 or not digits.isdecimal() or len(set(digits)) == 1:
        return False
    total = 0
    for index, value in enumerate(reversed(digits)):
        digit = int(value) * (2 if index % 2 else 1)
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


CARD = re.compile(r"(?<![\w+])(?:[0-9][ \t\u00a0\u202f-]?){12,18}[0-9](?!\w|[- ]?[0-9])")
BARE_PHONE = re.compile(r"(?<![\w+])[78][0-9]{10}(?!\w)")
BARE_INN = re.compile(r"(?<![\w+])(?:[0-9]{12}|[0-9]{10})(?!\w)")
NUMBER_REPEAT = re.compile(r"(?<![\w+])\+?(?:[0-9][ \t\u00a0\u202f()-]{0,2}){9,18}[0-9](?!\w)")
PRODUCT_NUMBER = re.compile(r"\b(?:артикул|sku|модель|цена|стоимость|код товара)[^:;\n]{0,30}:\s*$", re.IGNORECASE)
PRODUCT_KEYS = {"артикул", "article", "sku", "id", "document_id", "fragment_id"}


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


@dataclass(frozen=True)
class MaskedEntity:
    kind: str
    start: int
    end: int
    replacement: str


class ContactMasker:
    """Стабильные метки в пределах задачи. Исходные значения остаются в памяти activity."""

    def __init__(self) -> None:
        self.labels: dict[tuple[str, str], str] = {}
        self.counts: dict[str, int] = {}

    def mask(self, text: str, *, product_identifier: bool = False) -> tuple[str, dict[str, int]]:
        cleaned, entities = self.mask_entities(text, product_identifier=product_identifier)
        hits = {}
        for entity in entities:
            hits[entity.kind] = hits.get(entity.kind, 0) + 1
        return cleaned, hits

    def mask_entities(self, text: str, *, product_identifier: bool = False) -> tuple[str, list[MaskedEntity]]:
        spans = []
        rules = (("email", EMAIL), ("phone", PHONE), ("phone", LABELED_PHONE), ("inn", INN),
                 ("phone", BARE_PHONE), ("inn", BARE_INN), ("card", CARD))
        for kind, pattern in rules:
            for match in pattern.finditer(text):
                named = "value" in match.groupdict()
                raw = match["value"] if named else match[0]
                start, end = match.span("value" if named and pattern is not PHONE else 0)
                canonical = raw.casefold() if kind == "email" else _digits(raw)
                if kind == "inn" and not valid_inn(canonical):
                    continue
                if pattern in {CARD, BARE_INN, BARE_PHONE} and (
                    product_identifier or PRODUCT_NUMBER.search(text[max(0, start - 60):start])
                ):
                    continue
                if kind == "card" and not valid_card(canonical):
                    continue
                if kind == "phone":
                    canonical = canonical[-10:]
                if not any(start < old_end and end > old_start for old_start, old_end, *_ in spans):
                    spans.append((start, end, kind, canonical))

        # Номер, уже опознанный рядом с меткой, может повторяться в другой части документа.
        if self.labels and not product_identifier:
            for match in NUMBER_REPEAT.finditer(text):
                start, end = match.span()
                if PRODUCT_NUMBER.search(text[max(0, start - 60):start]) or any(
                    start < old_end and end > old_start for old_start, old_end, *_ in spans
                ):
                    continue
                digits = _digits(match[0])
                for kind, canonical in (("inn", digits), ("phone", digits[-10:]), ("card", digits)):
                    if (kind, canonical) in self.labels:
                        spans.append((start, end, kind, canonical))
                        break

        pieces = []
        entities = []
        offset = 0
        for start, end, kind, canonical in sorted(spans):
            key = (kind, canonical)
            if key not in self.labels:
                self.counts[kind] = self.counts.get(kind, 0) + 1
                self.labels[key] = f"[{kind.upper()}_{self.counts[kind]}]"
            replacement = self.labels[key]
            entities.append(MaskedEntity(kind, start, end, replacement))
            pieces.extend((text[offset:start], replacement))
            offset = end
        pieces.append(text[offset:])
        return "".join(pieces), entities

    def payload(self, value):
        if isinstance(value, str):
            return self.mask(value)[0]
        if isinstance(value, dict):
            return {
                self.mask(key)[0]: self.mask(item, product_identifier=True)[0]
                if isinstance(item, str) and key.casefold() in PRODUCT_KEYS else self.payload(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.payload(item) for item in value]
        return value
