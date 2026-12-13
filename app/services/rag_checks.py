"""Общие проверки документных карточек до и после вызова критика."""
import re
from collections.abc import Collection, Iterable, Iterator

from app.schemas.cards import CritiqueReport, field_key
from app.services.json_utils import read_json_object
from app.services.table_evidence import check_cells, table_cells

NUMBERS = re.compile(r"[+\-−]?\d+(?:[.,]\d+)*")


FIELD_RECORD = re.compile(
    r"(?<!\w)(?P<label>(?i:(?:(?:пиковая|номинальная|максимальная|потребляемая) )?мощность|"
    r"гарантия|артикул|бренд|модель|количество скоростей|материал ножки)|"
    r"[А-ЯЁA-Z][а-яёa-z]+(?: [а-яёa-z]+){0,3})(?:,\s*(?i:[км]?вт))?\s*(?::|[—–])\s*",
)
BARE_QUANTITY_RECORD = re.compile(
    r"(?<!\w)(?P<label>(?:(?:пиковая|номинальная|максимальная|потребляемая) )?мощность|"
    r"гарантия(?= +\d+(?:[.,]\d+)? +(?:д\w+|месяц\w*|год\w*|лет)[, ]+только +(?:для|на)\b))"
    r"[ \t]+(?=(?:до |от |не менее |не более )?\d)", re.IGNORECASE,
)
RECORD_END = re.compile(r"[!?;\n]|\.(?:\s|$)")


def field_records(text: str, *, include_bare_quantities: bool = True) -> Iterator[tuple[str, str, str]]:
    starts = list(FIELD_RECORD.finditer(text))
    if include_bare_quantities:
        starts.extend(BARE_QUANTITY_RECORD.finditer(text))
        starts.sort(key=re.Match.start)
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        value = RECORD_END.split(text[match.end():end], maxsplit=1)[0].strip()
        if value:
            yield field_key(match["label"]), value, text[match.start():match.end() + len(value)]


def supports_characteristic(field: str, value: str, sources: Collection[str]) -> bool:
    """Контракт даёт ссылки на фрагменты, без цитат и координат ячеек."""
    key = field_key(field)
    value = field_key(value).removesuffix(".")
    matches = []
    free_text = []
    for source in sources:
        for line in source.splitlines():
            text = " ".join(line.split()).casefold().removesuffix(".")
            cells = table_cells(text)
            if any(label == key for _, label, _, _ in cells):
                result = check_cells(field, value, text, text)
                if result is not None:
                    matches.append(result)
                    continue
            records = list(field_records(line))
            if not cells and not records:
                free_text.append(line)
            for label, recorded, _ in records:
                if label == key:
                    matches.append(field_key(recorded) == value)
    if matches:
        return all(matches)
    # В свободном тексте число с единицей должно встретиться целиком в одном источнике.
    literal = re.compile(rf"(?<!\w){re.escape(value)}(?!\w)")
    return any(literal.search(field_key(source)) and not unconfirmed_numbers(value, source) for source in free_text)


def unknown_sources(provided: Iterable[str], included: Collection[str]) -> set[str]:
    return set(provided).difference(included)


def unconfirmed_numbers(value: str, evidence: str) -> bool:
    return bool(set(NUMBERS.findall(value)) - set(NUMBERS.findall(evidence)))


def critique_issues(raw: str) -> list[str]:
    report = CritiqueReport.model_validate(read_json_object(raw))
    if report.verdict == "approve" and not report.issues:
        return []
    return report.issues or ["Критик не подтвердил утверждения карточки"]
