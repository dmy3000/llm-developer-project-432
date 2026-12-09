"""Подтверждение фактов по тексту поставщика, сборка и проверка карточки."""
import re
import unicodedata
from dataclasses import dataclass
from itertools import pairwise

from app.schemas import CardDraft, CardSelection, SupplierFacts

MAX_TITLE_LENGTH = 60
DEFAULT_TITLE = "Карточка товара"
UNKNOWN_DESCRIPTION = "Характеристики уточняются."
CLAUSE_BOUNDARY = re.compile(r"\n+|(?<=[.!?;])\s+|(?<=;)(?=\S)")
DECLARATION = re.compile(r"([^=:—–,]+?)(?:\s*[:=—–]\s*|\s+-\s+)(.+)")
ADDITIONAL_FIELD = re.compile(r",\s*[^,=:—–]+?\s*[:=—–]\s*\S")
POWER_MODE = re.compile(
    r"(?:\s*,\s*|\s+)(?:только\s+)?(в обычном режиме|в турборежиме|в режиме турбо)$", re.IGNORECASE
)
PLAIN_DECLARATION = re.compile(
    r"(Мощность(?: в (?:обычном режиме|турборежиме|режиме турбо))?|Гарантия) (.+)", re.IGNORECASE
)
WARRANTY_SCOPE = re.compile(
    r"(?:это (?:действует|распространяется|относится) )?(только (?:на|для) .+)", re.IGNORECASE
)
WARRANTY_DURATION = re.compile(r"\d+(?:[.,]\d+)? (?:д(?:ень|ня|ней)|месяц(?:а|ев)?|год[а]?|лет)", re.IGNORECASE)
UNKNOWN_VALUE = re.compile(r"(?:не указан[аоы]?|неизвест(?:ен|на|но|ны)|уточняется|под вопросом)", re.IGNORECASE)
STRING_COUNT_LABEL = "Количество струн"
STRING_COUNT_KEY = "количество струн"
STRING_COUNT_VALUE = re.compile(r"(\d+)(?: (?:струна|струны|струн))?", re.IGNORECASE)
SHORT_FACTS = {
    STRING_COUNT_LABEL: re.compile(r"(\d+) (?:струна|струны|струн)", re.IGNORECASE),
    "Гриф": re.compile(r"(сквозной|вклеенный|болч[её]ный) гриф", re.IGNORECASE),
    "Звукосниматели": re.compile(
        r"звукосниматели (пассивные|активные)|(пассивные|активные) звукосниматели", re.IGNORECASE
    ),
}
BLENDER_NAME = re.compile(r"(?:погружной |стационарный )?блендер", re.IGNORECASE)
QUOTED_MODEL = re.compile(r'([^«»"]+) (?:«([\w .-]+)»|"([\w .-]+)")')
BASS_NAME = re.compile(r"(?:[\w-]+ )*бас(?:-гитара)?", re.IGNORECASE)
BASS_NOUNS = {"бас", "бас-гитара"}
BASS_MODIFIERS = {"активный", "активная", "пассивный", "пассивная", "мастеровой", "мастеровая"}
STRING_COUNT_WORDS = {
    "четырёхструнный": "4", "четырехструнный": "4",
    "пятиструнный": "5", "шестиструнный": "6",
    "четырёхструнная": "4", "четырехструнная": "4",
    "пятиструнная": "5", "шестиструнная": "6",
}
FIELD_NAMES = {
    STRING_COUNT_KEY: STRING_COUNT_LABEL,
    "число струн": STRING_COUNT_LABEL,
    "струн": STRING_COUNT_LABEL,
    "гриф": "Гриф",
    "тип грифа": "Гриф",
    "звукосниматели": "Звукосниматели",
    "тип звукоснимателей": "Звукосниматели",
    "активный предусилитель": "Активный предусилитель",
    "питание": "Питание",
    "гарантия": "Гарантия",
    "мощность": "Мощность",
    "модель": "Модель",
    "количество скоростей": "Количество скоростей",
    "материал ножки": "Материал ножки",
}
BASS_FIELDS = {STRING_COUNT_KEY, "гриф", "звукосниматели", "активный предусилитель", "питание"}


@dataclass(frozen=True)
class _SourceValue:
    value: str
    evidence: str
    scope: str = ""
    base: str = ""


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _field_key(label: str) -> str:
    return _normalize(label.replace("_", " ")).casefold()


def _field_name(label: str) -> str:
    return FIELD_NAMES.get(_field_key(label), _normalize(label))


def _statement(clause: str) -> str:
    return _normalize(clause.rstrip(".!?…;"))


def _split_mode(text: str) -> tuple[str, str, str]:
    match = POWER_MODE.search(text)
    if not match:
        return text, "", ""
    phrase = match[1]
    return text[:match.start()].rstrip(), "турбо" if "турбо" in phrase.casefold() else "обычный", phrase


def _short_fact(text: str) -> tuple[str, str] | None:
    for label, pattern in SHORT_FACTS.items():
        if match := pattern.fullmatch(text):
            return label, next(value for value in match.groups() if value is not None)
    return None


def _bass_list(clause: str) -> tuple[str, list[tuple[str, _SourceValue]]] | None:
    head, *items = re.split(r"\s*,\s*", clause)
    if "?" in clause or not items or not BASS_NAME.fullmatch(_normalize(head)):
        return None
    facts = []
    for fragment in items:
        statement = _statement(fragment)
        if fact := _short_fact(statement):
            label, value = fact
        elif (
            (match := DECLARATION.fullmatch(statement))
            and _field_name(match[1]) == STRING_COUNT_LABEL
        ):
            label, value = STRING_COUNT_LABEL, match[2].strip()
        else:
            return None
        facts.append((label, _SourceValue(value, fragment)))
    return _normalize(head), facts


def _source_values(clauses: list[str]) -> tuple[dict[str, list[_SourceValue]], dict[str, str], str]:
    stated: dict[str, list[_SourceValue]] = {}
    uncertain: dict[str, str] = {}
    bass_name = ""
    denied_string_counts = set()
    compound_scope = set()
    start = 0
    for index, clause in enumerate(clauses[:-1]):
        if clause.endswith(";"):
            continue
        if start < index and WARRANTY_SCOPE.fullmatch(_statement(clauses[index + 1])):
            compound_scope.update(range(start, index + 1))
        start = index + 1

    for index, clause in enumerate(clauses):
        statement = _statement(clause)
        following = clauses[index + 1] if index + 1 < len(clauses) else ""
        restriction = WARRANTY_SCOPE.fullmatch(_statement(following))
        listing = _bass_list(clause)
        heading, comma, _ = statement.partition(",")
        words = heading.casefold().split()
        counts = [STRING_COUNT_WORDS[word] for word in words if word in STRING_COUNT_WORDS]
        nouns = BASS_NOUNS.intersection(words)
        ambiguous_heading = False
        if counts and nouns:
            bass_name = bass_name or "Бас"
            if (
                len(counts) == 1 and len(nouns) == 1
                and set(words) <= BASS_NOUNS | BASS_MODIFIERS | STRING_COUNT_WORDS.keys()
                and "?" not in clause and not restriction and index not in compound_scope
                and (not comma or listing is not None)
            ):
                heading_evidence = clause.split(",", 1)[0].rstrip(".!…;").strip()
                stated.setdefault(STRING_COUNT_KEY, []).append(_SourceValue(counts[0], heading_evidence))
                bass_name = heading
            else:
                uncertain[STRING_COUNT_KEY] = STRING_COUNT_LABEL
                ambiguous_heading = True
                if "?" not in clause:
                    denied_string_counts.update(
                        STRING_COUNT_WORDS[word] for prev, word in pairwise(words)
                        if prev == "не" and word in STRING_COUNT_WORDS
                    )
        if listing:
            name, facts = listing
            bass_name = bass_name or name
            for label, fact in facts:
                key = _field_key(label)
                if restriction or index in compound_scope or (ambiguous_heading and key == STRING_COUNT_KEY):
                    uncertain[key] = label
                else:
                    stated.setdefault(key, []).append(fact)
            continue

        match = DECLARATION.fullmatch(statement) or PLAIN_DECLARATION.fullmatch(statement)
        pair = match.groups() if match else _short_fact(statement)
        if pair is None:
            continue
        label, value = pair
        value = value.strip()
        header, header_scope, mode_phrase = _split_mode(label)
        if _field_key(header) == "мощность":
            label = header
        key = _field_key(_field_name(label))
        if (
            "?" in clause or not value or UNKNOWN_VALUE.fullmatch(value)
            or ADDITIONAL_FIELD.search(value) or index in compound_scope
        ):
            uncertain[key] = _field_name(label)
            continue
        evidence = clause
        base = value
        scope = ""
        if restriction:
            if key != "гарантия" or "?" in following or not WARRANTY_DURATION.fullmatch(value):
                uncertain[key] = _field_name(label)
                continue
            value = f"{value}, {restriction[1]}"
            evidence = f"{clause} {following}"
        if key == "мощность":
            base, value_scope, _ = _split_mode(value)
            if header_scope and value_scope and header_scope != value_scope:
                uncertain[key] = "Мощность"
                continue
            scope = header_scope or value_scope
            if header_scope and not value_scope:
                value = f"{value} {mode_phrase}"
        stated.setdefault(key, []).append(_SourceValue(value, evidence, scope, base))
    if denied_string_counts and any(
        (count := STRING_COUNT_VALUE.fullmatch(fact.value)) and count[1] in denied_string_counts
        for fact in stated.get(STRING_COUNT_KEY, [])
    ):
        del stated[STRING_COUNT_KEY]
        uncertain[STRING_COUNT_KEY] = STRING_COUNT_LABEL
    return stated, uncertain, bass_name


def _confirmed_value(key: str, values: list[_SourceValue]) -> tuple[str, str] | None:
    by_scope: dict[str, _SourceValue] = {}
    for fact in values:
        if key == STRING_COUNT_KEY:
            count = STRING_COUNT_VALUE.fullmatch(fact.value)
            if count is None:
                return None
            fact = _SourceValue(count[1], fact.evidence)
        other = by_scope.get(fact.scope)
        if other is not None and _normalize(other.value) != _normalize(fact.value):
            return None
        by_scope.setdefault(fact.scope, fact)
    if not by_scope or ("" in by_scope and len(by_scope) > 1):
        return None
    return (
        "; ".join(fact.value for fact in by_scope.values()),
        "\n".join(fact.evidence for fact in by_scope.values()),
    )


def _literal_values(label: str, value: str, clauses: list[str]) -> list[_SourceValue]:
    if not label or not value:
        return []
    label_pattern = rf"(?i:{re.escape(label)})"
    prefix = re.compile(rf"{label_pattern} (.+)")
    reverse = re.compile(rf"{re.escape(value)} {label_pattern}")
    result = []
    for clause in clauses:
        if "?" in clause:
            continue
        statement = _statement(clause)
        if match := prefix.fullmatch(statement):
            result.append(_SourceValue(match[1], clause))
        elif reverse.fullmatch(statement):
            result.append(_SourceValue(value, clause))
    return result


def verify_source_facts(supplier_text: str, candidates: SupplierFacts) -> SupplierFacts:
    clauses = [part.strip() for part in CLAUSE_BOUNDARY.split(supplier_text) if part.strip()]
    stated, uncertain, bass_name = _source_values(clauses)
    proposed = {
        _field_key(_field_name(label)): (_field_name(label), _normalize(value))
        for label, value in candidates.characteristics.items()
    }
    labels = dict.fromkeys([*proposed, *(key for key in stated if key in FIELD_NAMES), *uncertain])
    characteristics = {}
    evidence = {}
    missing = list(candidates.missing_fields)
    for key in labels:
        label, candidate = proposed.get(key, (FIELD_NAMES.get(key, uncertain.get(key, key)), ""))
        values = stated.get(key)
        if values is None:
            values = _literal_values(label, candidate, clauses) if key not in uncertain else []
        confirmed = _confirmed_value(key, values)
        from_source = key in stated and (
            key in BASS_FIELDS
            or (key == "мощность" and any(fact.scope for fact in values))
            or (key == "гарантия" and any(fact.base and fact.base != fact.value for fact in values))
        )
        if confirmed and (
            not candidate or from_source or candidate == confirmed[0]
            or any(candidate in (fact.value, fact.base) for fact in values)
        ):
            characteristics[label], evidence[label] = confirmed
        else:
            missing.append(label)

    blender_name = next(
        (_statement(clause) for clause in clauses if "?" not in clause and BLENDER_NAME.fullmatch(_statement(clause))),
        "",
    )
    name = next(
        (_statement(clause) for clause in clauses
         if "?" not in clause and _statement(clause) == _normalize(candidates.product_name)),
        bass_name or blender_name or DEFAULT_TITLE,
    )
    verified_labels = {_field_key(label) for label in characteristics}
    if bass_name and STRING_COUNT_KEY in labels and STRING_COUNT_KEY not in verified_labels:
        name = "Бас"
    return SupplierFacts(
        product_name=name,
        characteristics=characteristics,
        evidence=evidence,
        missing_fields=[
            label for label in dict.fromkeys(missing)
            if _field_key(_field_name(label)) not in verified_labels
        ],
    )


def _title(facts: SupplierFacts) -> str:
    name = " ".join(facts.product_name.split())
    return name if 0 < len(name) <= MAX_TITLE_LENGTH else DEFAULT_TITLE


def fact_lines(facts: SupplierFacts) -> list[str]:
    return [f"{label}: {value}" for label, value in facts.characteristics.items()]


def _select(lines: list[str], fact_ids: list[int], limit: int) -> list[str]:
    selected = [lines[index - 1] for index in dict.fromkeys(fact_ids) if 1 <= index <= len(lines)]
    return (selected or lines)[:limit]


def render_card(facts: SupplierFacts, selection: CardSelection) -> CardDraft:
    lines = fact_lines(facts)
    description = _select(lines, selection.description_fact_ids, 4)
    return CardDraft(
        title=_title(facts),
        description="\n".join(description) or UNKNOWN_DESCRIPTION,
        characteristics=facts.characteristics,
        benefits=_select(lines, selection.benefit_fact_ids, 5),
    )


def _blender_title_parts(name: str) -> tuple[str, str] | None:
    if not (match := QUOTED_MODEL.fullmatch(name)):
        return None
    product = match[1].casefold()
    model = (match[2] or match[3]).strip()
    reversed_product = " ".join(reversed(product.split()))
    if model and (BLENDER_NAME.fullmatch(product) or BLENDER_NAME.fullmatch(reversed_product)):
        return product, model
    return None


def put_confirmed_model_first(facts: SupplierFacts, title: str) -> str:
    """Перенести модель из подтверждённого названия, сохранив суффикс целиком."""
    if len(title) > MAX_TITLE_LENGTH or title != title.strip():
        return title
    heading, separator, suffix = title.partition("; ")
    proposed = _blender_title_parts(_normalize(heading))
    confirmed = _blender_title_parts(_title(facts))
    if not proposed or not confirmed:
        return title
    kind, model = confirmed
    proposed_kind, proposed_model = proposed
    if proposed_model.casefold() != model.casefold() or proposed_kind not in (kind, " ".join(reversed(kind.split()))):
        return title
    return f"{model} — {proposed_kind}{separator}{suffix}"


def _is_supported_title(facts: SupplierFacts, title: str) -> bool:
    name = _title(facts)
    names = {name.casefold()}
    if parts := _blender_title_parts(name):
        product, model = parts
        model = model.casefold()
        reversed_product = " ".join(reversed(product.split()))
        names.add(model)
        for kind in (product, reversed_product):
            names.update(f"{model}{separator}{kind}" for separator in (" — ", " – ", " - ", ", ", " "))

    # Сравниваем характеристику целиком, включая единицу измерения и оговорки.
    normalized = _normalize(put_confirmed_model_first(facts, title))
    if normalized.casefold() in names:
        return True
    heading, separator, fact = normalized.partition("; ")
    if heading.casefold() not in names or not separator:
        return False
    label, colon, value = fact.partition(": ")
    return bool(colon) and any(
        _field_key(label) == _field_key(field) and value == _normalize(confirmed)
        for field, confirmed in facts.characteristics.items()
    )


def draft_issues(facts: SupplierFacts, draft: CardDraft, *, allow_fact_title: bool = False) -> list[str]:
    issues = []
    title_length = len(draft.title)
    if title_length > MAX_TITLE_LENGTH:
        issues.append(f"Длина заголовка — {title_length} символов, допустимо до {MAX_TITLE_LENGTH}.")
    elif draft.title != _title(facts) and not (
        allow_fact_title and draft.title == draft.title.strip() and _is_supported_title(facts, draft.title)
    ):
        issues.append("Заголовок расходится с названием, подтверждённым источником.")

    known_values: dict[str, set[str]] = {}
    for label, value in facts.characteristics.items():
        known_values.setdefault(_normalize(label).casefold(), set()).add(_normalize(value))
    for label, value in draft.characteristics.items():
        expected = known_values.get(_normalize(label).casefold(), set())
        if expected != {_normalize(value)}:
            issues.append(f"Источник не подтверждает характеристику «{label}: {value}».")

    allowed_lines = set(fact_lines(facts))
    if not allowed_lines:
        issues.append("В тексте поставщика нет подтверждённых характеристик для карточки.")
        return issues
    if not draft.description.strip():
        issues.append("Добавь подтверждённые характеристики в описание.")
    if not draft.benefits:
        issues.append("Выбери подтверждённые характеристики для списка преимуществ.")
    for line in draft.description.splitlines():
        if line not in allowed_lines:
            issues.append(f"Источник не подтверждает строку описания «{line}».")
    for benefit in draft.benefits:
        if benefit not in allowed_lines:
            issues.append(f"Источник не подтверждает преимущество «{benefit}».")
    return issues
