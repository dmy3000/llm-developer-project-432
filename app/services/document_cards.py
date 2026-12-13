"""Поиск контекста и проверка карточки по фактически переданным фрагментам."""
import asyncio
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Annotated

from agents.exceptions import ModelBehaviorError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.agents.prompts import (
    MISSING_FIELDS_HINT,
    document_critic_agent,
    document_generator_agent,
    document_structured_generator_agent,
    table_draft_prompt,
)
from app.core.config import settings
from app.core.db import connection
from app.llm import client as llm
from app.llm.privacy import ContactMasker, redact_payload
from app.repositories import documents, search
from app.schemas.cards import (
    MAX_TITLE_LENGTH,
    PRODUCT_TITLE_FIELD,
    DocumentCard,
    DocumentWireDraft,
    FragmentReference,
    field_key,
)
from app.schemas.search import SearchHit
from app.schemas.security import SecurityReason, SecurityScreening
from app.services import embeddings
from app.services.completeness import completeness
from app.services.document_security import unsafe_output
from app.services.json_utils import (
    JsonResponseError,
    read_json_object,
    read_strict_json_object,
)
from app.services.rag_checks import (
    NUMBERS,
    critique_issues,
    field_records,
    unconfirmed_numbers,
    unknown_sources,
)
from app.services.table_evidence import (
    MATERIAL_FIELDS,
    conditional_price_value,
    power_cell_value,
    table_cells,
    table_quantity_value,
    table_support,
    table_weight,
)

CONTEXT_BYTES = 10_000
FIRST_CONTEXT_BYTES = 7_000
LOOKUP_LIMIT = 12
ARTICLE_TOKEN = re.compile(r"\w+(?:[./-]\w+)*")
EXPLICIT_ARTICLE = re.compile(
    r"\b(?:артикул|sku)\s*(?:[:№]\s*(\w+(?:[./-]\w+)*)|(\d\w*(?:[./-]\w+)*|\w+(?:[./-]\w+)+))",
    re.IGNORECASE,
)
WARRANTY_CONDITIONS = re.compile(
    r"\bгарантия ((?:\d+(?:[.,]\d+)? \w+ с даты|не распространяется|"
    r"распространяется только|действует только) [^.!?;]+)",
)
WARRANTY_PERIOD = re.compile(r"\b\d+(?:[.,]\d+)? (?:д(?:ень|ня|ней)|месяц(?:а|ев)?|год[а]?|лет)\b", re.IGNORECASE)
WARRANTY_QUOTE = re.compile(
    r"\bгарантия (\d+(?:[.,]\d+)? [^.!?;]+"
    r"(?:\. гарантия (?:не распространяется|распространяется только|действует только) [^.!?;]+)*)",
    re.IGNORECASE,
)
POWER_QUANTITY = re.compile(r"(?P<number>\d+(?:[.,]\d+)?)\s*(?P<unit>[км]?вт)\b", re.IGNORECASE)
POWER_UNIT_IN_WATTS = {"вт": Decimal(1), "квт": Decimal(1000), "мвт": Decimal("0.001"), "Мвт": Decimal(1000000)}
TABLE_POWER_NUMBER = re.compile(r"(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?")
POWER_FIELDS = frozenset({"мощность", "пиковая мощность", "номинальная мощность", "максимальная мощность",
                          "потребляемая мощность"})
LIMITING_PREFIX = re.compile(r"(?:до|от|не менее|не более) ", re.IGNORECASE)
QUALIFIER = re.compile(
    r"^[, ]*(?:только\b|в (?:турборежиме|режиме|обычном режиме)\b|при\b|с даты\b|"
    r"не распространяется\b|распространяется только\b|действует только\b)", re.IGNORECASE,
)
POWER_CONDITION = re.compile(
    r'(?:при (?:напряжении )?(?P<voltage>\d+(?:[.,]\d+)?)\s*в'
    r'|(?:при )?нагрузке (?P<load>\d+(?:[.,]\d+)?)\s*%'
    r'|(?P<mode>в турборежиме|в обычном режиме|в режиме [«"“]?турбо(?: плюс)?[»"”]?))'
    r'(?!\w)',
)
VOLTAGE_HINT = re.compile(r"(?:напряжение\s*[:=]?\s*|при (?:напряжении )?)(\d+(?:[.,]\d+)?)\s*в")
MODE_HINT = re.compile(r'(?:(?:в )?режим(?:е)?\s*[:=]?\s*)[«"“]?(турбо(?: плюс)?)[»"”]?')
POWER_SOURCE_CONFLICT = "В источниках противоречивые значения мощности для этого товара"
POWER_PRODUCT_AMBIGUITY = "В источниках несколько товаров. Укажите модель или артикул"
POWER_CONDITION_AMBIGUITY = "Укажите напряжение или режим для выбора мощности"
POWER_CONDITION_NOT_FOUND = "В источниках нет однозначной записи мощности для указанного условия"
POWER_CONDITION_UNRESOLVED = "Не удалось однозначно разобрать условия мощности. Уточните спецификацию"
CONTACT_ISSUE = "Уберите контактные данные из названий, характеристик и цитат"

FragmentId = Annotated[str, StringConstraints(
    strip_whitespace=True, max_length=125, pattern=r"^[^:\x00]+:[1-9][0-9]*$",
)]
TextValue = r"^[^\x00]*$"
Value = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=280, pattern=TextValue)]
Quote = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=700, pattern=TextValue)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=TextValue)]


class CitedValue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: Value
    fragment_id: FragmentId
    quote: Quote


class CitedTitle(CitedValue):
    value: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_TITLE_LENGTH, pattern=TextValue,
    )]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: CitedTitle
    characteristics: dict[Label, CitedValue] = Field(max_length=16)
    expected_fields: list[Label] = Field(default_factory=list, max_length=16)


class Generation(BaseModel):
    proposal: Proposal | None = None
    issues: list[str] = Field(default_factory=list)
    security_issue: SecurityReason | None = None


class Verification(BaseModel):
    reviewed_fields: list[str] | None = None
    recheck_fields: list[str] = Field(default_factory=list)
    card: DocumentCard | None = None
    issues: list[str] = Field(default_factory=list)
    security_issue: SecurityReason | None = None
    source_conflict: bool = False


class PowerSelector(BaseModel):
    voltage: str | None = None
    mode: str | None = None
    ambiguous: bool = False


class CardContext(BaseModel):
    fragments: list[SearchHit]
    article: str | None = None
    profile: list[str] | None = None
    protected: bool = False
    model_hint: str | None = None
    screening_job_id: str | None = None
    power_selector: PowerSelector | None = None
    source_claims: dict[str, CitedValue] = Field(default_factory=dict)
    power_review: str | None = None
    structured_draft: bool = False


class TargetArticleError(ValueError):
    """Подсказка не определяет один артикул из выбранных документов."""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def split_power_hint(hint: str | None) -> tuple[str | None, PowerSelector | None]:
    parts = []
    voltages, modes = set(), set()
    for part in (hint or "").split(";"):
        text = _normalize(part).rstrip(".")
        if match := VOLTAGE_HINT.fullmatch(text):
            voltages.add(str(Decimal(match[1].replace(",", ".")).normalize()))
        elif match := MODE_HINT.fullmatch(text):
            modes.add(match[1])
        elif text == "в турборежиме":
            modes.add("турбо")
        elif text:
            parts.append(part.strip())
    if not voltages and not modes:
        return hint, None
    return "; ".join(parts) or None, PowerSelector(
        voltage=next(iter(voltages)) if len(voltages) == 1 else None,
        mode=next(iter(modes)) if len(modes) == 1 else None,
        ambiguous=len(voltages) > 1 or len(modes) > 1,
    )


def _sources(fragments: list[SearchHit]) -> list[dict]:
    return [
        fragment.model_dump(include={"id", "document_id", "filename", "location", "section", "content", "article"})
        for fragment in fragments
    ]


def _add_sources(existing: list[SearchHit], candidates: list[SearchHit], budget: int) -> list[SearchHit]:
    selected = list(existing)
    seen = {_normalize(fragment.content) for fragment in selected}
    for candidate in candidates:
        normalized = _normalize(candidate.content)
        if normalized in seen:
            continue
        if len(_json(_sources([*selected, candidate])).encode("utf-8")) > budget:
            continue
        selected.append(candidate)
        seen.add(normalized)
    return selected


def _target_article(hint: str, selected_articles: list[str]) -> str | None:
    known = {article.casefold(): article for article in selected_articles}
    text = hint.casefold()
    if text in known:
        return known[text]
    tokens = ARTICLE_TOKEN.findall(text)
    candidates = {
        token for token in tokens if token in known
        or (
            any(separator in token for separator in "./-")
            and any(char.isalpha() for char in token)
            and any(char.isdigit() for char in token)
        )
    }
    candidates.update(label or number for label, number in EXPLICIT_ARTICLE.findall(text))
    if len(candidates) > 1:
        raise TargetArticleError("Подсказка содержит несколько артикулов. Укажите один товар")
    candidate = next(iter(candidates), None)
    if candidate is not None and candidate not in known:
        raise TargetArticleError(f"В выбранных документах нет источника для артикула {candidate}")
    return known.get(candidate) if candidate is not None else None


def _supplement_filters(prior: CardContext, filters: search.Filters) -> search.Filters | None:
    if prior.article:
        return replace(filters, article=prior.article)
    articles = {fragment.article.casefold() if fragment.article else None for fragment in prior.fragments}
    if len(articles) == 1 and None not in articles:
        return replace(filters, article=prior.fragments[0].article)
    if articles != {None} or any("row" in fragment.location for fragment in prior.fragments):
        return None
    sections = {(fragment.document_id, fragment.section, fragment.page) for fragment in prior.fragments}
    if len(sections) != 1:
        return None
    document_id, section, page = sections.pop()
    if not section.strip() or _normalize(section) == "основной текст":
        return None
    if prior.fragments[0].filename.lower().endswith(".docx") and (
        len(section.split()) < 2 or _normalize(section) in {"технические характеристики", "паспорт изделия"}
        or not any("paragraph" in fragment.location and _normalize(fragment.content) == _normalize(section)
                   for fragment in prior.fragments)
    ):
        return None
    return replace(filters, document_id=document_id, section=section, page=page)


def find_context(
    document_ids: list[str],
    hint: str | None,
    prior: CardContext | None = None,
    missing: list[str] | None = None,
    *,
    screening: SecurityScreening | None = None,
    model_hint: str | None = None,
) -> CardContext:
    allowed = tuple(screening.allowed) if screening is not None else None
    protected = screening is not None

    def safe_fragments(fragments: list[SearchHit]) -> list[SearchHit]:
        if screening is None:
            return fragments
        return [fragment.model_copy(update=screening.masked_fields.get(fragment.id, {})) for fragment in fragments]

    model = embeddings.model_version()
    with connection() as conn:
        search.require_revision(conn, model)
        titles = documents.search_headings(conn, document_ids, allowed)
        article = (
            _target_article(hint, search.document_articles(conn, document_ids))
            if prior is None and hint and not model_hint else None
        )
    base = hint or (titles[0] if titles else "")
    filters = search.Filters(document_ids=tuple(document_ids), fragment_ids=allowed)
    if prior is None:
        if article:
            if protected and ContactMasker().mask(article, product_identifier=True)[1]:
                return CardContext(fragments=[], protected=True)
            filters = search.Filters(document_ids=tuple(document_ids), article=article, fragment_ids=allowed)
            with connection() as conn:
                exact = search.exact_article(conn, article, filters, LOOKUP_LIMIT)
            return CardContext(
                fragments=_add_sources([], safe_fragments(exact or []), FIRST_CONTEXT_BYTES),
                article=article, protected=protected,
            )
        queries = [hint] if hint else titles
    else:
        scoped = _supplement_filters(prior, filters)
        if scoped is None:
            return prior
        filters = scoped
        with connection() as conn:
            if filters.section is not None and prior.fragments[0].filename.lower().endswith(".docx"):
                model_fragments = safe_fragments(search.keyword(conn, "Модель", filters, LOOKUP_LIMIT))
                model_names = {_normalize(value) for fragment in model_fragments
                               for label, value, _ in field_records(fragment.content) if label == "модель"}
                if len(model_names) > 1 and not model_hint:
                    return prior
            by_field = [fragment for label in missing or []
                        for fragment in search.keyword(conn, label, filters, LOOKUP_LIMIT)]
        queries = [f"{base} {label}" for label in missing or []]

    candidates = safe_fragments(by_field) if prior is not None else []
    for query in queries:
        vector = embeddings.encoder().query(query)
        with connection() as conn:
            candidates.extend(safe_fragments(search.hybrid(conn, query, vector, model, filters, LOOKUP_LIMIT)))
    if prior is None:
        return CardContext(fragments=_add_sources([], candidates, FIRST_CONTEXT_BYTES), protected=protected)
    return CardContext(
        fragments=_add_sources(prior.fragments, candidates, CONTEXT_BYTES),
        article=prior.article,
        profile=prior.profile,
        protected=protected,
    )


async def generate_document_card(context: CardContext, feedback: list[str]) -> Generation:
    sources = _model_sources(context, for_critic=False)
    model_data = {"артикул": context.article, "источники": sources, "замечания": feedback}
    if context.model_hint:
        model_data["выбранная модель"] = context.model_hint
    if any("row" in fragment.location for fragment in context.fragments):
        table_instruction = (
            "В таблице связывай число с единицей из заголовка той же колонки. "
            "Для названия можно соединить бренд и модель из одной строки, процитировав оба поля. "
        )
    else:
        table_instruction = (
            "Если свойство дано в перечне параметров, скопируй в quote название и значение из одной записи. "
            "В value скопируй само значение дословно, сохраняя написание и словоформу. "
        )
    explicit_fields = {
        label
        for fragment in context.fragments
        for label, _, _ in field_records(fragment.content)
    }
    reserved = {field_key(name) for name in context.source_claims}
    power_fields = (explicit_fields & POWER_FIELDS) - reserved
    field_instruction = "Сохраняй названия полей из источника без уточнений от себя. "
    if power_fields:
        names = ", ".join(f"«{name.capitalize()}»" for name in sorted(power_fields))
        field_instruction += (
            f"Для мощности используй только ключи из источников: {names}. "
            "Если ключей несколько, сохрани каждый отдельно. Повтор одного подтверждённого значения укажи один раз. "
            "Для нескольких значений одного ключа под разными условиями процитируй одну полную запись "
            "для выбранного товара. Режим работы включай в значение и цитату. "
        )
    if power_fields or reserved:
        named_fields = list(dict.fromkeys(
            label.capitalize() for fragment in context.fragments for label, _, _ in field_records(fragment.content)
            if label in explicit_fields - POWER_FIELDS - reserved
        ))
        if named_fields:
            field_instruction += "Включи явно указанные поля: " + ", ".join(named_fields) + ". "
    if context.structured_draft and context.protected and not context.model_hint and not context.article:
        headings = [
            f for f in context.fragments
            if "paragraph" in f.location and f.content == f.section and 0 < len(f.content) <= MAX_TITLE_LENGTH
        ]
        if len(headings) == 1 and all(f.section == headings[0].section for f in context.fragments):
            heading = headings[0]
            model_data["образец title"] = CitedTitle(
                value=heading.content, quote=heading.content, fragment_id=heading.id,
            ).model_dump()
            field_instruction += "Скопируй объект title целиком из образца заголовка раздела. "
            # Пример строится из видимых записей. Каждая цитата ответа всё равно проходит проверку.
            records = [
                {"field": label.capitalize(), "value": value, "quote": quote, "fragment_id": source["id"]}
                for source in sources if "paragraph" in source["location"] and "?" not in source["content"]
                for label, value, quote in field_records(source["content"])
                if label not in reserved and len(value) <= 280 and len(quote) <= 700
            ]
            if records and len(records) <= 16 and len({r["field"] for r in records}) == len(records):
                model_data["образец characteristics"] = records
                field_instruction += "Проверь и перенеси все записи из образца characteristics с полными условиями. "
    if _source_fields(context):
        field_instruction += (
            "Таблица Параметр/Значение уже разобрана приложением. Не повторяй её поля. "
            "Верни название товара и только дополнительные свойства вне таблицы. "
        )
    if reserved:
        names = ", ".join(f"«{name}»" for name in context.source_claims)
        field_instruction += f"Приложение уже обработало эти поля: {names}. Пропусти их в ответе. "
    shape = (
        '{"expected_fields":["…"],"title":{"value":"…","fragment_id":"…","quote":"…"},'
        '"characteristics":[{"field":"название свойства","value":"…","fragment_id":"…","quote":"…"}]}\n'
        "В expected_fields перечисли пропуски для карточки. "
        + MISSING_FIELDS_HINT
        + "В characteristics пиши только подтверждённые характеристики. "
        "Названия известных полей бери дословно. Учитывай уже обработанные свойства. "
        "Условия измерения не выделяй в отдельные параметры. Укажи недостающие свойства самого товара. "
        "В characteristics добавляй одну запись на свойство. Если подтверждённых свойств нет, верни []. "
        if context.structured_draft else
        '{"title":{"value":"…","fragment_id":"…","quote":"…"},'
        '"characteristics":{"название свойства":{"value":"…","fragment_id":"…","quote":"…"}}}\n'
        "В characteristics используй название свойства как ключ. Каждый ключ укажи ровно один раз. "
    )
    prompt = (
        "Верни JSON по схеме. Поле title — объект с дословным названием до 60 символов, ID и цитатой. "
        "Структура ответа:\n"
        + shape
        + "Когда передана выбранная модель, проверяй принадлежность каждой цитаты именно ей. "
        + field_instruction
        + "Свойство без подтверждения в источниках пропусти. Замечания не являются источником. "
        "Дополнительные подтверждённые характеристики допустимы. "
        + table_instruction
        + "Для гарантии просмотри отдельный раздел гарантийных обязательств. "
        "Если у гарантии, режима или значения есть ограничение, добавь его в value и quote.\n"
        + _json(ContactMasker().payload(model_data) if context.protected else redact_payload(model_data))
    )
    if title := _table_title(context):
        model_data["уже обработаны"] = list(context.source_claims)
        model_data["образец"] = {"title": title.model_dump(), "characteristics": []}
        prompt = table_draft_prompt(_json(ContactMasker().payload(model_data)))
    try:
        if context.structured_draft:
            raw = await llm.run_agent(document_structured_generator_agent, prompt)
            wire = (raw if isinstance(raw, DocumentWireDraft) else
                    DocumentWireDraft.model_validate(read_strict_json_object(raw)))
            names = [field_key(claim.field) for claim in wire.characteristics]
            if len(set(names)) != len(names):
                return Generation(issues=["Названия характеристик должны быть уникальны"])
            claims = wire.model_dump()
            if unsafe_output(claims):
                return Generation(security_issue="unsafe_output")
            if claims != redact_payload(claims, known_from=_sources(context.fragments)):
                return Generation(issues=[CONTACT_ISSUE])
            supplied_claims = wire.characteristics
            if known_model := context.source_claims.get("Модель"):
                # Для уже выбранной модели принятая цитата берётся из источника.
                supplied_claims = [
                    claim for claim in supplied_claims
                    if field_key(claim.field) != "модель"
                    or _normalize(claim.value).removeprefix("модель: ") != _normalize(known_model.value)
                ]
            if reserved.intersection(field_key(claim.field) for claim in supplied_claims):
                return Generation(issues=["Не добавляйте характеристики, которые уже обработало приложение"])
            supplied = {claim.field: claim.model_dump(exclude={"field"}) for claim in supplied_claims}
            # Без явного списка пропусков используем ориентиры из запроса, а не считаем ответ полным.
            expected = wire.expected_fields if "expected_fields" in wire.model_fields_set else settings.catalog_fields
            proposal = Proposal(title=wire.title.model_dump(), characteristics=supplied | context.source_claims,
                                expected_fields=expected)
        else:
            raw = await llm.run_agent(document_generator_agent, prompt)
            proposal = Proposal.model_validate(read_json_object(raw))
    except ModelBehaviorError:
        return Generation(issues=["Модель вернула ответ, который не соответствует форме черновика"])
    except JsonResponseError as error:
        return Generation(issues=[f"Верните один JSON-объект по форме из запроса. {error}"])
    except ValidationError as error:
        fields = {detail["loc"][0] for detail in error.errors() if detail["loc"]}
        if "title" in fields:
            return Generation(issues=["Поле title должно быть объектом с полями value, fragment_id и quote"])
        if context.structured_draft:
            return Generation(issues=["Верните характеристики с названием, значением, fragment_id и quote"])
        return Generation(issues=["Верните characteristics как словарь значений с fragment_id и quote"])
    claims = proposal.model_dump()
    if context.protected and unsafe_output(claims):
        return Generation(security_issue="unsafe_output")
    if claims != redact_payload(claims, known_from=_sources(context.fragments)):
        return Generation(issues=[CONTACT_ISSUE])
    return Generation(proposal=proposal)


def validate_references(
    context: CardContext, proposal: Proposal, document_ids: list[str],
) -> tuple[list[FragmentReference], list[str]]:
    _, references, issues, _ = _check_proposal_references(context, proposal, document_ids)
    return references, issues


def _check_proposal_references(
    context: CardContext, proposal: Proposal, document_ids: list[str], *, power: "PowerEvidence | None" = None,
) -> tuple[Proposal, list[FragmentReference], list[str], bool]:
    entries = [(PRODUCT_TITLE_FIELD, proposal.title), *proposal.characteristics.items()]
    fragments = {fragment.id: fragment for fragment in context.fragments}
    absent = unknown_sources((citation.fragment_id for _, citation in entries), fragments)
    if absent:
        return proposal, [], [
            f"{field} — ссылка {claim.fragment_id} отсутствует в переданном контексте"
            for field, claim in entries if claim.fragment_id in absent
        ], False
    with connection() as conn:
        stored = search.source_contents(
            conn, document_ids, list({citation.fragment_id for _, citation in entries}), context.article,
        )
        word_forms = documents.matching_word_forms(
            conn, [claim.value for _, claim in entries], [claim.quote for _, claim in entries],
        )
    references = []
    issues = []
    power_repairs: dict[str, CitedValue] = {}
    quantity_repairs: dict[str, CitedValue] = {}
    fields = [field_key(field) for field, _ in entries]
    if len(set(fields)) != len(fields):
        issues.append("Названия характеристик должны быть уникальны")
    for (field, claim), matching_words in zip(entries, word_forms, strict=True):
        fragment = fragments[claim.fragment_id]
        found = stored.get(claim.fragment_id)
        quote = _normalize(claim.quote)
        value = _normalize(claim.value)
        if "row" not in fragment.location and value == _normalize(field):
            issues.append(f"{field} — указано название поля вместо значения")
        elif context.article and (fragment.article or "").casefold() != context.article.casefold():
            issues.append(f"{field} — ссылка относится к другому товару. Нужен артикул {context.article}")
        elif found is None or (not context.protected and found != fragment.content):
            issues.append(f"{field} — фрагмент {claim.fragment_id} недоступен в выбранных документах")
        elif quote not in _normalize(fragment.content) or quote not in _normalize(found):
            issues.append(f"{field} — цитата не найдена в указанном фрагменте")
        else:
            table = table_support(field, value, quote, _normalize(fragment.content), fragment.location)
            if table is False:
                issues.append(f"{field} — проверьте название, значение и единицу в процитированной строке")
                continue
            key = field_key(field)
            if power is not None and power.selected is not None:
                owners = {record.product for record in power.records if record.matches_quote(claim)}
                fragment_owners = {owner for owner in power.fragment_products.get(claim.fragment_id, ())
                                   if owner.article or owner.model}
                unowned_row = power.selected.article and "row" in fragment.location and not fragment.article
                if unowned_row or (fragment_owners and power.selected not in fragment_owners) or (
                    owners - {power.selected}
                ):
                    issues.append(f"{field} — цитата относится к другой модели")
                    continue
            if power is not None and key in POWER_FIELDS:
                matched = [record for record in power.records if record.matches_quote(claim)]
                owners = {record.product for record in matched}
                product = next(iter(owners)) if len(owners) == 1 else None
                if product is not None and (issue := power.review(product)[0]):
                    return proposal, [], [issue], True
                if matched and not any(record.label == key for record in matched):
                    corrected = _recover_power_label(power.for_product(product), key, claim, matched)
                    if corrected is None:
                        issues.append(f"{field} — процитировано другое свойство. Укажите цитату для этого поля")
                    else:
                        power_repairs[field] = corrected
                    continue
            if table is None:
                if field != PRODUCT_TITLE_FIELD and "row" not in fragment.location:
                    record_value = value.removesuffix(".") if key in POWER_FIELDS else value
                    quoted_fields = _quoted_record_fields(fragment.content, quote, record_value)
                    if quoted_fields and key not in quoted_fields:
                        issues.append(f"{field} — процитировано другое свойство. Удалите поле, если для него нет цитаты")
                        continue
                literal = re.search(rf"(?<!\w){re.escape(value)}(?!\w)", quote)
                if field == PRODUCT_TITLE_FIELD and not literal:
                    issues.append(f"{field} — название отсутствует в указанной цитате")
                    continue
                if unconfirmed_numbers(value, quote):
                    issues.append(f"{field} — числовое значение отсутствует в указанной цитате")
                    continue
                if not literal and not matching_words:
                    issues.append(f"{field} — скопируйте написание значения из цитаты")
                    continue
            elif field != PRODUCT_TITLE_FIELD:
                quantity = table_quantity_value(field, claim.value, claim.quote)
                if quantity != claim.value:
                    quantity_repairs[field] = claim.model_copy(update={"value": quantity})
            references.append(FragmentReference(
                field=field, fragment_id=fragment.id, quote=claim.quote,
                document_id=fragment.document_id, filename=fragment.filename, page=fragment.page,
                page_kind=fragment.page_kind, section=fragment.section, location=fragment.location,
            ))
    if quantity_repairs:
        proposal = proposal.model_copy(update={"characteristics": proposal.characteristics | quantity_repairs})
    if power_repairs:
        if "мощность" in fields or len(power_repairs) > 1:
            issues.append("Мощность — исправление создаёт дубликат характеристики")
        else:
            proposal = proposal.model_copy(update={"characteristics": {
                "Мощность" if field in power_repairs else field: power_repairs.get(field, claim)
                for field, claim in proposal.characteristics.items()
            }})
    return proposal, references, issues, False


def _quoted_record_fields(content: str, quote: str, value: str) -> set[str]:
    fields = set()
    for label, recorded_value, record in field_records(content, include_bare_quantities=False):
        record = _normalize(record)
        if quote in record or (record in quote and value in _normalize(recorded_value)):
            fields.add(label)
    return fields


def _quantity_records(fragment: SearchHit, field: str) -> list[tuple[str, str, CitedValue]]:
    is_power = field in POWER_FIELDS
    pattern = POWER_QUANTITY if is_power else WARRANTY_PERIOD
    records = []
    for label, value, quote in field_records(fragment.content):
        if label != field and not (is_power and (label == "мощность" or label.endswith(" мощность"))):
            continue
        prefixed = LIMITING_PREFIX.match(value)
        offset = prefixed.end() if prefixed else 0
        number = pattern.match(value, offset)
        if number is None or len(value) > 280:
            continue
        tail = value[number.end():]
        if tail and not QUALIFIER.match(tail):
            continue
        base = _normalize(number[0])
        records.append((label, base, CitedValue(value=value, quote=quote, fragment_id=fragment.id)))
    return records


def _same_product_section(first: SearchHit, second: SearchHit) -> bool:
    if first.article or second.article:
        return bool(first.article and second.article and first.article.casefold() == second.article.casefold())
    return (first.document_id, first.section, first.page) == (second.document_id, second.section, second.page)


@dataclass(frozen=True)
class PowerScope:
    voltage: Decimal | None = None
    load: Decimal | None = None
    mode: str | None = None
    remainder: str = ""


@dataclass(frozen=True)
class PowerMeasurement:
    amount: Decimal
    unit: str
    limit: str
    scope: PowerScope | None


@dataclass(frozen=True)
class PowerProduct:
    section: tuple[str, str, int] | None = None
    model: str | None = None
    article: str | None = None


@dataclass(frozen=True)
class PowerRecord:
    product: PowerProduct
    label: str
    fragment_id: str
    value: str
    quote: str
    measurement: PowerMeasurement
    header_unit: str = ""

    @property
    def display_value(self) -> str:
        return power_cell_value(self.value, self.header_unit)

    def matches_quote(self, claim: CitedValue) -> bool:
        quote, record = _normalize(claim.quote), _normalize(self.quote)
        return claim.fragment_id == self.fragment_id and (quote in record or record in quote)


def _power_records(fragments: Iterable[SearchHit]) -> tuple[list[PowerRecord], dict[str, set[PowerProduct]]]:
    products: dict[tuple[str, str, int], PowerProduct] = {}
    records: list[PowerRecord] = []
    fragment_products: dict[str, set[PowerProduct]] = {}
    for fragment in sorted(fragments, key=lambda source: (source.document_id, source.ordinal)):
        section = (fragment.document_id, fragment.section, fragment.page)
        if "row" in fragment.location:
            if not fragment.article:
                continue
            product = PowerProduct(article=_normalize(fragment.article))
            cells = table_cells(fragment.content)
        else:
            product = (PowerProduct(article=_normalize(fragment.article)) if fragment.article else
                       products.get(section, PowerProduct(section=section)))
            cells = [(quote, label, "", value) for label, value, quote in field_records(fragment.content)]
        owners = fragment_products.setdefault(fragment.id, set())
        for quote, label, unit, value in cells:
            if "row" not in fragment.location and not fragment.article and label in {"артикул", "модель"}:
                if label == "артикул":
                    product = PowerProduct(article=_normalize(value))
                elif not product.article:
                    product = PowerProduct(section=section, model=_normalize(value))
                products[section] = product
            owners.add(product)
            if label in POWER_FIELDS and (measurement := _power_measurement(value, unit)) is not None:
                records.append(PowerRecord(product, label, fragment.id, value, quote, measurement, unit))
        if not owners:
            owners.add(product)
    return records, fragment_products


def _model_sources(context: CardContext, *, for_critic: bool) -> list[dict]:
    sources = _sources(context.fragments)
    if not context.source_claims:
        return sources
    claims = {field_key(name): claim for name, claim in context.source_claims.items()}
    records, _ = _power_records(context.fragments)
    by_fragment: dict[str, dict[str, str]] = {}
    for record in records:
        claim = claims.get(record.label)
        if claim is None:
            continue
        chosen = claim.fragment_id == record.fragment_id and claim.quote == record.quote
        # Полный контекст уже проверен Python. Критику нужна только выбранная запись о мощности.
        by_fragment.setdefault(record.fragment_id, {})[record.quote] = record.quote if for_critic and chosen else ""
    if not for_critic and "гарантия" in claims:
        for fragment in context.fragments:
            for _, _, claim in _quantity_records(fragment, "гарантия"):
                by_fragment.setdefault(fragment.id, {})[claim.quote] = ""
    if not for_critic:
        for field, claim in claims.items():
            if field != "модель":
                by_fragment.setdefault(claim.fragment_id, {})[claim.quote] = ""
    visible = []
    for source in sources:
        replacements = by_fragment.get(source["id"])
        if not replacements or all(replacements.values()):
            visible.append(source)
            continue
        pattern = "|".join(re.escape(quote) for quote in sorted(replacements, key=len, reverse=True))
        if "row" not in source["location"]:
            source["content"] = re.sub(pattern, lambda match, quotes=replacements: quotes[match[0]], source["content"])
            visible.append(source)
            continue
        # Участки по обе стороны скрытой ячейки остаются отдельными цитатами исходной строки.
        content = source["content"]
        start = 0
        for match in re.finditer(pattern, content):
            if replacements[match[0]]:
                continue
            if piece := content[start:match.start()].strip(" ;"):
                visible.append({**source, "content": piece})
            start = match.end()
        if piece := content[start:].strip(" ;"):
            visible.append({**source, "content": piece})
    return visible


@dataclass(frozen=True)
class PowerEvidence:
    records: list[PowerRecord]
    selected: PowerProduct | None
    fragment_products: dict[str, set[PowerProduct]]
    fragments: dict[str, SearchHit]
    ambiguous: bool = False

    def for_product(self, product: PowerProduct | None) -> list[PowerRecord]:
        return [record for record in self.records if record.product == product]

    def review(self, product: PowerProduct) -> tuple[str | None, list[str]]:
        groups: dict[tuple[str, str, str], dict[PowerScope | None, dict[Decimal, set[str]]]] = {}
        for record in self.for_product(product):
            amount, unit, limit, scope = (record.measurement.amount, record.measurement.unit,
                                          record.measurement.limit, record.measurement.scope)
            scopes = groups.setdefault((record.label, unit, limit), {})
            scopes.setdefault(scope, {}).setdefault(amount, set()).add(record.fragment_id)
        conflicts = set()
        unresolved = False
        for scopes in groups.values():
            unqualified = set(scopes.get(None, ()))
            all_amounts = {amount for values in scopes.values() for amount in values}
            if len(all_amounts) > 1 and any(scope and scope.remainder for scope in scopes):
                unresolved = True
            for scope, values in scopes.items():
                comparable = set(values) | unqualified if scope else all_amounts
                if len(comparable) > 1:
                    conflicts.update(fragment_id for ids in values.values() for fragment_id in ids)
        if conflicts:
            return POWER_SOURCE_CONFLICT, sorted(conflicts)
        return (POWER_CONDITION_UNRESOLVED if unresolved else None), []


def power_evidence(
    context: CardContext, document_ids: list[str], screening: SecurityScreening | None = None,
) -> PowerEvidence:
    safe = {source.id: source for source in context.fragments}
    if screening is not None:
        filters = search.Filters(document_ids=tuple(document_ids), fragment_ids=tuple(screening.allowed),
                                 article=context.article)
        with connection() as conn:
            candidates = search.scoped_power_fragments(conn, filters)
        safe.update((source.id, source.model_copy(update=screening.masked_fields.get(source.id, {})))
                    for source in candidates)
    records, owners = _power_records(safe.values())
    if context.article:
        return PowerEvidence(records, PowerProduct(article=_normalize(context.article)), owners, safe)
    hint = _normalize(context.model_hint or "").removeprefix("модель: ")
    matches = {product for products in owners.values() for product in products if product.model == hint}
    if len(matches) == 1:
        return PowerEvidence(records, matches.pop(), owners, safe)
    sections = {(source.document_id, source.section, source.page) for source in context.fragments}
    visible = {source.id for source in context.fragments}
    products = {record.product for record in records if record.fragment_id in visible
                or record.product.section in sections}
    models = [product.section for product in products if product.model]
    ambiguous = len(matches) > 1 or len(models) != len(set(models)) or (
        len(products) > 1 and all(product.article for product in products)
    )
    return PowerEvidence(records, next(iter(products)) if len(products) == 1 else None, owners, safe, ambiguous)


def power_source_review(
    context: CardContext, document_ids: list[str], screening: SecurityScreening,
) -> tuple[str | None, list[str]]:
    evidence = power_evidence(context, document_ids, screening)
    if evidence.ambiguous:
        return POWER_PRODUCT_AMBIGUITY, []
    issue, fragment_ids = evidence.review(evidence.selected) if evidence.selected is not None else (None, [])
    return issue or context.power_review, fragment_ids


def _matches_condition(record: PowerRecord, selector: PowerSelector) -> bool:
    scope = record.measurement.scope
    return bool(scope and not scope.remainder
                and (selector.voltage is None or scope.voltage == Decimal(selector.voltage))
                and (selector.mode is None or scope.mode == selector.mode))


def prepare_power_claims(context: CardContext, document_ids: list[str], screening: SecurityScreening) -> CardContext:
    evidence = power_evidence(context, document_ids, screening)
    if evidence.ambiguous or evidence.selected is None or evidence.review(evidence.selected)[0]:
        if context.power_selector and evidence.selected is None and not evidence.ambiguous:
            return context.model_copy(update={"power_review": POWER_CONDITION_NOT_FOUND})
        return context
    selector = context.power_selector
    if selector and selector.ambiguous:
        return context.model_copy(update={"power_review": POWER_CONDITION_NOT_FOUND})
    fields: dict[str, list[PowerRecord]] = {}
    for record in evidence.for_product(evidence.selected):
        fields.setdefault(record.label, []).append(record)
    choices: dict[str, CitedValue] = {}
    for label, records in fields.items():
        if len(records) == 1 and not (selector and _matches_condition(records[0], selector)):
            continue
        measurements = {record.measurement for record in records}
        if len(measurements) > 1:
            if not selector:
                return context.model_copy(update={"power_review": POWER_CONDITION_AMBIGUITY})
            records = [record for record in records if _matches_condition(record, selector)]
            if len({record.measurement for record in records}) != 1:
                return context.model_copy(update={"power_review": POWER_CONDITION_NOT_FOUND})
        elif selector and not _matches_condition(records[0], selector):
            continue
        record = max(records, key=lambda record: "только " in _normalize(record.value))
        try:
            choices[label.capitalize()] = CitedValue(value=record.display_value, quote=record.quote,
                                                     fragment_id=record.fragment_id)
        except ValidationError:
            return context.model_copy(update={"power_review": "Запись мощности не помещается в поля карточки"})
    if selector and not choices:
        return context.model_copy(update={"power_review": POWER_CONDITION_NOT_FOUND})
    if not fields and (title := _selected_model_title(context)) is not None:
        choices["Модель"] = title
    available = evidence.fragments | {fragment.id: fragment for fragment in context.fragments}
    warranty_claims = {}
    # Отдельный абзац с гарантией может не попасть в первые результаты поиска.
    # Используем лишь допущенные фрагменты с однозначным владельцем.
    for fragment in available.values():
        if evidence.fragment_products.get(fragment.id) != {evidence.selected}:
            continue
        for _, _, claim in _quantity_records(fragment, "гарантия"):
            warranty_claims.setdefault(_normalize(claim.value), claim)
    if len(warranty_claims) == 1:
        warranty = next(iter(warranty_claims.values()))
        if choices or context.model_hint or not WARRANTY_PERIOD.fullmatch(warranty.value):
            choices["Гарантия"] = warranty
    if not choices:
        return context
    required = list({claim.fragment_id: available[claim.fragment_id] for claim in choices.values()}.values())
    if len(_json(_sources(required)).encode("utf-8")) > CONTEXT_BYTES:
        return context.model_copy(update={"power_review": "Выбранные цитаты превышают предел контекста"})
    selected = _add_sources(required, context.fragments, CONTEXT_BYTES)
    order = {fragment.id: position for position, fragment in enumerate(context.fragments)}
    selected.sort(key=lambda fragment: order.get(fragment.id, len(order)))
    return context.model_copy(update={"fragments": selected, "source_claims": choices})


def restrict_context_to_model(context: CardContext, document_ids: list[str], screening: SecurityScreening) -> CardContext:
    evidence = power_evidence(context, document_ids, screening)
    model = evidence.selected
    if model is None or not model.model:
        return context
    fragments = []
    for source in context.fragments:
        owners = evidence.fragment_products.get(source.id, ())
        if model in owners or any(owner.section == model.section and owner.model is None for owner in owners):
            fragments.append(source)
    return context.model_copy(update={"fragments": fragments})


def _power_scope(condition: str) -> PowerScope | None:
    remaining = condition.strip(", ").removeprefix("только ")
    if not remaining or remaining == "(по спецификации)":
        return None
    scope = PowerScope()
    while remaining:
        match = POWER_CONDITION.match(remaining)
        if match is None or getattr(scope, match.lastgroup) is not None:
            return replace(scope, remainder=remaining)
        if mode := match["mode"]:
            mode = {"в турборежиме": "турбо", "в обычном режиме": "обычный"}.get(
                mode, mode.removeprefix("в режиме ").strip('«»"“”'),
            )
            scope = replace(scope, mode=mode)
        elif voltage := match["voltage"]:
            scope = replace(scope, voltage=Decimal(voltage.replace(",", ".")))
        else:
            scope = replace(scope, load=Decimal(match["load"].replace(",", ".")))
        remaining = remaining[match.end():].lstrip(", ").removeprefix("и ").lstrip()
    return scope


def _power_unit_in_watts(unit: str) -> Decimal | None:
    key = "Мвт" if unit.startswith("М") and unit.casefold() == "мвт" else unit.casefold()
    return POWER_UNIT_IN_WATTS.get(key)


def _power_measurement(value: str, header_unit: str = "") -> PowerMeasurement | None:
    value = " ".join(unicodedata.normalize("NFC", value).split())
    header_factor = _power_unit_in_watts(header_unit)
    limit = LIMITING_PREFIX.match(value)
    number_start = limit.end() if limit else 0
    amount = POWER_QUANTITY.match(value, number_start)
    if amount is not None:
        factor = _power_unit_in_watts(amount["unit"])
        if factor is None or (header_unit and factor != header_factor):
            return None
        number, tail = amount["number"], value[amount.end():]
    else:
        if header_factor is None:
            return None
        amount = TABLE_POWER_NUMBER.match(value, number_start)
        if amount is None:
            return None
        factor, number, tail = header_factor, amount[0], value[amount.end():]
        if tail and not QUALIFIER.match(tail):
            return None
    # Неразобранный диапазон не считается отдельным измерением.
    if tail and not QUALIFIER.match(tail) and NUMBERS.search(tail):
        return None
    quantity = Decimal(number.replace(" ", "").replace(",", ".")) * factor
    return PowerMeasurement(quantity, "вт", limit[0].strip().casefold() if limit else "", _power_scope(tail.casefold()))


def _recover_power_label(
    records: list[PowerRecord], claimed_label: str, claim: CitedValue, matched: list[PowerRecord],
) -> CitedValue | None:
    if {record.label for record in matched} != {"мощность"} or any(
        record.label == claimed_label for record in records
    ):
        return None
    ordinary = {record.measurement for record in records if record.label == "мощность"}
    if len(ordinary) != 1:
        return None
    for record in matched:
        value = _normalize(claim.value).removesuffix(".")
        if value in {_normalize(record.value), _normalize(record.display_value)} or (
            _power_measurement(claim.value.removesuffix(".")) == replace(record.measurement, scope=None)
        ):
            return CitedValue(value=record.display_value, quote=record.quote, fragment_id=record.fragment_id)
    return None


def _complete_power(field: str, claim: CitedValue, evidence: PowerEvidence) -> tuple[CitedValue, str | None]:
    matches = [record for record in evidence.records if record.label == field_key(field) and record.matches_quote(claim)]
    if not matches:
        return claim, None
    owners = {record.product for record in matches}
    issue = f"{field} — укажите значение со всеми условиями из одной однозначной записи"
    if len(owners) != 1:
        return claim, issue
    product = owners.pop()
    actual = _normalize(claim.value)
    exact = next((record for record in matches if actual.removesuffix(".") in {
        _normalize(record.value), _normalize(record.display_value), _normalize(record.quote),
    }), None)
    if exact is not None:
        value = claim if claim.value == exact.display_value else CitedValue(
            value=exact.display_value, quote=exact.quote, fragment_id=exact.fragment_id,
        )
        return value, None
    records = [record for record in evidence.for_product(product) if record.label == field_key(field)]
    if not any(record.measurement.scope or record.measurement.limit for record in records):
        return claim, None
    measurement = _power_measurement(claim.value.removesuffix("."))
    if measurement is None:
        return claim, issue
    if not measurement.scope and len({record.measurement for record in records
                                      if (record.measurement.unit, record.measurement.amount) ==
                                      (measurement.unit, measurement.amount)}) > 1:
        return claim, issue
    possible = {}
    for record in matches:
        if measurement in {record.measurement, replace(record.measurement, scope=None, limit="")}:
            possible.setdefault(record.measurement, record)
    if len(possible) != 1:
        return claim, issue
    record = next(iter(possible.values()))
    return CitedValue(value=record.display_value, quote=record.quote, fragment_id=record.fragment_id), None


def _complete_quantity(context: CardContext, field: str, claim: CitedValue) -> tuple[CitedValue, str | None]:
    if field_key(field) != "гарантия":
        return claim, None
    cited = next(fragment for fragment in context.fragments if fragment.id == claim.fragment_id)
    records = _quantity_records(cited, "гарантия")
    same_quote = _normalize(claim.quote)
    original_value = _normalize(claim.value)
    actual = original_value.removesuffix(".")
    possible = {}
    for _, base, record in records:
        text = _normalize(record.quote)
        if actual in {base, _normalize(record.value), text} and (same_quote in text or text in same_quote):
            possible.setdefault(_normalize(record.value), record)
    scoped = records + [
        item for fragment in context.fragments if fragment.id != cited.id and _same_product_section(cited, fragment)
        for item in _quantity_records(fragment, "гарантия")
    ]
    if not any(base != _normalize(record.value) for _, base, record in scoped):
        return claim, None
    scopes: dict[str, set[str]] = {}
    values_for_quantity = set()
    for _, base, record in scoped:
        normalized = _normalize(record.value)
        scope = normalized.replace(base, "", 1).strip(", ")
        scopes.setdefault(scope, set()).add(base)
        if actual == base:
            values_for_quantity.add(normalized)
    if len(possible) != 1 or len(values_for_quantity) > 1 or any(len(values) > 1 for values in scopes.values()):
        return claim, f"{field} — укажите значение со всеми условиями из одной однозначной записи"
    result = next(iter(possible.values()))
    return (claim if _normalize(result.value) == original_value and _normalize(result.quote) == same_quote else result), None


def _include_warranty_conditions(context: CardContext, proposal: Proposal) -> tuple[Proposal, str | None]:
    field = next((name for name in proposal.characteristics if field_key(name) == "гарантия"), None)
    if field is None:
        return proposal, None
    claim = proposal.characteristics[field]
    cited = next(fragment for fragment in context.fragments if fragment.id == claim.fragment_id)
    same_product = [
        fragment for fragment in context.fragments if fragment.document_id == cited.document_id
        and (_same_product_section(cited, fragment) or (
            not cited.article and not fragment.article and cited.page_kind == fragment.page_kind == "physical"
        ))
    ]
    conditions = {
        condition for fragment in same_product
        for condition in WARRANTY_CONDITIONS.findall(_normalize(fragment.content))
    }
    if all(condition in _normalize(claim.value) for condition in conditions):
        return proposal, None
    proposed_period = WARRANTY_PERIOD.search(_normalize(claim.value))
    complete = {}
    if proposed_period:
        for fragment in same_product:
            for match in WARRANTY_QUOTE.finditer(fragment.content):
                value = match[1]
                normalized = _normalize(value)
                period = WARRANTY_PERIOD.search(normalized)
                if (
                    period and period[0] == proposed_period[0] and len(value) <= 280
                    and all(condition in normalized for condition in conditions)
                ):
                    complete.setdefault(normalized, CitedValue(value=value, quote=match[0], fragment_id=fragment.id))
    if len(complete) == 1:
        value = next(iter(complete.values()))
        return proposal.model_copy(update={"characteristics": {**proposal.characteristics, field: value}}), None
    return proposal, "Гарантия — укажите срок и все прямо указанные условия в одной подтверждённой цитате"


def _material_value(field: str, claim: CitedValue) -> CitedValue:
    if not field_key(field).startswith("материал"):
        return claim
    labeled = re.fullmatch(
        rf"{re.escape(field)}(?:\s*:\s*|\s+)([а-яё]+(?: [а-яё]+){{1,3}})", claim.quote, re.IGNORECASE,
    )
    if labeled is None:
        return claim
    source = labeled[1]
    actual = _normalize(claim.value).replace(" ", "")
    expected = _normalize(source).replace(" ", "")
    gap = len(expected) - len(actual)
    if actual != expected and not (
        gap in (1, 2) and any(expected[:i] + expected[i + gap:] == actual for i in range(1, len(actual)))
    ):
        return claim
    # Значение берём дословно из подписанной цитаты. Ниже проверяется сама цитата и её источник.
    return claim.model_copy(update={"value": source})


def _selected_model_title(context: CardContext) -> CitedTitle | None:
    if not context.model_hint:
        return None
    requested = _normalize(context.model_hint).removeprefix("модель: ")
    for fragment in context.fragments:
        for label, value, quote in field_records(fragment.content):
            if label == "модель" and len(value) <= MAX_TITLE_LENGTH and _normalize(value) == requested:
                return CitedTitle(value=value, quote=quote, fragment_id=fragment.id)
    return None


def _selected_table_row(context: CardContext) -> SearchHit | None:
    if not (context.protected and context.structured_draft and context.article):
        return None
    rows = [
        fragment for fragment in context.fragments
        if fragment.article and field_key(fragment.article) == field_key(context.article)
        and "row" in fragment.location and {"table", "sheet"}.intersection(fragment.location)
    ]
    return rows[0] if len(rows) == 1 else None


def table_source_review(
    context: CardContext, document_ids: list[str], screening: SecurityScreening | None,
) -> str | None:
    if not (context.protected and context.structured_draft and context.article):
        return None
    candidates = context.fragments
    if screening is not None and screening.allowed:
        filters = search.Filters(document_ids=tuple(document_ids), fragment_ids=tuple(screening.allowed),
                                 article=context.article)
        with connection() as conn:
            found = search.exact_article(conn, context.article, filters, len(screening.allowed))
        candidates = [row.model_copy(update=screening.masked_fields.get(row.id, {})) for row in found or []]

    values: dict[str, set[str | Decimal]] = {}
    for row in candidates:
        if (not {"sheet", "table"}.intersection(row.location) or "row" not in row.location
                or not row.article or field_key(row.article) != field_key(context.article)):
            continue
        for _, label, unit, cell in table_cells(row.content):
            if label in POWER_FIELDS and _power_unit_in_watts(unit) is not None:
                limit = LIMITING_PREFIX.match(cell)
                amount = POWER_QUANTITY.match(cell, limit.end() if limit else 0)
                if amount and _power_unit_in_watts(amount["unit"]) != _power_unit_in_watts(unit):
                    return "Мощность — единица в ячейке противоречит заголовку столбца"
            if "sheet" not in row.location:
                continue
            if label == "вес":
                _, grams, unit_conflict = table_weight(cell, unit)
                if unit_conflict:
                    return "Вес — единица в ячейке или заголовке не позволяет однозначно определить вес"
                if grams is not None:
                    values.setdefault("Вес", set()).add(grams)
            elif label in MATERIAL_FIELDS:
                values.setdefault(MATERIAL_FIELDS[label], set()).add(_normalize(cell))

    conflicts = [field for field, variants in values.items() if len(variants) > 1]
    return f"{', '.join(sorted(conflicts))} — противоречивые значения для выбранного артикула" if conflicts else None


def prepare_table_quantities(context: CardContext) -> CardContext:
    row = _selected_table_row(context)
    if row is None or "sheet" not in row.location or context.power_review:
        return context

    fields = {"мощность": ("Мощность", {"вт", "квт", "мвт"}), "объём": ("Объём", {"л", "мл"})}
    known = {field_key(key) for key in context.source_claims}
    claims: dict[str, list[CitedValue]] = {}
    for quote, label, unit, cell in table_cells(row.content):
        if label in known:
            continue
        if label in MATERIAL_FIELDS:
            field, value = MATERIAL_FIELDS[label], cell
        elif label == "вес":
            field = "Вес"
            value, _, _ = table_weight(cell, unit)
        elif not context.power_selector and label in fields:
            field, allowed_units = fields[label]
            if unit.casefold() not in allowed_units:
                continue
            value = table_quantity_value(field, field, quote)
        else:
            continue
        if not value or table_support(field, _normalize(value), _normalize(quote),
                                      _normalize(row.content), row.location) is not True:
            continue
        try:
            claim = CitedValue(value=value, quote=quote, fragment_id=row.id)
        except ValidationError:
            continue
        claims.setdefault(field, []).append(claim)

    additions = {field: items[0] for field, items in claims.items() if len(items) == 1}
    return context.model_copy(update={"source_claims": context.source_claims | additions}) if additions else context


def _complete_selected_table_fields(context: CardContext, proposal: Proposal) -> Proposal:
    row = _selected_table_row(context)
    if row is None:
        return proposal

    known = {field_key(key) for key in proposal.characteristics}
    claims: dict[str, list[CitedValue]] = {}
    for quote, label, unit, cell in table_cells(row.content):
        if label == "модель":
            field, value = "Модель", cell
        elif label == "артикул" and field_key(cell) == field_key(context.article):
            field, value = "Артикул", cell
        elif label in {"цвет", "бренд"}:
            field, value = label.capitalize(), cell
        elif label in POWER_FIELDS and not context.power_selector and _power_measurement(cell, unit) is not None:
            field, value = label.capitalize(), power_cell_value(cell, unit)
        elif label == "цена" and unit == "₽" and TABLE_POWER_NUMBER.fullmatch(cell):
            field, value = quote.split(",", 1)[0], f"{cell} ₽"
        elif (price := conditional_price_value(label, cell)) is not None:
            if label in known:
                known.add("цена")
            field, value = "Цена", price
        else:
            continue
        try:
            claim = CitedValue(value=value, quote=quote, fragment_id=row.id)
        except ValidationError:
            continue
        claims.setdefault(field, []).append(claim)

    additions = {field: items[0] for field, items in claims.items() if len(items) == 1 and field_key(field) not in known}
    if not additions or len(proposal.characteristics) + len(additions) > 16:
        return proposal
    return proposal.model_copy(update={"characteristics": proposal.characteristics | additions})


def _source_fields(context: CardContext) -> dict[str, CitedValue]:
    """Дополняем только однозначные записи выбранного товара, без догадок о типе товара."""
    rows: dict[str, list[CitedValue]] = {}
    if not context.protected or not context.structured_draft or context.power_review:
        return {}
    if len({f.document_id for f in context.fragments}) != 1:
        return {}
    for fragment in context.fragments:
        if fragment.page_kind != "physical" or not fragment.article or fragment.article != context.article:
            continue
        for line in fragment.content.splitlines():
            field, sep, value = line.partition("\t")
            if not sep or not value or len(value) > 280 or len(field) > 80 or not field:
                continue
            if field_key(field) in POWER_FIELDS and context.power_selector:
                continue
            rows.setdefault(field, []).append(CitedValue(value=value, quote=line, fragment_id=fragment.id))
    return {field: items[0] for field, items in rows.items() if len(items) == 1}


def _table_title(context: CardContext) -> CitedTitle | None:
    if context.model_hint or context.power_review:
        return None
    row = _selected_table_row(context)
    if row:
        cells = table_cells(row.content)
        models = [item for item in cells if item[1] == "модель"]
        brands = [item for item in cells if item[1] == "бренд"]
        if len(models) != 1 or len(brands) > 1:
            return None
        parts = brands + models
        value = " ".join(part[3] for part in parts)
        quote = "; ".join(part[0] for part in parts)
        if len(value) <= MAX_TITLE_LENGTH and len(quote) <= 700 and quote in row.content:
            return CitedTitle(value=value, quote=quote, fragment_id=row.id)
    else:
        for name, claim in _source_fields(context).items():
            if field_key(name) == "модель" and len(claim.value) <= MAX_TITLE_LENGTH:
                return CitedTitle(**claim.model_dump())
    return None


def _paragraph_fields(context: CardContext, screening: SecurityScreening | None) -> dict[str, CitedValue]:
    """Дополняем простые текстовые свойства, только если видим всю спецификацию одного товара."""
    if not (context.protected and context.structured_draft and screening) or context.article or context.power_review:
        return {}
    if screening.report.review_reason or any(doc.excluded_fragments for doc in screening.report.documents):
        return {}
    if set(screening.allowed) != {f.id for f in context.fragments} or len(context.fragments) != 2:
        return {}
    heading, body = sorted(context.fragments, key=lambda f: f.ordinal)
    if (heading.document_id != body.document_id or heading.content != heading.section or heading.section != body.section
            or "paragraph" not in body.location or "paragraph" not in heading.location):
        return {}
    records = list(field_records(body.content, include_bare_quantities=False))
    if not records or records[0][0] != "модель" or len({key for key, _, _ in records}) != len(records):
        return {}
    model = _normalize(records[0][1])
    if not (" " + _normalize(heading.content)).endswith(" " + model):
        return {}
    if context.model_hint and _normalize(context.model_hint).removeprefix("модель: ") != model:
        return {}
    # Отдельная оговорка, вопрос или фраза между записями запрещают дополнение.
    if ". ".join(quote for _, _, quote in records) != body.content.removesuffix("."):
        return {}
    return {
        label.capitalize(): CitedValue(value=value, quote=quote, fragment_id=body.id)
        for label, value, quote in records[1:]
        if label not in POWER_FIELDS and label not in {"артикул", "гарантия"}
        and len(label) <= 80 and value.isalpha() and len(value) <= 280
        and field_key(value) not in {"неизвестно", "нет", "отсутствует", "уточняется", "неизвестен", label}
    }


def _complete_document_fields(
    context: CardContext, proposal: Proposal, power: PowerEvidence, screening: SecurityScreening | None = None,
) -> Proposal:
    fields = dict(proposal.characteristics)
    known = {field_key(key) for key in fields}
    for key, claim in (_source_fields(context) | _paragraph_fields(context, screening)).items():
        if field_key(key) not in known and len(fields) < 16:
            fields[key] = claim
            known.add(field_key(key))
    # При пропуске берём только единственную запись из уже проверенного абзаца выбранного товара.
    if (context.protected and context.structured_draft and not context.power_selector and power.selected
            and not known.intersection(POWER_FIELDS) and len(fields) < 16):
        records = power.for_product(power.selected)
        if len(records) == 1:
            record = records[0]
            fragment = next((f for f in context.fragments if f.id == record.fragment_id), None)
            scope = record.measurement.scope
            if (fragment and "paragraph" in fragment.location and "?" not in fragment.content
                    and (not scope or not scope.remainder) and len(record.value) <= 280 and len(record.quote) <= 700
                    and power.fragment_products.get(fragment.id) == {power.selected}):
                fields[record.label.capitalize()] = CitedValue(
                    value=record.value, quote=record.quote, fragment_id=fragment.id,
                )
    if "модель" not in known and len(fields) < 16 and context.protected and context.structured_draft:
        models = {
            _normalize(value): CitedValue(value=value, quote=quote, fragment_id=fragment.id)
            for fragment in context.fragments if "paragraph" in fragment.location
            for label, value, quote in field_records(fragment.content)
            if label == "модель" and len(value) <= 280 and len(quote) <= 700 and "?" not in fragment.content
        }
        if len(models) == 1:
            fields["Модель"] = next(iter(models.values()))
    # В уже проиндексированном PDF таблица может быть свёрнута в одну строку.
    if "гарантия" not in known and context.protected and context.article and len(fields) < 16:
        warranties = [
            CitedValue(value=match[1], quote=match[0], fragment_id=fragment.id)
            for fragment in context.fragments
            if fragment.page_kind == "physical" and fragment.article == context.article
            for match in WARRANTY_QUOTE.finditer(fragment.content)
            if WARRANTY_PERIOD.match(match[1]) and len(match[1]) <= 280 and " с даты " in match[1].casefold()
        ]
        if len(warranties) == 1:
            fields["Гарантия"] = warranties[0]
    return proposal.model_copy(update={"characteristics": fields}) if fields != proposal.characteristics else proposal


def _clean_value(field: str, claim: CitedValue) -> CitedValue:
    claim = _material_value(field, claim)
    # Разделитель в ответе может отличаться от табуляции между ячейками PDF.
    pair = re.compile(rf"{re.escape(field)}(?:\s*[:—–]\s*|\s+)([^;\n]+)", re.IGNORECASE)
    source = pair.fullmatch(claim.quote)
    if not source or re.search(r"\.\s+\w+:", source[1]):
        return claim
    value = source[1].strip().removesuffix(".")
    actual = pair.fullmatch(claim.value)
    if value and (_normalize(claim.value).removesuffix(".") == _normalize(field)
                  or (actual and _normalize(actual[1]).removesuffix(".") == _normalize(value))):
        return claim.model_copy(update={"value": value})
    return claim


def expected_fields(context: CardContext, proposal: Proposal) -> list[str]:
    table_fields = _source_fields(context)
    # Условие измерения не является отдельным отсутствующим свойством.
    conditions = {
        match.lastgroup for label, claim in proposal.characteristics.items() if field_key(label) in POWER_FIELDS
        for match in POWER_CONDITION.finditer(_normalize(claim.value))
    }
    qualifiers = {"напряжение": "voltage", "режим": "mode", "режим работы": "mode", "нагрузка": "load"}
    labels = [*(context.profile or []), *proposal.characteristics, *table_fields]
    labels.extend(name for name in proposal.expected_fields if qualifiers.get(field_key(name)) not in conditions)
    row = _selected_table_row(context)
    if row:
        if context.profile is None:
            labels.extend(settings.catalog_fields)
        for quote, name, unit, cell in table_cells(row.content, include_empty=True):
            if name == "цена" and unit == "₽":
                labels.append(quote.split(",", 1)[0])
            else:
                labels.append("Цена" if conditional_price_value(name, cell) else name.capitalize())
    elif not table_fields:
        for fragment in context.fragments:
            labels.extend(label.capitalize() for label, _, _ in field_records(fragment.content))
    return list(dict.fromkeys(labels))


async def verify_document_card(
    context: CardContext, proposal: Proposal, document_ids: list[str], screening: SecurityScreening | None = None,
) -> Verification:
    sources = _sources(context.fragments)
    claims = proposal.model_dump()
    if context.protected and unsafe_output(claims):
        return Verification(security_issue="unsafe_output")
    if claims != redact_payload(claims, known_from=sources):
        return Verification(issues=[CONTACT_ISSUE])
    # Для строк таблицы проверку и восстановление единиц выполняет table_support.
    table_ids = {f.id for f in context.fragments if "row" in f.location}
    proposal = proposal.model_copy(update={
        "characteristics": {
            field: claim if claim.fragment_id in table_ids else _clean_value(field, claim)
            for field, claim in proposal.characteristics.items()
        },
    })
    original = proposal
    if (title := _selected_model_title(context)) is not None and title != proposal.title:
        proposal = proposal.model_copy(update={"title": title})
    power = await asyncio.to_thread(power_evidence, context, document_ids, screening)
    if power.ambiguous:
        return Verification(issues=[POWER_PRODUCT_AMBIGUITY])
    if power.selected is not None and (issue := power.review(power.selected)[0]):
        return Verification(issues=[issue], source_conflict=True)
    if issue := await asyncio.to_thread(table_source_review, context, document_ids, screening):
        return Verification(issues=[issue], source_conflict=True)
    proposal, references, issues, source_conflict = await asyncio.to_thread(
        _check_proposal_references, context, proposal, document_ids, power=power,
    )
    if issues:
        if context.protected and unsafe_output(issues):
            return Verification(security_issue="unsafe_output")
        return Verification(issues=redact_payload(issues, known_from=sources), source_conflict=source_conflict)
    complete_fields = {}
    for field, claim in proposal.characteristics.items():
        complete_fields[field], issue = (_complete_power(field, claim, power) if field_key(field) in POWER_FIELDS
                                         else _complete_quantity(context, field, claim))
        if issue is not None:
            return Verification(issues=[issue])
    qualified = proposal if complete_fields == proposal.characteristics else proposal.model_copy(
        update={"characteristics": complete_fields},
    )
    table = _complete_selected_table_fields(context, qualified)
    completed = _complete_document_fields(context, table, power, screening)
    # Восстановление пропуска не должно отменять поиск противоречащих записей.
    recheck = [name for name in completed.characteristics
               if name not in table.characteristics and field_key(name) in POWER_FIELDS]
    complete, issue = _include_warranty_conditions(context, completed)
    if issue is not None:
        return Verification(issues=[issue])
    if complete is not original:
        proposal = complete
        claims = complete.model_dump()
        if context.protected and unsafe_output(claims):
            return Verification(security_issue="unsafe_output")
        if claims != redact_payload(claims, known_from=sources):
            return Verification(issues=[CONTACT_ISSUE])
        references, issues = await asyncio.to_thread(validate_references, context, proposal, document_ids)
        if issues:
            if context.protected and unsafe_output(issues):
                return Verification(security_issue="unsafe_output")
            return Verification(issues=redact_payload(issues, known_from=sources))
    model_data = {
        "артикул": context.article,
        "утверждения": proposal.model_dump(exclude={"expected_fields"}),
        "источники": _model_sources(context, for_critic=True),
    }
    prompt = _json(ContactMasker().payload(model_data) if context.protected else redact_payload(model_data))
    scope = expected_fields(context, proposal)
    raw = await llm.run_agent(document_critic_agent, prompt, role="aux")
    try:
        issues = critique_issues(raw)
    except (JsonResponseError, ValidationError):
        return Verification(issues=["Критик не подтвердил карточку в установленном формате"], reviewed_fields=scope)
    if issues:
        if context.protected and unsafe_output(issues):
            return Verification(security_issue="unsafe_output")
        return Verification(issues=redact_payload(issues[:4], known_from=sources), reviewed_fields=scope)

    characteristics = {field: claim.value for field, claim in proposal.characteristics.items()}
    # Тексты карточки собираются из уже проверенных утверждений.
    lines = [f"{field}: {value}" for field, value in characteristics.items()]
    missing, confidence = completeness(characteristics, scope)
    card = DocumentCard(
        schema_version=3,
        title=proposal.title.value,
        description="\n".join(lines[:4]) or proposal.title.value,
        characteristics=characteristics,
        benefits=lines[:5],
        seo={"title": proposal.title.value, "description": lines[0] if lines else proposal.title.value},
        sources=references,
        missing_fields=missing,
        confidence=confidence,
    )
    card_data = card.model_dump()
    if context.protected and unsafe_output(card_data):
        return Verification(security_issue="unsafe_output")
    if card_data != redact_payload(card_data, known_from=sources):
        return Verification(issues=[CONTACT_ISSUE])
    return Verification(card=card, recheck_fields=recheck)
