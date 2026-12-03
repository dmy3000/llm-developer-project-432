"""Поиск контекста и проверка карточки по фактически переданным фрагментам."""
import asyncio
import json
import re
import unicodedata
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.agents.prompts import document_critic_agent, document_generator_agent
from app.core.db import connection
from app.llm import client as llm
from app.llm.privacy import ContactMasker, redact_payload
from app.repositories import documents, search
from app.schemas.cards import (
    MAX_TITLE_LENGTH,
    PRODUCT_TITLE_FIELD,
    CritiqueReport,
    DocumentCard,
    FragmentReference,
    field_key,
)
from app.schemas.search import SearchHit
from app.schemas.security import SecurityReason, SecurityScreening
from app.services import embeddings
from app.services.document_security import unsafe_output
from app.services.json_utils import JsonResponseError, read_json_object
from app.services.structured import BLENDER_FIELDS, GENERAL_FIELDS, product_profile
from app.services.table_evidence import table_support

CONTEXT_BYTES = 10_000
FIRST_CONTEXT_BYTES = 7_000
LOOKUP_LIMIT = 12
ARTICLE_TOKEN = re.compile(r"\w+(?:[./-]\w+)*")
EXPLICIT_ARTICLE = re.compile(
    r"\b(?:артикул|sku)\s*(?:[:№]\s*(\w+(?:[./-]\w+)*)|(\d\w*(?:[./-]\w+)*|\w+(?:[./-]\w+)+))",
    re.IGNORECASE,
)
NUMBERS = re.compile(r"[+\-−]?\d+(?:[.,]\d+)*")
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


class Generation(BaseModel):
    proposal: Proposal | None = None
    issues: list[str] = Field(default_factory=list)
    security_issue: SecurityReason | None = None


class Verification(BaseModel):
    card: DocumentCard | None = None
    issues: list[str] = Field(default_factory=list)
    security_issue: SecurityReason | None = None


class CardContext(BaseModel):
    fragments: list[SearchHit]
    article: str | None = None
    profile: list[str] | None = None
    protected: bool = False


class TargetArticleError(ValueError):
    """Подсказка не определяет один артикул из выбранных документов."""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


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


def find_context(
    document_ids: list[str],
    hint: str | None,
    prior: CardContext | None = None,
    missing: list[str] | None = None,
    *,
    screening: SecurityScreening | None = None,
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
            if prior is None and hint else None
        )
    base = hint or (titles[0] if titles else "")
    filters = search.Filters(document_ids=tuple(document_ids), fragment_ids=allowed)
    if prior is None:
        profiles = {
            product_profile(re.sub(r"\bблендер(?:ы|ов)\b", "блендер", title.casefold()))
            for title in titles
        }
        profiles.discard(GENERAL_FIELDS)
        profile = list(profiles.pop()) if len(profiles) == 1 else None
        if article:
            if protected and ContactMasker().mask(article, product_identifier=True)[1]:
                return CardContext(fragments=[], profile=profile, protected=True)
            filters = search.Filters(document_ids=tuple(document_ids), article=article, fragment_ids=allowed)
            with connection() as conn:
                exact = search.exact_article(conn, article, filters, LOOKUP_LIMIT)
            return CardContext(
                fragments=_add_sources([], safe_fragments(exact or []), FIRST_CONTEXT_BYTES),
                article=article, profile=profile, protected=protected,
            )
        queries = [hint] if hint else titles
    else:
        if prior.article:
            filters = search.Filters(document_ids=tuple(document_ids), article=prior.article, fragment_ids=allowed)
        queries = [f"{base} {label}" for label in missing or []]

    candidates = []
    for query in queries:
        vector = embeddings.encoder().query(query)
        with connection() as conn:
            candidates.extend(safe_fragments(search.hybrid(conn, query, vector, model, filters, LOOKUP_LIMIT)))
    if prior is None:
        return CardContext(fragments=_add_sources([], candidates, FIRST_CONTEXT_BYTES), profile=profile, protected=protected)
    return CardContext(
        fragments=_add_sources(prior.fragments, candidates, CONTEXT_BYTES),
        article=prior.article,
        profile=prior.profile,
        protected=protected,
    )


async def generate_document_card(context: CardContext, feedback: list[str]) -> Generation:
    sources = _sources(context.fragments)
    model_data = {"артикул": context.article, "источники": sources, "замечания": feedback}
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
    field_instruction = (
        "Для блендера используй названия Модель, Мощность, Количество скоростей, Материал ножки, Гарантия, "
        "если они подтверждены. "
        if context.profile == list(BLENDER_FIELDS) else
        "Для свойств сохраняй названия полей из источника без уточнений от себя. "
    )
    prompt = (
        "Верни JSON с двумя полями. Поле title — объект с дословным названием до 60 символов, ID и цитатой. "
        "Каждое свойство в characteristics — такой же объект из трёх строк. Структура ответа:\n"
        '{"title":{"value":"…","fragment_id":"…","quote":"…"},'
        '"characteristics":{"название свойства":{"value":"…","fragment_id":"…","quote":"…"}}}\n'
        "Ключ characteristics — понятное название свойства. "
        + field_instruction
        + "Дополнительные подтверждённые характеристики допустимы. "
        + table_instruction
        + "Для гарантии просмотри отдельный раздел гарантийных обязательств. "
        "Если у гарантии, режима или значения есть ограничение, добавь его в value и quote.\n"
        + _json(ContactMasker().payload(model_data) if context.protected else redact_payload(model_data))
    )
    raw = await llm.run_agent(document_generator_agent, prompt)
    try:
        proposal = Proposal.model_validate(read_json_object(raw))
    except JsonResponseError:
        return Generation(issues=["Верните один JSON-объект по форме из запроса"])
    except ValidationError as error:
        fields = {detail["loc"][0] for detail in error.errors() if detail["loc"]}
        if "title" in fields:
            return Generation(issues=["Поле title должно быть объектом с полями value, fragment_id и quote"])
        return Generation(issues=["Верните characteristics как словарь значений с fragment_id и quote"])
    claims = proposal.model_dump()
    if context.protected and unsafe_output(claims):
        return Generation(security_issue="unsafe_output")
    if claims != redact_payload(claims, known_from=sources):
        return Generation(issues=[CONTACT_ISSUE])
    return Generation(proposal=proposal)


def validate_references(
    context: CardContext, proposal: Proposal, document_ids: list[str],
) -> tuple[list[FragmentReference], list[str]]:
    entries = [(PRODUCT_TITLE_FIELD, proposal.title), *proposal.characteristics.items()]
    fragments = {fragment.id: fragment for fragment in context.fragments}
    with connection() as conn:
        stored = search.source_contents(
            conn, document_ids, list({citation.fragment_id for _, citation in entries}), context.article,
        )
        word_forms = documents.matching_word_forms(
            conn, [claim.value for _, claim in entries], [claim.quote for _, claim in entries],
        )
    references = []
    issues = []
    fields = [field_key(field) for field, _ in entries]
    if len(set(fields)) != len(fields):
        issues.append("Названия характеристик должны быть уникальны")
    for (field, claim), matching_words in zip(entries, word_forms, strict=True):
        fragment = fragments.get(claim.fragment_id)
        found = stored.get(claim.fragment_id)
        quote = _normalize(claim.quote)
        value = _normalize(claim.value)
        if fragment is None:
            issues.append(f"{field} — ссылка {claim.fragment_id} отсутствует в переданном контексте")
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
            if table is None:
                literal = re.search(rf"(?<!\w){re.escape(value)}(?!\w)", quote)
                if field == PRODUCT_TITLE_FIELD and not literal:
                    issues.append(f"{field} — название отсутствует в указанной цитате")
                    continue
                if set(NUMBERS.findall(value)) - set(NUMBERS.findall(quote)):
                    issues.append(f"{field} — числовое значение отсутствует в указанной цитате")
                    continue
                if not literal and not matching_words:
                    issues.append(f"{field} — скопируйте написание значения из цитаты")
                    continue
            references.append(FragmentReference(
                field=field, fragment_id=fragment.id, quote=claim.quote,
                document_id=fragment.document_id, filename=fragment.filename, page=fragment.page,
                page_kind=fragment.page_kind, section=fragment.section, location=fragment.location,
            ))
    return references, issues


def _include_warranty_conditions(context: CardContext, proposal: Proposal) -> tuple[Proposal, str | None]:
    field = next((name for name in proposal.characteristics if field_key(name) == "гарантия"), None)
    if field is None:
        return proposal, None
    claim = proposal.characteristics[field]
    cited = next(fragment for fragment in context.fragments if fragment.id == claim.fragment_id)
    same_product = [
        fragment for fragment in context.fragments if fragment.document_id == cited.document_id
        and (not fragment.article or not cited.article or fragment.article.casefold() == cited.article.casefold())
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


async def verify_document_card(
    context: CardContext, proposal: Proposal, document_ids: list[str],
) -> Verification:
    sources = _sources(context.fragments)
    claims = proposal.model_dump()
    if context.protected and unsafe_output(claims):
        return Verification(security_issue="unsafe_output")
    if claims != redact_payload(claims, known_from=sources):
        return Verification(issues=[CONTACT_ISSUE])
    proposal = proposal.model_copy(update={
        "characteristics": {field: _material_value(field, claim) for field, claim in proposal.characteristics.items()},
    })
    claims = proposal.model_dump()
    references, issues = await asyncio.to_thread(validate_references, context, proposal, document_ids)
    if issues:
        if context.protected and unsafe_output(issues):
            return Verification(security_issue="unsafe_output")
        return Verification(issues=redact_payload(issues, known_from=sources))
    complete, issue = _include_warranty_conditions(context, proposal)
    if issue is not None:
        return Verification(issues=[issue])
    if complete is not proposal:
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
        "утверждения": claims,
        "источники": sources,
    }
    prompt = _json(ContactMasker().payload(model_data) if context.protected else redact_payload(model_data))
    raw = await llm.run_agent(document_critic_agent, prompt, role="aux")
    try:
        report = CritiqueReport.model_validate(read_json_object(raw))
    except (JsonResponseError, ValidationError):
        return Verification(issues=["Критик не подтвердил карточку в установленном формате"])
    if report.verdict != "approve" or report.issues:
        issues = report.issues[:4] or ["Критик не подтвердил утверждения карточки"]
        if context.protected and unsafe_output(issues):
            return Verification(security_issue="unsafe_output")
        return Verification(issues=redact_payload(issues, known_from=sources))

    characteristics = {field: claim.value for field, claim in proposal.characteristics.items()}
    # Тексты карточки собираются из уже проверенных утверждений.
    lines = [f"{field}: {value}" for field, value in characteristics.items()]
    profile = product_profile(proposal.title.value)
    if profile == GENERAL_FIELDS and context.profile is not None:
        profile = tuple(context.profile)
    known = {field_key(key) for key in characteristics}
    missing = [field for field in profile if field_key(field) not in known]
    card = DocumentCard(
        schema_version=3,
        title=proposal.title.value,
        description="\n".join(lines[:4]) or proposal.title.value,
        characteristics=characteristics,
        benefits=lines[:5],
        seo={"title": proposal.title.value, "description": lines[0] if lines else proposal.title.value},
        sources=references,
        missing_fields=missing,
        confidence=(len(profile) - len(missing)) / len(profile),
    )
    card_data = card.model_dump()
    if context.protected and unsafe_output(card_data):
        return Verification(security_issue="unsafe_output")
    if card_data != redact_payload(card_data, known_from=sources):
        return Verification(issues=[CONTACT_ISSUE])
    return Verification(card=card)
