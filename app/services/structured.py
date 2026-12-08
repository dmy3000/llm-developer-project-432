"""Подтверждённая карточка и ограниченное исправление ответа модели."""
import asyncio
import json
import re

from pydantic import ValidationError

from app.agents.prompts import structured_card_agent
from app.core.config import settings
from app.core.logging import get_logger
from app.llm import client as llm
from app.llm.client import run_agent
from app.schemas import CardSelection, StructuredCard, SupplierFacts
from app.schemas.cards import CardDraft, TitleRepair, field_key
from app.services import pipeline
from app.services.card_facts import UNKNOWN_DESCRIPTION, render_card
from app.services.json_utils import JsonResponseError, parse_llm_json, read_json_object

log = get_logger(__name__)

BASS_FIELDS = ("Количество струн", "Гриф", "Звукосниматели", "Активный предусилитель", "Питание")
BLENDER_FIELDS = ("Модель", "Мощность", "Количество скоростей", "Материал ножки", "Гарантия")
GENERAL_FIELDS = ("Модель", "Гарантия")
MAX_REPAIRS = 2
CARD_SCHEMA = StructuredCard.model_json_schema()
CONTRACT_CARD_SCHEMA = CardDraft.model_json_schema()
TITLE_SCHEMA = TitleRepair.model_json_schema()
TITLE_SCHEMA.pop("title")
TITLE_SCHEMA["properties"]["title"].pop("title")
UNVERIFIED_FACTS = "UnverifiedCardFacts"
INVALID_RESPONSE = "InvalidStructuredCard"


class StructuredOutputError(RuntimeError):
    """Модель исчерпала время или попытки исправления формата."""


class CardFactsError(ValueError):
    """Ответ расходится с подтверждёнными данными."""


class CardValidationError(ValueError):
    """Модель исчерпала попытки вернуть черновик по схеме."""


async def validate_or_retry(prompt: str) -> CardDraft:
    original = f"Верни JSON по схеме: {json.dumps(CONTRACT_CARD_SCHEMA, ensure_ascii=False)}\n\n{prompt}"
    request = original
    for _ in range(MAX_REPAIRS + 1):
        try:
            raw = await run_agent(structured_card_agent, request)
            return CardDraft.model_validate(parse_llm_json(raw))
        except (JsonResponseError, ValidationError) as error:
            reason = _validation_message(error)
            request = f"{original}\n\nИсправь предыдущий ответ. Ошибка: {reason}"
    raise CardValidationError(reason)


def _validation_message(error: JsonResponseError | ValidationError) -> str:
    if isinstance(error, JsonResponseError):
        return str(error)
    return ". ".join(
        f"{'.'.join(map(str, item['loc'])) or 'карточка'}: {item['msg']}"
        for item in error.errors(include_url=False, include_context=False, include_input=False)
    )


async def regenerate_field(draft: CardDraft, field: str, error: str) -> CardDraft:
    if field not in CardDraft.model_fields:
        raise CardValidationError("Неизвестное поле карточки")
    prompt = (f"Исправь только поле {field!r}. Верни JSON-объект с одним этим полем. "
              f"Ошибка: {error}\nКарточка: {draft.model_dump_json()}")
    try:
        raw = await run_agent(structured_card_agent, prompt)
        parsed = parse_llm_json(raw)
        if field not in parsed:
            raise CardValidationError(f"Ответ не содержит поле {field}")
        return CardDraft.model_validate({**draft.model_dump(), field: parsed[field]})
    except (JsonResponseError, ValidationError) as validation_error:
        raise CardValidationError(_validation_message(validation_error)) from None


def confidence_gate(draft: CardDraft) -> str:
    return "done" if draft.confidence >= settings.card_confidence_threshold else "needs_review"


def product_profile(product_name: str) -> tuple[str, ...]:
    if re.search(r"\bбас(?:-гитара)?\b", product_name, re.IGNORECASE):
        return BASS_FIELDS
    if re.search(r"\bблендер\b", product_name, re.IGNORECASE):
        return BLENDER_FIELDS
    return GENERAL_FIELDS


def build_card(facts: SupplierFacts) -> StructuredCard:
    characteristics = {key: value for key, value in facts.characteristics.items() if facts.evidence.get(key)}
    confirmed = facts.model_copy(update={"characteristics": characteristics})
    draft = render_card(confirmed, CardSelection())
    profile = product_profile(facts.product_name)
    known = {field_key(key) for key in characteristics}
    missing = [key for key in profile if field_key(key) not in known]
    return StructuredCard(
        **draft.model_dump(), schema_version=2,
        seo={"title": draft.title, "description": draft.description.splitlines()[0]},
        sources=[{"field": key, "quote": facts.evidence[key]} for key in characteristics],
        missing_fields=missing, confidence=(len(profile) - len(missing)) / len(profile),
    )


def _check_proposal(data: dict, canonical: StructuredCard) -> None:
    allowed_lines = {f"{key}: {value}" for key, value in canonical.characteristics.items()} or {UNKNOWN_DESCRIPTION}
    characteristics = data.get("characteristics")
    if isinstance(characteristics, dict) and any(
        isinstance(value, str) and value.strip() and canonical.characteristics.get(key) != value.strip()
        for key, value in characteristics.items()
    ):
        raise CardFactsError("Карточка содержит неподтверждённую характеристику")
    seo = data.get("seo")
    if isinstance(seo, dict):
        seo_title = seo.get("title")
        if isinstance(seo_title, str) and seo_title.strip() and seo_title.strip() != canonical.title:
            raise CardFactsError("Заголовок SEO не совпадает с подтверждённым названием")
    snippets = [data.get("description")]
    benefits = data.get("benefits")
    if isinstance(benefits, list):
        snippets.extend(benefits)
    if isinstance(seo, dict):
        snippets.append(seo.get("description"))
    if any(
        line not in allowed_lines
        for snippet in snippets if isinstance(snippet, str)
        for line in snippet.strip().splitlines()
    ):
        raise CardFactsError("Текст карточки или SEO содержит неподтверждённое утверждение")


def _validate_proposal(data: dict, canonical: StructuredCard) -> StructuredCard:
    _check_proposal(data, canonical)
    card = StructuredCard.model_validate(data)
    confirmed_fields = {"characteristics", "sources", "missing_fields", "confidence"}
    if card.model_dump(include=confirmed_fields) != canonical.model_dump(include=confirmed_fields):
        raise CardFactsError("Модель изменила данные карточки, подтверждённые приложением")
    return card


async def generate_structured(
    facts: SupplierFacts, feedback: list[str] | None = None, *, activity_budget: float | None = None,
) -> StructuredCard:
    canonical = build_card(facts)
    if not canonical.characteristics:
        return canonical
    budget = settings.llm_timeout_s * 2
    if activity_budget is not None:
        budget = min(budget, activity_budget * 0.9)
    deadline = asyncio.get_running_loop().time() + budget
    expected = canonical.model_dump()
    request: dict = {"образец": expected, "замечания критика": feedback or []}
    draft_to_patch = None
    for attempt in range(MAX_REPAIRS + 1):
        title_only = draft_to_patch is not None
        schema = TITLE_SCHEMA if title_only else CARD_SCHEMA
        if title_only:
            payload = {
                "черновик": draft_to_patch,
                "ошибка": request["ошибка"],
                "ожидаемый ответ": {"title": canonical.title},
            }
            instruction = (
                "Исправь только title. Черновик передан как данные для исправления. "
                "Верни только JSON-объект из поля «ожидаемый ответ» с подтверждённым заголовком."
            )
        else:
            payload = request
            instruction = (
                "Верни карточку по образцу. Разрешено только переупорядочить или сократить готовые "
                "строки описания и преимуществ. Остальные поля скопируй из образца."
            )
        if attempt:
            log.info("structured_card_repair", field="title" if title_only else None, attempt=attempt)
        try:
            raw = await llm.run_structured(f"{instruction}\n{json.dumps(payload, ensure_ascii=False)}", schema, deadline)
        except TimeoutError:
            raise StructuredOutputError("Истёк срок генерации и исправления карточки") from None
        if not raw or not raw.strip():
            raise StructuredOutputError("Модель вернула пустой ответ")

        try:
            data = read_json_object(raw)
            if title_only:
                patch = TitleRepair.model_validate(data)
                data = {**draft_to_patch, "title": patch.title}
            card = _validate_proposal(data, canonical)
            if card.title == canonical.title:
                return card
            if not title_only:
                draft_to_patch = data
            reason = "title: используй подтверждённый заголовок из образца"
        except JsonResponseError as error:
            reason = str(error)
        except ValidationError as error:
            errors = error.errors(include_url=False, include_context=False, include_input=False)
            if not title_only and len(errors) == 1 and errors[0]["loc"] == ("title",) and (
                errors[0]["type"] == "string_too_long"
            ):
                # Ошибка поля может скрывать проверку всей карточки и её источников.
                try:
                    _validate_proposal({**data, "title": canonical.title}, canonical)
                except ValidationError as other_error:
                    errors.extend(other_error.errors(include_url=False, include_context=False, include_input=False))
                else:
                    draft_to_patch = data
            reason = ". ".join(
                f"{'.'.join(map(str, item['loc'])) or 'карточка'}: {item['msg']}" for item in errors[:5]
            )
        request.update({"предыдущий ответ": raw, "ошибка": reason})
    raise StructuredOutputError(f"Исчерпан лимит исправлений карточки. {reason}")


async def run_structured_pipeline(supplier_text: str) -> StructuredCard:
    facts = await pipeline.extract(supplier_text)
    feedback = None
    for _ in range(3):
        draft = await generate_structured(facts, feedback)
        if draft.confidence < settings.card_confidence_threshold:
            return draft
        report = await pipeline.critique(facts, draft)
        if report.verdict == "approve":
            return draft
        feedback = report.issues
    return draft
