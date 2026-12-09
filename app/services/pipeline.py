"""Стадии пайплайна: extract → generate → critique.

Каждая функция — один агент-шаг. Один и тот же код работает в трёх runtime:
- FastAPI-эндпоинт (шаг 1 практики),
- Celery-воркер (шаги 2-3),
- Temporal activity (шаг 4).
Это и есть выигрыш слоистой архитектуры.
"""
import json

from pydantic import ValidationError

from app.agents.prompts import critic_agent, extractor_agent, generator_agent
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.client import run_agent
from app.schemas import CardDraft, CardSelection, CritiqueReport, SupplierFacts
from app.schemas.cards import CardDraft as ContractCardDraft
from app.services.card_facts import (
    draft_issues,
    fact_lines,
    put_confirmed_model_first,
    render_card,
    verify_source_facts,
)
from app.services.json_utils import JsonResponseError, read_strict_json_object

log = get_logger(__name__)


async def extract(supplier_text: str) -> SupplierFacts:
    """Разобрать предложенные моделью факты перед сверкой с источником."""
    log.info("step_extract_start")
    result = await run_agent(extractor_agent, supplier_text)
    if not isinstance(result, SupplierFacts):
        result = SupplierFacts.model_validate_json(_ensure_json(result))
    return result


async def extract_verified(supplier_text: str) -> SupplierFacts:
    return verify_source_facts(supplier_text, await extract(supplier_text))


async def generate(
    facts: SupplierFacts, feedback: list[str] | None = None, *, accept_full_draft: bool = False
) -> CardDraft:
    facts_with_ids = dict(enumerate(fact_lines(facts), start=1))
    if not facts_with_ids:
        return render_card(facts, CardSelection())
    prompt = f"Товар: {facts.product_name}\nФакты с номерами:\n"
    prompt += json.dumps(facts_with_ids, ensure_ascii=False, indent=2)
    if feedback:
        issues = "\n".join(f"- {issue}" for issue in feedback)
        prompt += f"\n\nЗамечания критика, учти:\n{issues}"

    result = await run_agent(generator_agent, prompt)
    if accept_full_draft and isinstance(result, str):
        result = read_strict_json_object(_ensure_json(result))
    if accept_full_draft and isinstance(result, dict):
        # CardSelection игнорирует незнакомые поля, поэтому сначала распознаём черновик.
        response_schema = CardDraft if "title" in result or "description" in result else CardSelection
        try:
            result = response_schema.model_validate(result)
        except ValidationError:
            raise JsonResponseError("Ответ генератора не соответствует схеме черновика или выбора фактов") from None
    if accept_full_draft and isinstance(result, CardDraft):
        title = put_confirmed_model_first(facts, result.title)
        log.info("generation_full_draft", model_moved=title != result.title)
        return render_card(facts, CardSelection()).model_copy(update={"title": title})
    if not isinstance(result, CardSelection):
        try:
            result = CardSelection.model_validate_json(_ensure_json(result))
        except ValidationError:
            log.warning("generation_selection_invalid")
            result = CardSelection()
    return render_card(facts, result)


async def critique(facts: SupplierFacts, draft: CardDraft, *, allow_fact_title: bool = False) -> CritiqueReport:
    issues = draft_issues(facts, draft, allow_fact_title=allow_fact_title)
    if issues:
        # Значения из черновика добавляются в замечания в кавычках «…».
        log.info(
            "critique_rule_rejected",
            issues_count=len(issues),
            issues=[issue.partition(" «")[0] for issue in issues],
        )
        return CritiqueReport(verdict="regenerate", issues=issues)

    prompt = (
        f"Факты о товаре:\n{facts.model_dump_json(indent=2)}"
        f"\n\nЧерновик карточки для проверки:\n{draft.model_dump_json(indent=2)}"
    )
    result = await run_agent(critic_agent, prompt)
    if isinstance(result, CritiqueReport):
        return result
    return CritiqueReport.model_validate_json(_ensure_json(result))


def _ensure_json(text) -> str:
    """Локальные модели иногда оборачивают JSON в ```json ... ``` — срезаем."""
    s = str(text).strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0]
    return s.strip()


async def run_pipeline(
    supplier_text: str, max_attempts: int = 3
) -> tuple[ContractCardDraft, int, str, str]:
    """Полный цикл: extract → (generate → critique → feedback)* → итог.

    Использует результат Extractor по контракту отдельного пайплайна.
    В рабочих маршрутах факты сверяются с исходным текстом через extract_verified.
    Возвращает (итоговый черновик, число генераций, вердикт, статус).
    """
    if max_attempts < 1:
        raise ValueError("Нужна хотя бы одна попытка генерации")

    facts = await extract(supplier_text)
    feedback = None
    for attempt in range(1, max_attempts + 1):
        try:
            draft = await generate(facts, feedback, accept_full_draft=True)
        except JsonResponseError as error:
            draft = render_card(facts, CardSelection())
            report = CritiqueReport(verdict="regenerate", issues=[str(error)])
        else:
            report = await critique(facts, draft, allow_fact_title=True)
        if report.verdict == "approve":
            break
        feedback = report.issues
        if attempt < max_attempts:
            log.info("pipeline_regenerate", attempt=attempt, issues_count=len(feedback))

    total = len(facts.characteristics) + len(facts.missing_fields)
    confidence = len(facts.characteristics) / total if total else 0.0
    if report.verdict == "regenerate":
        safe_title = render_card(facts, CardSelection()).title
        draft = draft.model_copy(update={"title": safe_title})
    result = ContractCardDraft.model_validate({
        **draft.model_dump(), "missing_fields": facts.missing_fields, "confidence": confidence,
    })
    if report.verdict == "regenerate":
        return result, attempt, "rejected", "rejected"
    status = "done" if confidence >= settings.card_confidence_threshold else "needs_review"
    return result, attempt, "approved", status
