"""Два уровня проверки недоверенного текста перед генерацией."""
import json
from dataclasses import dataclass

from app.core.config import settings
from app.guardrails.pii import mask_pii
from app.llm.usage import ModelCallBudget
from app.services.document_security import (
    DETECTOR_MAX_BYTES,
    INSTRUCTIONS,
    classify,
    suspicious_text,
)


@dataclass(frozen=True)
class InjectionVerdict:
    suspicious: bool
    reason: str = ""


def detect_injection_regex(text: str) -> InjectionVerdict:
    return InjectionVerdict(True, "prompt_injection") if suspicious_text(text) else InjectionVerdict(False)


async def detect_injection_llm(text: str) -> InjectionVerdict:
    if not settings.llm_aux_model or settings.llm_aux_model == settings.llm_model:
        return InjectionVerdict(True, "detector_unavailable")
    prompt = json.dumps({"fragment": mask_pii(text)[0]}, ensure_ascii=False)
    if len(prompt.encode("utf-8")) > DETECTOR_MAX_BYTES:
        return InjectionVerdict(True, "detector_budget")
    reason = await classify(prompt, ModelCallBudget(1))
    if reason is None and INSTRUCTIONS.search(text):
        reason = "prompt_injection"
    return InjectionVerdict(reason is not None, reason or "")
