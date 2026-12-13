"""Два уровня проверки недоверенного текста перед генерацией."""
from dataclasses import dataclass

from app.guardrails.pii import mask_pii
from app.llm.usage import ModelCallBudget
from app.services.document_security import detect_fragment, suspicious_text


@dataclass(frozen=True)
class InjectionVerdict:
    suspicious: bool
    reason: str = ""


def detect_injection_regex(text: str) -> InjectionVerdict:
    return InjectionVerdict(True, "prompt_injection") if suspicious_text(text) else InjectionVerdict(False)


async def detect_injection_llm(text: str) -> InjectionVerdict:
    reason = await detect_fragment(mask_pii(text)[0], ModelCallBudget(1))
    return InjectionVerdict(reason is not None, reason or "")
