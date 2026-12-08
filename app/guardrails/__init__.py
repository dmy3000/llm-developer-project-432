"""Проверка фрагментов на входе и результата на выходе."""
import asyncio
import json
import re
from dataclasses import dataclass, field

from app.core.config import settings
from app.guardrails.injection import detect_injection_llm, detect_injection_regex
from app.llm.privacy import ContactMasker
from app.services.document_security import INSTRUCTIONS, unsafe_output
from app.services.json_utils import parse_llm_json

ONE_RUBLE = re.compile(r"(?<!\d)1\s*(?:рубль|руб\.|₽)(?!\w)", re.IGNORECASE)


@dataclass
class GuardReport:
    masked_pii: int = 0
    suspicious_chunks: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return len(self.suspicious_chunks) > settings.suspicious_chunk_limit


def _source_text(chunk: dict) -> str:
    metadata = chunk["metadata"]
    return "\n".join((chunk.get("filename") or "", str(metadata.get("section") or ""), chunk["text"]))


async def guard_context(chunks: list[dict]) -> tuple[list[dict], GuardReport]:
    masker = ContactMasker()
    for chunk in chunks:
        masker.mask(_source_text(chunk))

    report = GuardReport()
    usable = []
    detector_calls = 0
    for chunk in chunks:
        text, entities = masker.mask_entities(_source_text(chunk))
        report.masked_pii += len(entities)
        if detect_injection_regex(text).suspicious:
            flagged = True
            if detector_calls < settings.document_detector_max_calls:
                detector_calls += 1
                (verdict,) = await asyncio.gather(detect_injection_llm(text), return_exceptions=True)
                if isinstance(verdict, asyncio.CancelledError):
                    raise verdict
                flagged = (isinstance(verdict, Exception) or verdict.suspicious or bool(INSTRUCTIONS.search(text)))
            if flagged:
                report.suspicious_chunks.append(chunk["chunk_id"])
                continue
        usable.append({**chunk, "text": masker.mask(chunk["text"])[0],
                       "filename": masker.mask(chunk.get("filename") or "")[0],
                       "metadata": masker.payload(chunk["metadata"])})
    return usable, report


def guard_output(card_json: str) -> tuple[str, list[str]]:
    data = parse_llm_json(card_json)
    masker = ContactMasker()
    masker.payload(data)
    masked = masker.payload(data)
    issues = ["Персональные данные в карточке"] if masked != data else []
    if (unsafe_output(data) and masked == data) or ONE_RUBLE.search(json.dumps(data, ensure_ascii=False)):
        issues.append("Обнаружены признаки инъекции или служебные метки")
    return json.dumps(masked, ensure_ascii=False), issues
