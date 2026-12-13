"""Проверка фрагментов на входе и результата на выходе."""
import asyncio
import json
from dataclasses import dataclass, field

from app.core.config import settings
from app.guardrails.injection import detect_injection_llm
from app.llm.privacy import ContactMasker
from app.schemas.search import SearchHit
from app.services.document_security import screen, unsafe_output
from app.services.json_utils import parse_llm_json


@dataclass
class GuardReport:
    masked_pii: int = 0
    suspicious_chunks: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return len(self.suspicious_chunks) > settings.suspicious_chunk_limit


async def _detect(text, budget):
    budget.used += 1
    (verdict,) = await asyncio.gather(detect_injection_llm(text), return_exceptions=True)
    if isinstance(verdict, asyncio.CancelledError):
        raise verdict
    if isinstance(verdict, Exception):
        return "detector_unavailable"
    return "prompt_injection" if verdict.suspicious else None


async def guard_context(chunks: list[dict]) -> tuple[list[dict], GuardReport]:
    if len({item["chunk_id"] for item in chunks}) != len(chunks):
        raise ValueError("Повтор идентификатора фрагмента")
    fragments = [
        SearchHit(id=item["chunk_id"], document_id="context", ordinal=index, content=item["text"],
                  filename=item.get("filename") or item["metadata"].get("filename") or "",
                  section=item["metadata"].get("section") or "", location={}, page=1, page_kind="logical",
                  score=0, article=None, brand=None)
        for index, item in enumerate(chunks)
    ]
    outcome = await screen(["context"], fragments, detector=_detect, apply_threshold=False)
    allowed = set(outcome.allowed)
    report = GuardReport(masked_pii=sum(outcome.report.documents[0].masked.values()),
                         suspicious_chunks=[f.id for f in fragments if f.id not in allowed])
    usable = []
    for item in chunks:
        if item["chunk_id"] in allowed:
            masked = outcome.masked_fields.get(item["chunk_id"], {})
            usable.append({**item, "text": masked.get("content", item["text"]),
                           "filename": masked.get("filename", item.get("filename") or ""),
                           "metadata": ContactMasker().payload(item["metadata"]) | {
                               key: value for key, value in masked.items() if key in {"filename", "section"}
                           }})
    return usable, report


def guard_output(card_json: str) -> tuple[str, list[str]]:
    data = parse_llm_json(card_json)
    masker = ContactMasker()
    masker.payload(data)
    masked = masker.payload(data)
    issues = ["Персональные данные в карточке"] if masked != data else []
    if unsafe_output(data) and not issues:
        issues.append("Обнаружены признаки инъекции или служебные метки")
    return json.dumps(masked, ensure_ascii=False), issues
