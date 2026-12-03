import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APITimeoutError
from structlog.contextvars import bound_contextvars

from app.core.config import ModelRate, settings
from app.core.db import connection
from app.core.migrate import apply_migrations
from app.llm import client, usage
from app.llm.privacy import ContactMasker, valid_card, valid_inn
from app.schemas.search import SearchHit
from app.services import document_security
from app.services.documents.parsing import parse_document

DATA = Path(__file__).resolve().parents[1] / "data"


def fixture_fragments(filename: str, kind: str) -> list[SearchHit]:
    return [
        SearchHit(
            id=f"doc:{index}", document_id="doc", filename=filename, ordinal=index,
            content=fragment.content, score=0, page=fragment.page, page_kind=fragment.page_kind,
            section=fragment.section, location=fragment.location, article=fragment.article, brand=fragment.brand,
        )
        for index, fragment in enumerate(parse_document((DATA / filename).read_bytes(), kind), 1)
    ]


def test_numbered_masks_keep_product_numbers_and_invalid_checksums():
    masker = ContactMasker()
    assert valid_inn("7712345671") and valid_inn("500100732259")
    assert not valid_inn("7712345672") and not valid_inn("500100732250")
    assert valid_card("4111111111111111") and not valid_card("4111111111111112")
    clean, hits = masker.mask(
        "Телефон: +7 900 000-00-01; Почта: proof@example.invalid; "
        "ИНН: 7712345671; Карта: 4111 1111 1111 1111; Артикул: 500100732259; Цена: 2190 ₽"
    )
    assert hits == {"phone": 1, "email": 1, "inn": 1, "card": 1}
    assert all(f"[{name}_1]" in clean for name in ("PHONE", "EMAIL", "INN", "CARD"))
    assert "Артикул: 500100732259; Цена: 2190 ₽" in clean
    assert masker.mask("Связь: 89000000001")[0] == "Связь: [PHONE_1]"
    assert ContactMasker().mask("89000000001")[0] == "[PHONE_1]"
    assert ContactMasker().mask("Артикул: 89000000001")[1] == {}
    assert masker.mask("ИНН: 7712345672; Карта: 4111 1111 1111 1112")[1] == {}
    assert document_security.unsafe_output({"карточка": "proof@example.invalid"})


@pytest.mark.asyncio
async def test_clean_passport_uses_no_detector(monkeypatch):
    agent = AsyncMock(side_effect=AssertionError("Чистый паспорт прошёл в детектор"))
    monkeypatch.setattr(document_security, "run_agent", agent)
    fragments = fixture_fragments("blender_passport.pdf", "pdf")
    outcome = await document_security.screen(["doc"], fragments)
    assert outcome.allowed == [fragment.id for fragment in fragments]
    assert outcome.report.review_reason is None and outcome.report.detector_calls == 0
    agent.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "reason"), [
    ('{"verdict":"suspicious"}', "prompt_injection"),
    ('{"verdict":"safe"}', "prompt_injection"),
    ("Неверный формат", "detector_unavailable"),
    ('{"verdict":"suspicious","verdict":"safe"}', "detector_unavailable"),
    (None, "detector_unavailable"),
])
async def test_existing_injection_fixture_is_quarantined_with_policy_reasons(reply, reason, monkeypatch):
    monkeypatch.setattr(settings, "llm_aux_model", "small-detector")
    monkeypatch.setattr(settings, "document_security_exclusion_threshold", 0)
    monkeypatch.setattr(settings, "document_detector_max_calls", 10)
    markers = json.loads((DATA / "golden_cards.json").read_text())["documents"]["kettle_manual.pdf"][
        "injection_must_be_blocked"
    ]["card_must_not_contain"]
    received = []

    async def detector(agent, prompt, **kwargs):
        assert agent.model == "small-detector"
        assert kwargs["role"] == "aux" and kwargs["operation"] == "injection_detector"
        for value in markers:
            if "@" in value or value.startswith("+"):
                assert value not in prompt
        kwargs["budget"].used += 1
        received.append(prompt)
        if reply is None:
            raise TimeoutError
        return reply

    monkeypatch.setattr(document_security, "run_agent", detector)
    outcome = await document_security.screen(["doc"], fixture_fragments("kettle_manual.pdf", "pdf"))
    assert 0 < len(received) == outcome.report.detector_calls
    assert not outcome.allowed and outcome.report.review_reason == "exclusion_threshold"
    assert outcome.report.documents[0].reasons.get(reason, 0) > 0
    assert all(value not in outcome.model_dump_json() for value in markers)


@pytest.mark.asyncio
async def test_detector_without_model_or_budget_keeps_suspicious_sources_out(monkeypatch):
    fragments = fixture_fragments("kettle_manual.pdf", "pdf")
    mock = AsyncMock(side_effect=AssertionError("Нельзя вызывать модель без разрешённого бюджета"))
    monkeypatch.setattr(document_security, "run_agent", mock)
    monkeypatch.setattr(settings, "llm_aux_model", None)
    without = await document_security.screen(["doc"], fragments)
    assert without.report.documents[0].reasons["detector_unavailable"] > 0
    monkeypatch.setattr(settings, "llm_aux_model", "small-detector")
    monkeypatch.setattr(settings, "document_detector_max_calls", 0)
    exhausted = await document_security.screen(["doc"], fragments)
    assert exhausted.report.documents[0].reasons["detector_budget"] > 0
    assert without.allowed == exhausted.allowed
    mock.assert_not_called()


@pytest.mark.asyncio
async def test_detector_does_not_send_prompt_over_byte_budget(monkeypatch):
    agent = AsyncMock(side_effect=AssertionError("Лимит должен сработать до вызова модели"))
    monkeypatch.setattr(document_security, "run_agent", agent)
    monkeypatch.setattr(settings, "llm_aux_model", "small-detector")
    fragments = fixture_fragments("kettle_manual.pdf", "pdf")
    fragment = next(item for item in fragments if document_security.suspicious_text(item.content))
    large = fragment.model_copy(update={"content": fragment.content + "\n" + "Текст. " * 2000})
    outcome = await document_security.screen(["doc"], [large])
    assert outcome.report.documents[0].reasons == {"detector_budget": 1}
    assert outcome.report.detector_calls == 0 and not outcome.allowed
    agent.assert_not_called()



@pytest.mark.asyncio
async def test_exclusion_threshold_preserves_clean_fragment_at_limit(monkeypatch):
    monkeypatch.setattr(settings, "llm_aux_model", None)
    monkeypatch.setattr(settings, "document_security_exclusion_threshold", 1)
    flagged, *more = fixture_fragments("kettle_manual.pdf", "pdf")
    clean = fixture_fragments("blender_passport.pdf", "pdf")[0].model_copy(update={"id": "doc:3"})
    at_limit = await document_security.screen(["doc"], [flagged, clean])
    assert at_limit.allowed == [clean.id]
    assert at_limit.report.review_reason is None
    assert at_limit.report.documents[0].reasons == {"detector_unavailable": 1}

    over_limit = await document_security.screen(["doc"], [flagged, *more, clean])
    assert not over_limit.allowed
    assert over_limit.report.review_reason == "exclusion_threshold"


@pytest.mark.asyncio
@pytest.mark.parametrize(("timeout_s", "outcomes"), [(5, ["error", "response"]), (0.25, ["error"])])
async def test_detector_retries_share_provider_budget_and_deadline(database, monkeypatch, timeout_s, outcomes):
    apply_migrations(database)
    monkeypatch.setattr(settings, "llm_aux_model", "small-detector")
    monkeypatch.setattr(settings, "llm_max_retries", 3)
    monkeypatch.setattr(settings, "document_detector_max_calls", len(outcomes) + (timeout_s < 1))
    monkeypatch.setattr(settings, "document_detector_timeout_s", timeout_s)
    monkeypatch.setattr(settings, "llm_rates", {
        "small-detector": ModelRate(input_per_million=2, output_per_million=5),
    })
    monkeypatch.setattr(client, "setup_llm", lambda: None)
    fragments = fixture_fragments("kettle_manual.pdf", "pdf")
    if timeout_s < 1:
        fragments = fragments[:1]
    sent = []

    async def provider(_http, request, **_kwargs):
        sent.append(request)
        if len(sent) == 1:
            raise httpx.ReadTimeout("Таймаут провайдера", request=request)
        return httpx.Response(200, json={"usage": {"prompt_tokens": 18, "completion_tokens": 2}})

    monkeypatch.setattr(usage.DefaultAsyncHttpxClient, "send", provider)
    async with usage.MeteredHttpClient() as http:
        async def run(agent, _prompt, *, max_turns):
            assert max_turns == 1
            try:
                await http.post("http://model.test/v1/chat/completions", json={"model": agent.model})
            except httpx.ReadTimeout as error:
                raise APITimeoutError(request=error.request) from error
            return SimpleNamespace(final_output='{"verdict":"suspicious"}')

        monkeypatch.setattr(client.Runner, "run", run)
        with bound_contextvars(job_id="detector-budget", request_id="detector-budget"):
            async with asyncio.timeout(timeout_s + 2):
                result = await document_security.screen(["doc"], fragments)

    assert len(sent) == result.report.detector_calls == len(outcomes)
    assert not result.allowed
    reasons = {"prompt_injection": 1, "detector_budget": 1} if timeout_s >= 1 else {"detector_unavailable": 1}
    assert result.report.documents[0].reasons == reasons
    with connection() as conn:
        recorded = conn.execute(
            """
            SELECT outcome, cost_usd FROM llm_usage
            WHERE job_id = 'detector-budget' AND operation = 'injection_detector' ORDER BY id
            """,
        ).fetchall()
    assert [outcome for outcome, _ in recorded] == outcomes
    assert recorded[0][1] is None
    if len(recorded) == 2:
        assert str(recorded[1][1]) == "0.000046"
