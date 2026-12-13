import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from structlog.testing import capture_logs

from app.llm import client as llm
from app.routers import cards
from app.schemas import CritiqueReport, StructuredCard, SupplierFacts
from app.schemas.cards import read_card_result
from app.services import pipeline
from app.services.card_facts import verify_source_facts
from app.services.json_utils import JsonResponseError, read_json_object
from app.services.structured import build_card

SOURCE = "Мастеровой бас, 5 струн"
TITLE = "Мастеровой бас"
SPARSE = {
    "schema_version": 2,
    "title": TITLE,
    "description": "Количество струн: 5",
    "characteristics": {"Количество струн": "5"},
    "benefits": ["Количество струн: 5"],
    "seo": {"title": TITLE, "description": "Количество струн: 5"},
    "sources": [{"field": "Количество струн", "quote": "5 струн"}],
    "missing_fields": ["Гриф", "Звукосниматели", "Активный предусилитель", "Питание"],
    "confidence": 0.2,
}
BASS = (
    "Мастеровой активный бас, 5 струн, сквозной гриф. Звукосниматели пассивные. "
    "Активный предусилитель — копия Darkglass Tone Capsule. Питание — две батарейки типа «Крона»."
)


@pytest.fixture
def api(monkeypatch):
    replies = []
    calls = []

    async def structured_reply(prompt, schema, deadline):
        calls.append((prompt, schema, deadline))
        return replies.pop(0)

    async def legacy_agent(agent, _prompt, *, role="main"):
        if agent.name == "Extractor":
            return SupplierFacts(product_name=TITLE, missing_fields=SPARSE["missing_fields"] if _prompt == SOURCE else [])
        if agent.name == "Critic":
            return CritiqueReport(verdict="approve")
        return replies.pop(0)

    monkeypatch.setattr(pipeline, "run_agent", legacy_agent)
    monkeypatch.setattr(llm, "run_structured", structured_reply)
    app = FastAPI()
    app.include_router(cards.router)
    with TestClient(app) as http:
        yield http, replies, calls


def test_sparse_public_card_includes_evidence_missing_fields_and_low_confidence(api):
    http, replies, _ = api
    replies.append(json.dumps(SPARSE, ensure_ascii=False))
    result = http.post("/cards", json={"supplier_text": SOURCE})

    assert result.status_code == 200
    assert result.json() == SPARSE


@pytest.mark.parametrize("corrupt_quote", [False, True])
def test_public_card_restores_omitted_confirmed_power_supply(api, corrupt_quote):
    http, replies, calls = api
    canonical = build_card(verify_source_facts(BASS, SupplierFacts(product_name=TITLE)))
    draft = canonical.model_dump()
    draft["characteristics"].pop("Питание")
    if corrupt_quote:
        draft["sources"][0]["quote"] = "сквозной гриф."
    replies.extend([json.dumps(draft)] * 3)

    result = http.post("/cards", json={"supplier_text": BASS})

    assert len(calls) == 1
    if corrupt_quote:
        assert result.status_code == 502
    else:
        assert result.status_code == 200 and result.json() == canonical.model_dump()


def test_public_card_does_not_return_last_draft_after_critic_exhaustion(api, monkeypatch):
    http, replies, calls = api
    canonical = build_card(verify_source_facts(BASS, SupplierFacts(product_name=TITLE)))
    replies.extend([canonical.model_dump_json()] * 3)
    reviews = []

    async def critique(_facts, draft):
        reviews.append(draft)
        return CritiqueReport(verdict="regenerate", issues=["Нужна переделка"])

    monkeypatch.setattr(pipeline, "critique", critique)
    result = http.post("/cards", json={"supplier_text": BASS})

    assert len(calls) == len(reviews) == 3
    assert result.status_code == 502 and "критик" in result.json()["detail"].casefold()


def test_public_card_recovers_copy_typo_and_order_of_confirmed_citations(api):
    http, replies, calls = api
    canonical = build_card(verify_source_facts(BASS, SupplierFacts(product_name=TITLE)))
    draft = canonical.model_dump()
    draft["description"] = draft["description"].replace("Гриф: сквозной", "Gриф: сквозной")
    draft["sources"].reverse()
    replies.append(json.dumps(draft))

    result = http.post("/cards", json={"supplier_text": BASS})

    assert result.status_code == 200 and result.json() == canonical.model_dump()
    assert len(calls) == 1


@pytest.mark.parametrize("changes", [
    {"characteristics": {"Количество струн": "6"}},
    {"seo": {"title": TITLE, "description": "Сделано из красного дерева"}},
    {"sources": [{"field": "Количество струн", "quote": "6 струн"}]},
    {"description": "Gриф: клён"},
    {"confidence": 1.0},
])
def test_public_card_rejects_source_claim_added_by_model(api, changes):
    http, replies, calls = api
    replies.append(json.dumps({**SPARSE, **changes}))
    result = http.post("/cards", json={"supplier_text": SOURCE})

    assert result.status_code == 502
    assert len(calls) == 1


@pytest.mark.parametrize("response", [
    '{"title":"Бас"}',
    '```json\n{"title":"Бас"}\n```',
    'Вот результат {пример}: {"title":"Бас"} Готово.',
])
def test_json_object_from_supported_formats(response):
    assert read_json_object(response) == {"title": "Бас"}


def test_json_object_keeps_braces_and_escaped_quotes_in_text():
    message = {'title': 'Бас {версия "A"}'}
    assert read_json_object(f"Объект {json.dumps(message)} готов") == message


@pytest.mark.parametrize("response", [
    "", "мусор", '{"wrapper": {"title":"Бас"}', '[{"title":"Бас"}]',
    '{"title":"Бас"} {"title":"Гитара"}', '{"title":"Бас","title":"Гитара"}',
])
def test_json_object_rejects_empty_ambiguous_and_invalid_responses(response):
    with pytest.raises(JsonResponseError):
        read_json_object(response)


@pytest.mark.parametrize("changes", [
    {"title": "Б" * 61}, {"confidence": 1.1}, {"confidence": -0.01},
    {"characteristics": {"Количество струн": " "}},
    {"missing_fields": [" количество_струн "]},
    {"sources": []},
])
def test_new_contract_rejects_invalid_card(changes):
    with pytest.raises(ValidationError):
        StructuredCard.model_validate({**SPARSE, **changes})


def test_saved_card_decoder_distinguishes_legacy_and_broken_new_cards():
    old = {key: SPARSE[key] for key in ("title", "description", "characteristics", "benefits")}
    assert read_card_result(old).model_dump() == old
    with pytest.raises(ValidationError):
        read_card_result({**old, "schema_version": 2})
    with pytest.raises(ValidationError):
        read_card_result({**old, "confidence": "unknown"})


def test_model_receives_parse_error_and_corrects_json(api):
    http, replies, calls = api
    replies.extend(["это не JSON", json.dumps(SPARSE)])
    result = http.post("/cards", json={"supplier_text": SOURCE})

    assert result.status_code == 200 and result.json() == SPARSE
    assert len(calls) == 2 and calls[0][2] == calls[1][2]
    assert "ровно один полный JSON-объект" in calls[1][0]
    assert "это не JSON" in calls[1][0]
    assert set(calls[0][1]["required"]) == SPARSE.keys()


def test_repair_requests_only_title_and_preserves_every_other_field(api):
    http, replies, calls = api
    broken = {**SPARSE, "title": "Б" * 61}
    replies.extend([
        json.dumps(broken), json.dumps({"title": TITLE, "description": "Подмена"}),
        json.dumps({"title": TITLE}),
    ])
    with capture_logs() as events:
        result = http.post("/cards", json={"supplier_text": SOURCE})

    assert result.status_code == 200 and result.json() == {**broken, "title": TITLE}
    assert [set(schema["properties"]) for _, schema, _ in calls[1:]] == [{"title"}, {"title"}]
    for prompt, _, _ in calls[1:]:
        payload = json.loads(prompt.split("\n", 1)[1])
        assert payload["черновик"] == broken
        assert payload["ожидаемый ответ"] == {"title": TITLE}
        assert payload["ошибка"]
    assert len({deadline for _, _, deadline in calls}) == 1
    assert any(event.get("event") == "structured_card_repair" and event.get("field") == "title" for event in events)


def test_long_title_does_not_hide_unverified_evidence(api):
    http, replies, calls = api
    replies.extend([
        json.dumps({**SPARSE, "title": "Б" * 61, "sources": [{"field": "Количество струн", "quote": "6 струн"}]}),
        json.dumps({"title": TITLE}),
    ])

    response = http.post("/cards", json={"supplier_text": SOURCE})

    assert response.status_code == 502 and "подтверждённые приложением" in response.json()["detail"]
    assert len(calls) == 1


def test_long_title_with_another_schema_error_uses_whole_card_repair(api):
    http, replies, calls = api
    replies.extend([
        json.dumps({**SPARSE, "title": "Б" * 61, "missing_fields": ["Количество струн"]}),
        json.dumps(SPARSE),
    ])

    response = http.post("/cards", json={"supplier_text": SOURCE})

    assert response.status_code == 200 and response.json() == SPARSE
    assert len(calls) == 2 and set(calls[1][1]["properties"]) == SPARSE.keys()
    assert "Подтверждённое поле" in calls[1][0]


def test_title_repair_exhaustion_does_not_generate_the_card_again(api):
    http, replies, calls = api
    bad_patch = json.dumps({"title": TITLE, "description": "Подмена"})
    replies.extend([json.dumps({**SPARSE, "title": "Б" * 61}), bad_patch, bad_patch])

    response = http.post("/cards", json={"supplier_text": SOURCE})

    assert response.status_code == 502 and "Исчерпан лимит" in response.json()["detail"]
    assert [set(schema["properties"]) for _, schema, _ in calls] == [SPARSE.keys(), {"title"}, {"title"}]
    assert len({deadline for _, _, deadline in calls}) == 1


def test_title_metadata_from_schema_is_corrected_as_a_single_field(api):
    http, replies, calls = api
    replies.extend([json.dumps({**SPARSE, "title": "StructuredCard"}), json.dumps({"title": TITLE})])
    response = http.post("/cards", json={"supplier_text": SOURCE})

    assert response.status_code == 200 and response.json() == SPARSE
    assert set(calls[-1][1]["properties"]) == {"title"}
    assert "подтверждённый заголовок" in calls[-1][0]


@pytest.mark.parametrize("responses, message", [
    (["единичный мусор"] * 3, "Исчерпан лимит"),
    ([""], "пустой ответ"),
])
def test_invalid_answers_exhaust_the_budget_without_success(api, responses, message):
    http, replies, calls = api
    replies.extend(responses)
    result = http.post("/cards", json={"supplier_text": SOURCE})

    assert result.status_code == 502 and message in result.json()["detail"]
    assert len(calls) == len(responses)


def test_nonempty_source_without_confirmed_facts_returns_a_safe_card(api, monkeypatch):
    http, _, calls = api
    agents = []

    async def proposed_facts(agent, _prompt, **_kwargs):
        agents.append(agent.name)
        return SupplierFacts(
            product_name="Блендер",
            characteristics={"Мощность": "800 Вт", "Питание": "220 В"},
        )

    monkeypatch.setattr(pipeline, "run_agent", proposed_facts)
    response = http.post("/cards", json={"supplier_text": "текст"})
    assert response.status_code == 200
    card = response.json()
    assert card["confidence"] == 0 and card["missing_fields"]
    assert card["characteristics"] == {} and card["sources"] == []
    assert agents == ["Extractor"]
    assert not calls


def test_public_card_keeps_power_qualification(api):
    http, replies, _ = api
    source = "Блендер. Мощность — 800 Вт, только в турборежиме."
    canonical = build_card(verify_source_facts(source, SupplierFacts(product_name="Блендер")))
    replies.append(canonical.model_dump_json())

    response = http.post("/cards", json={"supplier_text": source})

    assert response.status_code == 200
    card = response.json()
    assert card["characteristics"] == {"Мощность": "800 Вт, только в турборежиме"}
    assert any("только в турборежиме" in item["quote"] for item in card["sources"])


def test_blender_confidence_uses_extracted_fields_and_only_evidenced_values():
    card = build_card(SupplierFacts(
        product_name="Погружной блендер", missing_fields=["Количество скоростей"],
        characteristics={"Модель": "МиксерПро 800", "Мощность": "800 Вт", "Гарантия": "24 месяца", "Материал ножки": "сталь"},
        evidence={"Модель": "Модель — МиксерПро 800.", "Мощность": "Мощность — 800 Вт.", "Гарантия": "Гарантия — 24 месяца."},
    ))
    assert card.confidence == 0.6
    assert card.missing_fields == ["Количество скоростей", "Материал ножки"]
    assert "Материал ножки" not in card.characteristics
