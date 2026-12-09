"""Тесты пайплайна с mock-агентами: без LM Studio и без сети."""
import asyncio
import json

import pytest
from structlog.testing import capture_logs

from app.llm import client as llm_client
from app.schemas import CardDraft, CardSelection, CritiqueReport, SupplierFacts
from app.schemas.cards import CardDraft as ContractCardDraft
from app.services import pipeline as steps
from app.services.card_facts import _is_supported_title, render_card

SOURCE = (
    "Блендер погружной «МиксерПро 800». Мощность — 800 Вт. Питание — 220 В, 50 Гц. "
    "Материал ножки — нержавеющая сталь. Гарантия — 24 месяца."
)
BASS_SOURCE = (
    "Мастеровой активный бас, 5 струн, сквозной гриф. Звукосниматели пассивные. "
    "Активный предусилитель — копия Darkglass Tone Capsule. Питание — две батарейки типа «Крона»."
)


def _facts() -> SupplierFacts:
    return SupplierFacts(
        product_name="Блендер погружной «МиксерПро 800»",
        characteristics={
            "Мощность": "800 Вт",
            "Питание": "220 В, 50 Гц",
            "Материал ножки": "нержавеющая сталь",
            "Гарантия": "24 месяца",
        },
    )


@pytest.fixture
def fake_llm(monkeypatch):
    """Подменяем run_agent: сценарий задаётся тестом."""
    calls = {"n": 0}
    agents = []
    prompts = []
    scenario: list = []

    async def fake_run(agent, prompt, *, role="main"):
        result = scenario[calls["n"]]
        calls["n"] += 1
        agents.append(agent.name)
        prompts.append(prompt)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(steps, "run_agent", fake_run)
    return {"scenario": scenario, "calls": calls, "agents": agents, "prompts": prompts}


def test_extract_parses_json_with_markdown_fencing(fake_llm):
    fake_llm["scenario"].append("```json\n" + _facts().model_dump_json() + "\n```")
    assert asyncio.run(steps.extract("текст поставщика")) == _facts()


def test_extract_verified_preserves_supported_evidence(fake_llm):
    fake_llm["scenario"].append(_facts())
    facts = asyncio.run(steps.extract_verified(SOURCE))
    assert facts.product_name.startswith("Блендер")
    assert facts.characteristics == _facts().characteristics
    assert facts.evidence["Мощность"] == "Мощность — 800 Вт."
    assert facts.evidence["Питание"] == "Питание — 220 В, 50 Гц."


@pytest.mark.parametrize("selection", [CardSelection(), CardSelection().model_dump_json()])
def test_pipeline_approves_on_first_critique(fake_llm, selection):
    fake_llm["scenario"] += [_facts(), selection, CritiqueReport(verdict="approve")]
    draft, attempts, verdict, status = asyncio.run(steps.run_pipeline(SOURCE))
    assert verdict == "approved"
    assert status == "done"
    assert attempts == 1
    assert draft.title == _facts().product_name
    assert draft.characteristics == _facts().characteristics


@pytest.mark.parametrize("title, supported", [
    ("Погружной блендер «МиксерПро 800»", True),
    ("Беспроводной погружной блендер «МиксерПро 800»", False),
])
def test_supported_title_rephrasing(title, supported):
    assert _is_supported_title(_facts(), title) is supported


@pytest.mark.parametrize("product_name, title, expected_title", [
    (_facts().product_name, "МиксерПро 800 — погружной блендер", "МиксерПро 800 — погружной блендер"),
    (_facts().product_name, "Блендер погружной «МиксерПро 800»", "МиксерПро 800 — блендер погружной"),
    (_facts().product_name, "Погружной блендер «МиксерПро 800»", "МиксерПро 800 — погружной блендер"),
    (
        _facts().product_name,
        "МиксерПро 800; Мощность: 800 Вт, только в турборежиме",
        "МиксерПро 800; Мощность: 800 Вт, только в турборежиме",
    ),
    (
        "Блендер «МП 8»",
        "Блендер «МП 8»; Мощность: 800 Вт, только в турборежиме",
        "МП 8 — блендер; Мощность: 800 Вт, только в турборежиме",
    ),
])
@pytest.mark.parametrize("as_json", [False, True])
def test_pipeline_approves_with_full_draft_response(fake_llm, monkeypatch, product_name, title, expected_title, as_json):
    monkeypatch.setattr(steps.settings, "card_confidence_threshold", 0.6)
    facts = SupplierFacts(
        product_name=product_name,
        characteristics={"Мощность": "800 Вт, только в турборежиме", "Питание": "220 В"},
    )
    proposed = ContractCardDraft(
        title=title,
        description="Стальной корпус",
        characteristics={"Мощность": "800 Вт", "Материал корпуса": "сталь"},
        benefits=["Стальной корпус"],
    )
    response = proposed.model_dump_json() if as_json else proposed
    fake_llm["scenario"] += [facts, response, CritiqueReport(verdict="approve")]

    draft, attempts, verdict, status = asyncio.run(steps.run_pipeline("текст"))

    assert (attempts, verdict, status) == (1, "approved", "done")
    assert fake_llm["agents"] == ["Extractor", "Generator", "Critic"]
    reviewed = json.loads(fake_llm["prompts"][-1].split("Черновик карточки для проверки:\n", 1)[1])
    assert reviewed["title"] == draft.title == expected_title
    assert reviewed == draft.model_dump(include=set(reviewed))
    assert draft.characteristics == facts.characteristics
    assert "800 Вт, только в турборежиме" in draft.description
    assert "корпус" not in draft.model_dump_json()
    assert draft.confidence == 1


@pytest.mark.parametrize("title, characteristics", [
    ("Беспроводной погружной блендер «МиксерПро 800»", {"Питание": "220 В"}),
    ("Стационарный блендер «МиксерПро 800»", {"Питание": "220 В"}),
    ("Погружной блендер «МиксерПро 800»; Мощность: 800 Вт", {"Мощность": "800 Вт, только в турборежиме"}),
    ("МиксерПро 900 — погружной блендер", {"Питание": "220 В"}),
    ("Блендер погружной «МиксерПро 900»", {"Питание": "220 В"}),
    ("МиксерПро 800; Мощность: 800 Вт", {"Питание": "220 В"}),
    ("МиксерПро 800; Мощность: 800 Вт", {"Мощность": "800 Вт, только в турборежиме"}),
    ("Блендер погружной «МиксерПро 800»; Мощность: 800 Вт", {"Мощность": "800 Вт, только в турборежиме"}),
    ("МиксерПро 800; Питание: 800 Вт", {"Мощность": "800 Вт", "Питание": "220 В"}),
    ("МиксерПро 800; Гарантия: 24 месяца", {"Гарантия": "24 месяца, только для мотора"}),
    ("МиксерПро 800; Мощность: " + "8" * 40, {"Мощность": "8" * 40}),
])
def test_pipeline_rejects_unverified_title_before_llm_critique(fake_llm, title, characteristics):
    facts = SupplierFacts(product_name=_facts().product_name, characteristics=characteristics)
    bad_draft = CardDraft(title=title, description="")
    fake_llm["scenario"] += [facts, bad_draft, bad_draft]

    result, attempts, verdict, status = asyncio.run(steps.run_pipeline("текст", max_attempts=2))

    assert (attempts, verdict, status) == (2, "rejected", "rejected")
    assert fake_llm["agents"] == ["Extractor", "Generator", "Generator"]
    assert result.title == facts.product_name


@pytest.mark.parametrize("invalid", [
    '{"title":"МиксерПро 900","title":"МиксерПро 800","description":"Черновик"}',
    '{"title":"МиксерПро 800",',
    '{"title":"МиксерПро 800"}',
])
def test_pipeline_rejects_invalid_full_draft_json_before_llm_critique(fake_llm, invalid):
    fake_llm["scenario"] += [_facts(), invalid]

    result, attempts, verdict, status = asyncio.run(steps.run_pipeline("текст", max_attempts=1))

    assert (attempts, verdict, status) == (1, "rejected", "rejected")
    assert fake_llm["agents"] == ["Extractor", "Generator"]
    assert result.title == _facts().product_name


def test_pipeline_retries_an_invalid_title_before_llm_critique(fake_llm):
    title = "МиксерПро 800 — погружной блендер"
    fake_llm["scenario"] += [
        _facts(), CardDraft(title="МиксерПро 900", description="").model_dump_json(),
        ContractCardDraft(title=title, description=""), CritiqueReport(verdict="approve"),
    ]

    result, attempts, verdict, status = asyncio.run(steps.run_pipeline("текст"))

    assert (attempts, verdict, status) == (2, "approved", "done")
    assert fake_llm["agents"] == ["Extractor", "Generator", "Generator", "Critic"]
    assert "Заголовок" in fake_llm["prompts"][2]
    assert result.title == title


def test_pipeline_sends_low_confidence_for_review(fake_llm, monkeypatch):
    monkeypatch.setattr(steps.settings, "card_confidence_threshold", 0.6)
    facts = SupplierFacts(
        product_name="Блендер",
        characteristics={"Мощность": "800 Вт"},
        missing_fields=["Питание", "Гарантия"],
    )
    fake_llm["scenario"] += [facts, CardSelection(), CritiqueReport(verdict="approve")]

    draft, attempts, verdict, status = asyncio.run(steps.run_pipeline("Блендер. Мощность — 800 Вт."))

    assert (attempts, verdict, status) == (1, "approved", "needs_review")
    assert draft.confidence == pytest.approx(1 / 3)
    assert draft.missing_fields == facts.missing_fields


def test_extract_verified_discards_model_facts_missing_from_source(fake_llm):
    fake_llm["scenario"].append(_facts())
    verified = asyncio.run(steps.extract_verified("текст"))

    assert verified.characteristics == {} and verified.evidence == {}
    assert set(verified.missing_fields) == set(_facts().characteristics)
    assert fake_llm["agents"] == ["Extractor"]


def test_extraction_rejects_misattributed_and_changed_values(fake_llm):
    proposed = _facts()
    proposed.characteristics.update({
        "Материал корпуса": "нержавеющая сталь",
        "Мощность": "900 Вт",
        "Срок службы": "5 лет",
    })
    proposed.evidence = {"Материал корпуса": "Материал ножки — нержавеющая сталь"}
    fake_llm["scenario"].append(proposed)

    facts = asyncio.run(steps.extract_verified(SOURCE))

    assert set(facts.missing_fields) == {"Материал корпуса", "Мощность", "Срок службы"}
    assert "Материал корпуса" not in facts.evidence
    assert facts.characteristics["Материал ножки"] == "нержавеющая сталь"


def test_extraction_preserves_conditions_in_source_values(fake_llm):
    proposed = SupplierFacts(
        product_name="Блендер",
        characteristics={"Мощность": "800 Вт", "Гарантия": "24 месяца, только на мотор"},
    )
    fake_llm["scenario"].append(proposed)

    facts = asyncio.run(steps.extract_verified(
        "Блендер. Мощность — 800 Вт, только в турборежиме. Гарантия — 24 месяца, только на мотор."
    ))

    assert facts.characteristics == {
        "Мощность": "800 Вт, только в турборежиме",
        "Гарантия": "24 месяца, только на мотор",
    }


@pytest.mark.parametrize(("source", "label", "value"), [
    ("Блендер. Материал корпуса — нержавеющая сталь?", "Материал корпуса", "нержавеющая сталь"),
    ("Блендер. Мощность — 800 Вт. Мощность — 900 Вт.", "Мощность", "900 Вт"),
    (
        "Блендер. Мощность — 800 Вт в обычном режиме. Мощность — 900 Вт в обычном режиме.",
        "Мощность", "900 Вт в обычном режиме",
    ),
    (
        "Блендер. Гарантия — 24 месяца, срок службы — 5 лет. Это действует только на мотор.",
        "Гарантия", "24 месяца",
    ),
    (
        "Блендер. Гарантия — 24 месяца; срок службы — 5 лет. Это действует только на мотор.",
        "Гарантия", "24 месяца",
    ),
])
def test_extraction_leaves_uncertain_fields_unconfirmed(fake_llm, source, label, value):
    fake_llm["scenario"].append(SupplierFacts(
        product_name="Блендер", characteristics={label: value},
    ))

    facts = asyncio.run(steps.extract_verified(source))

    assert label in facts.missing_fields
    assert label not in facts.characteristics
    assert label not in facts.evidence


def test_extraction_keeps_power_values_with_distinct_modes(fake_llm):
    fake_llm["scenario"].append(SupplierFacts(
        product_name="Блендер", characteristics={"Мощность": "900 Вт"},
    ))

    facts = asyncio.run(steps.extract_verified(
        "Блендер. Мощность — 800 Вт в обычном режиме. Мощность в турборежиме — 900 Вт."
    ))

    assert facts.characteristics["Мощность"] == "800 Вт в обычном режиме; 900 Вт в турборежиме"
    assert facts.evidence["Мощность"] == (
        "Мощность — 800 Вт в обычном режиме.\nМощность в турборежиме — 900 Вт."
    )


@pytest.mark.parametrize("candidate", ["24 месяца", "24 мес., только на мотор"])
def test_extraction_includes_warranty_scope_from_next_sentence(fake_llm, candidate):
    fake_llm["scenario"].append(SupplierFacts(
        product_name="Блендер", characteristics={"Гарантия": candidate},
    ))

    facts = asyncio.run(steps.extract_verified(
        "Блендер. Гарантия — 24 месяца. Это действует только для мотора."
    ))

    assert facts.characteristics["Гарантия"] == "24 месяца, только для мотора"
    assert facts.evidence["Гарантия"] == "Гарантия — 24 месяца. Это действует только для мотора."


def test_bass_facts_are_recovered_when_model_only_finds_power(fake_llm):
    fake_llm["scenario"].append(SupplierFacts(
        product_name="Бас",
        characteristics={"Питание": "две батарейки типа «Крона»"},
        missing_fields=["Количество струн", "Гриф"],
    ))

    facts = asyncio.run(steps.extract_verified(BASS_SOURCE))

    assert facts.product_name == "Мастеровой активный бас"
    assert facts.characteristics == {
        "Количество струн": "5",
        "Гриф": "сквозной",
        "Звукосниматели": "пассивные",
        "Активный предусилитель": "копия Darkglass Tone Capsule",
        "Питание": "две батарейки типа «Крона»",
    }
    assert facts.missing_fields == []
    assert facts.evidence["Количество струн"] == "5 струн"
    assert facts.evidence["Гриф"] == "сквозной гриф."


@pytest.mark.parametrize(("source", "evidence"), [
    ("Мастеровой пятиструнный бас.", "Мастеровой пятиструнный бас"),
    ("Бас, 5 струн.", "5 струн."),
    ("Пятиструнный бас, 5 струн.", "Пятиструнный бас"),
    ("Пятиструнный бас. Количество струн: 5 струн.", "Пятиструнный бас"),
])
def test_bass_string_count_from_source(fake_llm, source, evidence):
    fake_llm["scenario"].append(SupplierFacts(
        product_name="Бас",
        characteristics={"Количество струн": "6"},
        missing_fields=["Количество струн"],
    ))

    facts = asyncio.run(steps.extract_verified(source))

    assert facts.characteristics == {"Количество струн": "5"}
    assert facts.evidence == {"Количество струн": evidence}
    assert facts.missing_fields == []


@pytest.mark.parametrize(("source", "proposed_name"), [
    ("Пятиструнный бас. Количество струн: 4.", "Пятиструнный бас"),
    ("Пятиструнный бас, 4 струны.", "Пятиструнный бас, 4 струны"),
    ("Пятиструнный бас, количество струн: 4.", "Бас"),
    ("Пятиструнный бас?", "Пятиструнный бас"),
    ("Не пятиструнный бас.", "Не пятиструнный бас"),
    ("Не пятиструнный бас. Количество струн: 5.", "Не пятиструнный бас"),
    ("Четырёхструнный или пятиструнный бас.", "Четырёхструнный или пятиструнный бас"),
    ("Четырёхструнный или пятиструнный бас, 5 струн.", "Бас"),
    ("Бас. Количество струн: 4 или 5.", "Бас"),
])
def test_ambiguous_string_count_is_removed_from_entire_card(fake_llm, source, proposed_name):
    fake_llm["scenario"].append(SupplierFacts(
        product_name=proposed_name,
        characteristics={"Количество струн": "5"},
    ))

    facts = asyncio.run(steps.extract_verified(f"{source} Гриф: сквозной."))
    draft = render_card(facts, CardSelection())

    assert facts.missing_fields == ["Количество струн"]
    assert facts.evidence == {"Гриф": "Гриф: сквозной."}
    assert draft.model_dump() == {
        "title": "Бас",
        "description": "Гриф: сквозной",
        "characteristics": {"Гриф": "сквозной"},
        "benefits": ["Гриф: сквозной"],
    }

    draft.title = "Пятиструнный бас"
    report = asyncio.run(steps.critique(facts, draft))

    assert report.verdict == "regenerate"
    assert any("Заголовок расходится" in issue for issue in report.issues)
    assert fake_llm["calls"]["n"] == 1


@pytest.mark.parametrize(("source", "expected"), [
    ("Бас. Пассивные звукосниматели.", "пассивные"),
    ("Бас, 5 струн, пассивные звукосниматели.", "пассивные"),
    ("Бас. Звукосниматели пассивные.", "пассивные"),
    ("Бас. Пассивные звукосниматели?", None),
    ("Бас. Пассивные звукосниматели. Звукосниматели активные.", None),
])
def test_pickup_type_comes_from_confirmed_source(fake_llm, source, expected):
    fake_llm["scenario"].append(SupplierFacts(product_name="Бас"))

    facts = asyncio.run(steps.extract_verified(source))

    value = facts.characteristics.get("Звукосниматели")
    assert (value.casefold() if value else None) == expected
    assert ("Звукосниматели" in facts.evidence) == (expected is not None)


def test_blender_heading_and_model_survive_missing_extractor_fields(fake_llm):
    fake_llm["scenario"].append(SupplierFacts(product_name="МиксерПро 800"))

    facts = asyncio.run(steps.extract_verified(
        "Погружной блендер. Модель — МиксерПро 800. Мощность — 800 Вт. Гарантия — 24 месяца."
    ))

    assert facts.product_name == "Погружной блендер"
    assert facts.characteristics == {"Модель": "МиксерПро 800", "Мощность": "800 Вт", "Гарантия": "24 месяца"}
    assert facts.evidence["Модель"] == "Модель — МиксерПро 800."


def test_bass_list_with_an_unresolved_qualifier_is_not_asserted(fake_llm):
    fake_llm["scenario"].append(SupplierFacts(
        product_name="Бас", characteristics={"Количество струн": "5", "Гриф": "сквозной"},
    ))

    facts = asyncio.run(steps.extract_verified("Бас, 5 струн, сквозной гриф, только для версии Pro."))

    assert facts.characteristics == {}
    assert set(facts.missing_fields) == {"Количество струн", "Гриф"}


def test_generation_renders_confirmed_facts_even_with_unknown_selections(fake_llm):
    fake_llm["scenario"].append('{"description_fact_ids": [3, 99, 3], "benefit_fact_ids": [99]}')

    draft = asyncio.run(steps.generate(_facts()))

    assert draft.description == "Материал ножки: нержавеющая сталь"
    assert "Мощность: 800 Вт" in draft.benefits
    assert draft.characteristics == _facts().characteristics


def test_invalid_fact_selection_uses_confirmed_facts(fake_llm):
    fake_llm["scenario"].append("Вымышленное описание")

    draft = asyncio.run(steps.generate(_facts()))

    assert "Вымышленное" not in draft.description
    assert draft.characteristics == _facts().characteristics


@pytest.mark.parametrize(("changes", "message", "logged_issue"), [
    ({"characteristics": {"Материал корпуса": "нержавеющая сталь"}}, "Материал корпуса",
     "Источник не подтверждает характеристику"),
    ({"characteristics": {"Мощность": "900 Вт"}}, "900 Вт", "Источник не подтверждает характеристику"),
    ({"description": "Корпус изготовлен из нержавеющей стали."}, "Корпус изготовлен",
     "Источник не подтверждает строку описания"),
    ({"benefits": ["Гарантирован долгий срок службы"]}, "Гарантирован долгий срок службы",
     "Источник не подтверждает преимущество"),
    ({"title": "Блендер 900 Вт"}, "Заголовок расходится", "Заголовок расходится с названием, подтверждённым источником."),
])
def test_fabricated_claims_are_rejected_before_llm(fake_llm, changes, message, logged_issue):
    fake_llm["scenario"].append(CritiqueReport(verdict="approve"))
    facts = _facts()
    draft = render_card(facts, CardSelection()).model_copy(update=changes)

    with capture_logs() as logs:
        report = asyncio.run(steps.critique(facts, draft))

    assert report.verdict == "regenerate"
    assert any(message in issue for issue in report.issues)
    assert fake_llm["calls"]["n"] == 0
    assert logs == [{
        "event": "critique_rule_rejected", "issues_count": 1, "issues": [logged_issue], "log_level": "info",
    }]


@pytest.mark.parametrize("title_length", [29, 60, 61])
def test_title_length_is_checked_in_python(fake_llm, title_length):
    fake_llm["scenario"].append(CritiqueReport(verdict="approve"))
    facts = _facts().model_copy(update={"product_name": "А" * title_length})
    draft = render_card(facts, CardSelection()).model_copy(update={"title": facts.product_name})

    with capture_logs() as logs:
        report = asyncio.run(steps.critique(facts, draft))

    if title_length <= 60:
        assert report.verdict == "approve"
        assert fake_llm["calls"]["n"] == 1
    else:
        assert report.verdict == "regenerate"
        assert "61" in report.issues[0]
        assert logs[0]["issues"] == report.issues
        assert fake_llm["calls"]["n"] == 0


def test_pipeline_regenerates_until_max_attempts(fake_llm):
    fake_llm["scenario"] += [
        _facts(),
        CardSelection(), CritiqueReport(verdict="regenerate", issues=["Измени порядок фактов"]),
        CardSelection(), CritiqueReport(verdict="regenerate", issues=["Покажи мощность"]),
        CardSelection(), CritiqueReport(verdict="regenerate", issues=["Покажи материал ножки"]),
    ]
    draft, attempts, verdict, status = asyncio.run(steps.run_pipeline(SOURCE, max_attempts=3))
    assert verdict == "rejected"
    assert status == "rejected"
    assert attempts == 3
    assert draft is not None


def test_run_agent_retries_on_429(monkeypatch):
    """429 → пауза → повтор. 4xx без повтора — см. test_run_agent_no_retry_on_4xx."""
    from openai import APIStatusError

    class FakeResult:
        final_output = "ok"

    err = APIStatusError.__new__(APIStatusError)
    err.status_code = 429

    calls = {"n": 0}
    sleeps: list[float] = []

    class FakeRunner:
        @staticmethod
        async def run(agent, prompt):
            calls["n"] += 1
            if calls["n"] == 1:
                raise err
            return FakeResult()

    async def fake_sleep(sec):
        sleeps.append(sec)

    class FakeAgent:
        name = "test"

    monkeypatch.setattr(llm_client, "setup_llm", lambda: None)
    monkeypatch.setattr(llm_client, "Runner", FakeRunner)
    monkeypatch.setattr(llm_client.asyncio, "sleep", fake_sleep)

    out = asyncio.run(llm_client.run_agent(FakeAgent(), "x"))
    assert out == "ok"
    assert calls["n"] == 2
    assert len(sleeps) == 1


def test_run_agent_no_retry_on_4xx(monkeypatch):
    from openai import APIStatusError

    err = APIStatusError.__new__(APIStatusError)
    err.status_code = 400

    calls = {"n": 0}

    class FakeRunner:
        @staticmethod
        async def run(agent, prompt):
            calls["n"] += 1
            raise err

    class FakeAgent:
        name = "test"

    monkeypatch.setattr(llm_client, "setup_llm", lambda: None)
    monkeypatch.setattr(llm_client, "Runner", FakeRunner)

    with pytest.raises(APIStatusError):
        asyncio.run(llm_client.run_agent(FakeAgent(), "x"))
    assert calls["n"] == 1  # без повторов


def test_retryable_classification():
    assert llm_client._retryable(Exception("x")) is False
    assert llm_client._retryable(ValueError("x")) is False
