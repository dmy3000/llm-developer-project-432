import json

import pytest

from app import eval_cards
from app.schemas.cards import DocumentCard


@pytest.fixture
def example():
    model = {
        "fragment_id": "doc:1", "document_id": "doc", "filename": "blender_passport.pdf", "page": 1,
        "page_kind": "physical", "section": "Данные", "location": {},
    }
    names = ["Название товара", "Мощность"]
    card = DocumentCard.model_validate({
        "schema_version": 3, "title": "Блендер", "description": "Мощность 800 Вт", "benefits": [],
        "characteristics": {"Мощность": "800 вт."},
        "seo": {"title": "Блендер", "description": "Мощность 800 Вт"},
        "sources": [dict(model, field=field, quote=quote) for field, quote in zip(names, ["Блендер", "800 Вт"])],
        "missing_fields": ["Цвет"], "confidence": 1.0,
    })
    case = eval_cards.Case("blender_passport.pdf", "BLD-800", {"Мощность": "800 Вт", "Гарантия": "24 месяца"},
                          ["Цвет"], {"Мощность": {"page": 1, "text_contains": "800 Вт"}}, [], [], False)
    fragments = {"doc:1": dict(model, content="Блендер. Мощность 800 Вт.")}
    return case, card, fragments


def test_normalization_keeps_units_and_qualifiers():
    assert eval_cards.normalize_value(" 800\u00a0вт. ") == "800 вт"
    assert eval_cards.normalize_value("2 190 ₽") == "2190 ₽"
    assert eval_cards.normalize_value("24 месяца только для мотора") != eval_cards.normalize_value("24 месяца")
    assert eval_cards.normalize_value("0,8 кВт") != eval_cards.normalize_value("800 Вт")
    assert not eval_cards.contains_text("12200 Вт", "2200")


def test_scores_include_missing_fields_and_link_to_real_citation(example):
    case, card, fragments = example
    score, missing = eval_cards.score_characteristics(case, card)
    assert score == pytest.approx(2 / 3)
    assert missing == ["Гарантия"]
    assert eval_cards.score_citations(case, card, fragments) == (2 / 3, ["гарантия"])
    fragments["doc:1"]["page"] = 2
    assert eval_cards.score_citations(case, card, fragments)[0] == 0
    assert eval_cards.score_citations(case, None, fragments)[0] == 0


@pytest.mark.asyncio
async def test_judge_gets_only_cited_source_and_returns_structured_verdict(example, monkeypatch):
    _, card, fragments = example
    fragments["doc:2"] = {"content": "Текст вне цитат"}

    async def run(agent, prompt, *, role):
        assert agent.name == "GoldenCardJudge"
        assert role == "judge"
        payload = json.loads(prompt)
        assert payload["fragments"] == {"doc:1": fragments["doc:1"]["content"]}
        assert payload["card"]["title"] == "Блендер"
        return '{"verdict":"supported"}'

    monkeypatch.setattr(eval_cards, "run_agent", run)
    assert (await eval_cards.judge(card, fragments)).verdict == "supported"


@pytest.mark.parametrize(("value", "quote", "article", "expected"), [
    ("2200 Вт", "Мощность, Вт: 2200", "KTL-1700", True),
    ("1800 Вт", "Мощность, Вт: 2200", "KTL-1700", False),
    ("2200 кВт", "Мощность, Вт: 2200", "KTL-1700", False),
    ("2200 Вт", "Пиковая мощность, Вт: 2200", "KTL-1700", False),
    ("2200 Вт", "Мощность, Вт: 2200", "KTL-1000", False),
])
def test_xlsx_citation_must_support_value_field_unit_and_article(value, quote, article, expected):
    content = "Бренд: Тест; Модель: 1.7; Мощность, Вт: 2200; Пиковая мощность, Вт: 2200"
    case = eval_cards.Case("test.xlsx", "KTL-1700", {"Мощность": "2200 Вт"}, [], {}, [], [], False)
    meta = {"fragment_id": "doc:1", "document_id": "doc", "filename": case.filename, "page": 1,
            "page_kind": "logical", "section": "Данные", "location":{"sheet": "Данные", "row": 2}}
    card = DocumentCard.model_validate({
        "schema_version": 3, "title": "Тест 1.7", "description": value, "benefits": [],
        "characteristics": {"Мощность": value},
        "seo": {"title": "Тест 1.7", "description": value},
        "sources": [dict(meta, field="Название товара", quote="Бренд: Тест; Модель: 1.7"),
                    dict(meta, field="Мощность", quote=quote)],
        "missing_fields": [], "confidence": 1.0,
    })
    _, mismatches = eval_cards.score_citations(case, card, {"doc:1": dict(meta, content=content, article=article)})
    assert ("мощность" not in mismatches) == expected


def test_text_evidence_uses_the_quoted_table_header():
    content = "модель: 1.7; материал: сталь/пластик"
    quote = "материал: сталь/пластик"
    location = {"sheet": "Спецификация", "row": 2}
    assert eval_cards.table_support("Материал", "сталь/пластик", quote, content, location) is True
    assert eval_cards.table_support("Материал", "материал", quote, content, location) is False
    assert eval_cards.table_support("Материал", "сталь", quote, content, location) is False
    assert eval_cards.table_support("Материал ножки", "сталь/пластик", quote, content, location) is False


def test_eval_cli_excludes_infrastructure_error_and_writes_judge_error(example, monkeypatch, tmp_path):
    import sys

    import httpx

    case, card, fragments = example
    manual = eval_cards.Case("manual.pdf", None, case.characteristics, [], {}, [], [], False)
    infra = eval_cards.Case("infra.pdf", None, case.characteristics, [], {}, [], [], False)
    unknown = eval_cards.Case("unknown.pdf", None, case.characteristics, [], {}, [], [], False)
    unsafe = eval_cards.Case("unsafe.pdf", None, case.characteristics, [], {}, [], [], False)
    unsafe_card = card.model_copy(update={"description": "proof@example.invalid"})
    cases = [case, manual, infra, unknown, unsafe]
    ids = {case.filename: str(i) for i, case in enumerate(cases, 1)}

    async def load(_api, name, _timeout):
        return {"id": ids[name], "status": "indexed"}

    def fastapi(request):
        if request.url.path == "/jobs/from-documents":
            doc = json.loads(request.content)["document_ids"][0]
            if doc == "3":
                return httpx.Response(503)
            return httpx.Response(202, json={"id": doc, "workflow_id": doc})
        if request.url.path.startswith("/jobs/"):
            doc = request.url.path.rsplit("/", 1)[1]
            return httpx.Response(200, json={
                "status": {"1": "awaiting_approval", "2": "needs_review", "4": "failed",
                           "5": "awaiting_approval"}[doc],
                "result": {"1": card.model_dump(mode="json"), "5": unsafe_card.model_dump(mode="json")}.get(doc),
                "security": {"review_reason": "exclusion_threshold"} if doc == "2" else None,
            })
        return httpx.Response(200)

    real_client = httpx.AsyncClient

    async def invalid_judge(_agent, _prompt, *, role):
        assert role == "judge"
        return "Ответ модели с ошибкой"

    monkeypatch.setattr(eval_cards, "load_cases", lambda _flag: cases)
    monkeypatch.setattr(eval_cards, "load_document", load)
    monkeypatch.setattr(eval_cards, "fragments_for", lambda doc: fragments if doc == "1" else {})
    monkeypatch.setattr(eval_cards, "usage_for", lambda job: [{"calls": 2}] if job == "4" else [])
    monkeypatch.setattr(eval_cards, "run_agent", invalid_judge)
    monkeypatch.setattr(eval_cards.httpx, "AsyncClient", lambda **kwargs:
                        real_client(**kwargs, transport=httpx.MockTransport(fastapi)))
    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["eval", "--output", str(path)])
    with pytest.raises(SystemExit) as error:
        eval_cards.main()
    assert error.value.code == 1
    report = json.loads(path.read_text())
    first_case, manual_case, unavailable, unknown_case, unsafe_case = report["cases"]
    assert first_case["judge"] == "error" and first_case["judge_error"] == "JsonResponseError"
    assert first_case["decision"] == "approve" and first_case["card"] == card.model_dump(mode="json")
    assert manual_case["decision"] == "request-changes" and "card" not in manual_case
    assert manual_case["security"]["review_reason"] == "exclusion_threshold"
    assert unsafe_case["decision"] == "request-changes" and unsafe_case["judge"] == "skipped_pii"
    assert "card" not in unsafe_case and "proof@example.invalid" not in path.read_text()
    assert manual_case["status"] == "needs_review" and manual_case["characteristics"] == 0
    assert unavailable["outcome"] == "infrastructure_error" and "characteristics" not in unavailable
    assert unknown_case["outcome"] == "unclassified_failure" and "characteristics" not in unknown_case
    assert unknown_case["usage"] == [{"calls": 2}]
    assert report["averages"]["characteristics"]["count"] == 3
    assert report["counts"]["judge_errors"] == report["counts"]["infrastructure_errors"] == 1
    assert report["counts"]["unclassified_failures"] == report["counts"]["manual_review"] == 1


@pytest.mark.parametrize("cases,failed", [
    ([{"status": "failed", "outcome": "unclassified_failure", "judge": "no_card"}] * 6, True),
    ([{"status": "failed"}], True),
    ([{"status": "rejected", "expected_scan_rejection": False}], True),
    ([{"status": "failed", "expected_scan_rejection": True}], False),
    ([{"status": "needs_review"}, {"status": "rejected", "expected_scan_rejection": True}], False),
    ([{"status": "awaiting_approval", "judge": "supported"}], False),
])
def test_eval_cli_exit_after_report(monkeypatch, tmp_path, cases, failed):
    import sys

    async def replay(args):
        return {"cases": cases}

    path = tmp_path / "report.json"
    monkeypatch.setattr(eval_cards, "run_eval", replay)
    monkeypatch.setattr(sys, "argv", ["eval", "--output", str(path)])
    if failed:
        with pytest.raises(SystemExit) as exc:
            eval_cards.main()
        assert exc.value.code == 1
    else:
        eval_cards.main()
    assert json.loads(path.read_text())["cases"] == cases
