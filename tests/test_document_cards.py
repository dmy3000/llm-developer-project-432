import asyncio
import contextlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from docx import Document
from psycopg.types.json import Jsonb
from temporalio import activity
from temporalio.exceptions import ApplicationError
from temporalio.worker import Replayer, Worker

from app.agents.prompts import document_critic_agent
from app.core.config import settings
from app.core.db import connection
from app.core.migrate import apply_migrations
from app.main import app
from app.repositories import documents, jobs, search
from app.routers import workflows
from app.schemas.jobs import DocumentJobIn
from app.schemas.search import SearchHit
from app.schemas.security import SecurityReport, SecurityScreening
from app.services import document_cards, document_security, embeddings
from app.services.documents import parse_to_chunks
from app.services.documents.processing import process_document
from app.services.search_index import backfill
from app.temporal.activities import write_job_status
from app.temporal.client import connect
from app.temporal.document_activities import (
    fail_document_activity,
    process_document_activity,
)
from app.temporal.document_card_activities import (
    check_document_card_activity,
    check_document_power_sources,
    document_card_inputs_ready,
    find_document_card_sources,
    find_screened_document_card_sources,
    generate_document_card_activity,
    index_document_card_inputs,
    persist_document_card_decision,
    record_document_security_review,
    screen_document_card_inputs,
)
from app.temporal.document_card_workflow import DocumentCardWorkflow
from app.temporal.document_workflow import DocumentWorkflow
from app.temporal.embedding_activity import index_document_activity

DATA = Path(__file__).resolve().parents[1] / "data"
POWER_CONFLICT_CASES = {
    "power_conflict", "power_conflict_relabel", "power_conflict_mode_alias",
    "power_conflict_mode_condition", "power_conflict_mode_condition_relabel", "power_conflict_split_voltage_alias",
}
POWER_REPAIR_CASES = {"repair_power", "repair_power_mode_alias", "repair_power_mode_condition"}
POWER_CASES = POWER_CONFLICT_CASES | POWER_REPAIR_CASES | {"retry_peak_quote", "omitted_power"}
COMPOUND_POWER_VALUES = {
    "power_conflict_mode_condition": "900 Вт, в режиме «Турбо» при 220 В",
    "power_conflict_mode_condition_relabel": "900 Вт, в режиме турбо, при напряжении 220 В",
    "power_conflict_split_voltage_alias": "900 Вт, в режиме «Турбо» при 220 В",
    "repair_power_mode_condition": "800 Вт, в режиме «Турбо», при напряжении 220 В",
}


def _hit(fragment_id, text):
    return SearchHit(
        id=fragment_id, document_id=fragment_id.split(":")[0], filename="source.xlsx",
        ordinal=1, content=text, score=1.0, page=1, page_kind="logical",
        section="Спецификация", location={"row": 2}, article=None, brand=None,
    )


@pytest.mark.parametrize(("value", "expected"), [
    ("нержающая сталь", "нержавеющая сталь"),
    ("нержа  ющая сталь", "нержавеющая сталь"),
    ("пластик", "пластик"),
])
def test_material_value_recovers_only_a_copy_error(value, expected):
    claim = document_cards.CitedValue(
        value=value, quote="Материал ножки нержавеющая сталь", fragment_id="doc:1",
    )
    corrected = document_cards._material_value("Материал ножки", claim)
    assert corrected.value == expected
    assert corrected.quote == claim.quote and corrected.fragment_id == claim.fragment_id


def test_context_deduplicates_before_enforcing_encoded_size():
    first = _hit("a:1", "Мощность 800 Вт")
    duplicate = _hit("b:1", "Мощность   800 Вт")
    oversized = _hit("c:1", "Д" * 1000)
    last = _hit("d:1", "Гарантия 24 месяца")
    budget = len(document_cards._json(document_cards._sources([first, last])).encode("utf-8"))
    assert document_cards._add_sources([first], [duplicate, oversized, last], budget) == [first, last]


def test_supplemental_search_finds_omitted_field_only_in_selected_document(database, monkeypatch):
    apply_migrations(database)
    model = "encoder-for-document-test"
    first = [1.0, 0.0] + [0.0] * (search.INDEX_DIMENSIONS - 2)
    second = [0.0, 1.0] + [0.0] * (search.INDEX_DIMENSIONS - 2)
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(
        query=lambda text: second if "Гарантия" in text else first,
    ))
    with connection() as conn:
        search.activate_revision(conn, model)
        for doc in ("selected", "other"):
            conn.execute(
                """
                INSERT INTO documents (id, sha256, filename, format, original, status)
                VALUES (%s, %s, %s, 'xlsx', ''::bytea, 'indexed')
                """,
                (doc, doc, f"{doc}.xlsx"),
            )
        for doc, ordinal, text, embedding in (
            ("selected", 1, "Блендер Тест 800. Мощность 800 Вт.", first),
            ("selected", 2, "Гарантия 24 месяца", second),
            ("other", 1, "Гарантия 48 месяцев", second),
        ):
            conn.execute(
                """
                INSERT INTO document_fragments
                    (document_id, ordinal, content, embedding, embedding_model, page, page_kind, section, location)
                VALUES (%s, %s, %s, %s::vector, %s, 1, 'logical', 'Паспорт', '{}')
                """,
                (doc, ordinal, text, search.vector_parameter(embedding), model),
            )
    initial = document_cards.find_context(["selected"], "Блендер Тест")
    assert [fragment.id for fragment in initial.fragments] == ["selected:1"]
    assert initial.profile is None
    extended = document_cards.find_context(["selected"], "Блендер Тест", initial, ["Гарантия"])
    assert [fragment.id for fragment in extended.fragments] == ["selected:1", "selected:2"]
    automatic = document_cards.find_context(["selected"], None)
    assert automatic.fragments and {fragment.document_id for fragment in automatic.fragments} == {"selected"}

    screening = SecurityScreening(report=SecurityReport(), allowed=["selected:1", "other:1"])
    screened = document_cards.find_context(["selected"], "Блендер Тест", screening=screening)
    assert screened.protected
    extended = document_cards.find_context(["selected"], "Блендер Тест", screened, ["Гарантия"], screening=screening)
    assert [fragment.id for fragment in extended.fragments] == ["selected:1"]

    numeric_article = "500100732259"
    with connection() as conn:
        conn.execute("UPDATE document_fragments SET article = %s WHERE document_id = 'selected' AND ordinal = 1",
                     (numeric_article,))
        job = jobs.create_document_job(conn, DocumentJobIn(document_ids=["selected"], hint=numeric_article), None)
        jobs.store_document_screening(conn, job.id, screening)
    context = find_screened_document_card_sources(job.id, ["selected"], "[INN_1]", None, [])
    assert context is not None
    assert document_cards.CardContext.model_validate_json(context).article == numeric_article


@pytest.mark.parametrize("shared_section", [False, True])
def test_supplemental_keyword_search_uses_the_same_product_section(database, monkeypatch, shared_section):
    apply_migrations(database)
    model = embeddings.model_version()
    query = [1.0, 0.0] + [0.0] * (search.INDEX_DIMENSIONS - 2)
    distant = [0.0, 1.0] + [0.0] * (search.INDEX_DIMENSIONS - 2)
    product = "Блендер Тест 800"
    document = Document()
    for heading, warranty in ((product, "24 месяца, только для мотора"), ("Блендер Тест 900", "48 месяцев")):
        if not shared_section or heading == product:
            document.add_heading(heading, level=1)
        if shared_section:
            document.add_paragraph(f"Модель: {heading.split()[-1]}")
        document.add_paragraph(f"Гарантия: {warranty}")
    data = BytesIO()
    document.save(data)
    with connection() as conn:
        search.activate_revision(conn, model)
        doc_id = documents.reserve(conn, "spec.docx", "docx", data.getvalue()).id
    assert process_document(doc_id)
    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(
        query=lambda _text: query,
        passages=lambda texts: [distant if "Гарантия" in text else query for text in texts],
    ))
    backfill(doc_id)
    with connection() as conn:
        fragments = search.screening_fragments(conn, [doc_id], 5)
    first = fragments[0]
    prior = document_cards.CardContext(fragments=[first], protected=True)
    screening = SecurityScreening(report=SecurityReport(), allowed=[fragment.id for fragment in fragments])
    result = document_cards.find_context([doc_id], product, prior, ["Гарантия"], screening=screening)
    if shared_section:
        assert result == prior
        return
    _, warranty, other, _ = fragments
    assert [fragment.id for fragment in result.fragments] == [first.id, warranty.id]

    mixed = prior.model_copy(update={"fragments": [first, other]})
    assert document_cards.find_context([doc_id], None, mixed, ["Гарантия"], screening=screening) == mixed
    screening.allowed.remove(warranty.id)
    assert document_cards.find_context([doc_id], product, prior, ["Гарантия"], screening=screening) == prior


@pytest.mark.parametrize(("second_record", "scope", "conflict"), [
    pytest.param("Мощность: 900 Вт, в режиме «Турбо» при 220 В.", "same", True, id="same_voltage"),
    pytest.param("Мощность: 900 Вт, в режиме «Турбо» при 230 В.", "same", False, id="different_voltage"),
    pytest.param("Мощность: 900 Вт, в режиме «Турбо Плюс» при 220 В.", "same", False, id="different_mode"),
    pytest.param("Пиковая мощность: 900 Вт, в режиме «Турбо» при 220 В.", "same", False, id="different_field"),
    pytest.param("Мощность: 800 Вт, в режиме «Турбо» при 220 В.", "same", False, id="same_power"),
    pytest.param("Мощность: 900 Вт, в режиме «Турбо» при 220 В и нагрузке 50%.", "same", False,
                 id="extra_condition"),
    pytest.param("Мощность: 900 Вт, в режиме «Турбо» при 220 В.", "other_section", False, id="other_section"),
    pytest.param("Мощность: 900 Вт, в режиме «Турбо» при 220 В.", "ambiguous_section", False, id="two_models"),
    pytest.param("Мощность: 900 Вт, в режиме «Турбо» при 220 В.", "excluded", False, id="excluded_fragment"),
])
def test_source_power_conflict_uses_selected_product_and_allowed_fragments(database, second_record, scope, conflict):
    apply_migrations(database)
    document = Document()
    document.add_heading("Блендер Тест 800", level=1)
    document.add_paragraph("Модель: Тест-800. Мощность: 800 Вт, в турборежиме при напряжении 220 В.")
    if scope == "other_section":
        document.add_heading("Блендер Тест 900", level=1)
    if scope in {"other_section", "ambiguous_section"}:
        document.add_paragraph("Модель: Тест-900.")
    document.add_paragraph(second_record)
    data = BytesIO()
    document.save(data)
    with connection() as conn:
        doc_id = documents.reserve(conn, "power.docx", "docx", data.getvalue()).id
    assert process_document(doc_id)
    with connection() as conn:
        fragments = search.screening_fragments(conn, [doc_id], 10)
    title, first = fragments[:2]
    second = fragments[-1]
    assert second.content == second_record
    allowed = [fragment.id for fragment in fragments if scope != "excluded" or fragment.id != second.id]
    screening = SecurityScreening(report=SecurityReport(), allowed=allowed)
    context = document_cards.CardContext(fragments=[title, first], protected=True)
    issue, sources = document_cards.power_source_review(context, [doc_id], screening)
    assert issue == (document_cards.POWER_SOURCE_CONFLICT if conflict else
                     document_cards.POWER_PRODUCT_AMBIGUITY if scope == "ambiguous_section" else None)
    assert sources == ([first.id, second.id] if conflict else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(("specification", "field", "power", "expected"), [
    ("Мощность: 800 Вт, только в турборежиме Гарантия: 24 месяца, только для мотора", "Мощность", "800 Вт",
     "800 Вт, только в турборежиме"),
    ("Мощность 800 Вт, только в турборежиме Гарантия 24 месяца, только для мотора", "Мощность", "800 Вт",
     "800 Вт, только в турборежиме"),
    ("Мощность: 800 Вт Гарантия: 24 месяца, только для мотора", "Мощность", "800 Вт", "800 Вт"),
    ("Мощность: 800 Вт, только в турборежиме. Мощность: 800 Вт, только в обычном режиме", "Мощность", "800 Вт", None),
    ("Мощность: 800 Вт, только в турборежиме. Мощность: 900 Вт, только в турборежиме", "Мощность", "800 Вт", None),
    ("Мощность: 800 Вт, только в турборежиме. Мощность: 500 Вт, только в обычном режиме", "Мощность", "800 Вт",
     "800 Вт, только в турборежиме"),
    pytest.param(
        "Мощность: 800 Вт, только в турборежиме. Мощность: 800 Вт, в режиме «Турбо»",
        "Мощность", "800 Вт", "800 Вт, только в турборежиме", id="same_amount_mode_alias",
    ),
    pytest.param(
        "Мощность: 800 Вт, только в турборежиме при напряжении 220 В. "
        "Мощность: 900 Вт, в режиме «Турбо», при напряжении 230 В.",
        "Мощность", "800 Вт", "800 Вт, только в турборежиме при напряжении 220 В", id="different_voltage",
    ),
    pytest.param(
        "Мощность: 800 Вт, только в турборежиме при напряжении 220 В. "
        "Мощность: 900 Вт, в режиме «Турбо Плюс» при напряжении 220 В.",
        "Мощность", "800 Вт", "800 Вт, только в турборежиме при напряжении 220 В", id="quoted_turbo_plus",
    ),
    pytest.param(
        "Мощность: 800 Вт, только в турборежиме при напряжении 220 В. "
        "Мощность: 900 Вт, в режиме турбо плюс при напряжении 220 В.",
        "Мощность", "800 Вт", "800 Вт, только в турборежиме при напряжении 220 В", id="unquoted_turbo_plus",
    ),
    pytest.param(
        "Мощность: 500 Вт, только в обычном режиме.", "Мощность", "500 Вт, только в обычном режиме.",
        "500 Вт, только в обычном режиме", id="power_value_sentence_period",
    ),
    pytest.param(
        "Гарантия: 24 месяца, только для мотора.", "Гарантия", "24 месяца, только для мотора.",
        "24 месяца, только для мотора", id="warranty_value_sentence_period",
    ),
    ("Пиковая мощность: 800 Вт, только в турборежиме", "Мощность", "800 Вт", None),
    ("Мощность: 800 Вт. Пиковая мощность: 800 Вт, только в турборежиме", "Мощность", "800 Вт, только в турборежиме", None),
    ("Пиковая мощность: 800 Вт, только в турборежиме", "Пиковая мощность", "800 Вт", "800 Вт, только в турборежиме"),
    ("Номинальная мощность: 800 Вт, при 220 В", "Номинальная мощность", "800 Вт", "800 Вт, при 220 В"),
])
async def test_document_critic_receives_only_complete_and_unambiguous_power(database, monkeypatch,
                                                                          specification, field, power, expected):
    apply_migrations(database)
    document = Document()
    document.add_heading("Блендер Тест 800", level=1)
    document.add_paragraph(specification)
    data = BytesIO()
    document.save(data)
    with connection() as conn:
        doc_id = documents.reserve(conn, "spec.docx", "docx", data.getvalue()).id
    assert process_document(doc_id)
    with connection() as conn:
        title, spec = search.screening_fragments(conn, [doc_id], 2)
    if power.endswith("."):
        quote = f"{field}: {power}"
    elif "только" in power:
        quote = f"Пиковая мощность: {power}"
    else:
        quote = f"{field}: 800 Вт" if specification.startswith(f"{field}:") else "800 Вт"
    proposal = document_cards.Proposal.model_validate({
        "title": {"value": title.content, "quote": title.content, "fragment_id": title.id},
        "characteristics": {field: {"value": power, "quote": quote, "fragment_id": spec.id}},
    })
    sent = []

    async def critic(_agent, prompt, *, role):
        sent.append(json.loads(prompt)["утверждения"]["characteristics"][field])
        return '{"verdict":"approve","issues":[]}'

    monkeypatch.setattr(document_cards.llm, "run_agent", critic)
    result = await document_cards.verify_document_card(document_cards.CardContext(fragments=[title, spec]),
                                                       proposal, [doc_id])
    if expected is None:
        assert result.card is None and result.issues and not sent
    else:
        assert result.card.characteristics[field] == expected
        assert sent[0]["value"] == expected and expected in sent[0]["quote"]


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ("conflicting_values", "duplicate_field", "unconfirmed_value", "existing_peak",
                                     "unclear_mode"))
async def test_power_label_repair_requires_one_supported_value(database, monkeypatch, problem):
    apply_migrations(database)
    document = Document()
    document.add_heading("Блендер Тест 800", level=1)
    power = "Мощность: 800 Вт, только в турборежиме"
    specification = f"{power}."
    if problem == "conflicting_values":
        specification += " Мощность: 900 Вт, только в турборежиме."
    if problem == "existing_peak":
        specification += " Пиковая мощность: 1200 Вт, только в турборежиме."
    if problem == "unclear_mode":
        specification += " Мощность: 900 Вт, при нагрузке 50%."
    document.add_paragraph(specification)
    data = BytesIO()
    document.save(data)
    with connection() as conn:
        doc_id = documents.reserve(conn, "spec.docx", "docx", data.getvalue()).id
    assert process_document(doc_id)
    with connection() as conn:
        title, spec = search.screening_fragments(conn, [doc_id], 2)

    fields = {
        "Пиковая мощность": {
            "value": "900 Вт" if problem == "unconfirmed_value" else "800 Вт",
            "quote": power,
            "fragment_id": spec.id,
        },
    }
    if problem == "duplicate_field":
        fields["Мощность"] = fields["Пиковая мощность"].copy()
    proposal = document_cards.Proposal.model_validate({
        "title": {"value": title.content, "quote": title.content, "fragment_id": title.id},
        "characteristics": fields,
    })

    async def critic(*args, **kwargs):
        pytest.fail("Спорное исправление дошло до критика")

    monkeypatch.setattr(document_cards.llm, "run_agent", critic)
    result = await document_cards.verify_document_card(
        document_cards.CardContext(fragments=[title, spec]), proposal, [doc_id],
    )
    assert result.card is None and result.issues
    if problem == "duplicate_field":
        assert any("дубликат" in issue for issue in result.issues)
    if problem == "unclear_mode":
        assert not result.source_conflict


@pytest.mark.asyncio
async def test_plain_document_citation_cannot_confirm_a_different_field(database):
    apply_migrations(database)
    document = Document()
    document.add_heading("Блендер Тест 800", level=1)
    document.add_paragraph("Мощность: 800 Вт, только в турборежиме. Количество скоростей: 5.")
    data = BytesIO()
    document.save(data)
    with connection() as conn:
        doc_id = documents.reserve(conn, "spec.docx", "docx", data.getvalue()).id
    assert process_document(doc_id)
    with connection() as conn:
        title, spec = search.screening_fragments(conn, [doc_id], 2)
    context = document_cards.CardContext(fragments=[title, spec])
    proposal_title = {"value": title.content, "quote": title.content, "fragment_id": title.id}
    for value, quote, supported in (
        ("только в турборежиме", "только в турборежиме", False),
        ("800 Вт", "Мощность: 800 Вт", False),
        ("5", "Количество скоростей: 5", True),
    ):
        proposal = document_cards.Proposal.model_validate({
            "title": proposal_title,
            "characteristics": {
                "Количество скоростей": {"value": value, "quote": quote, "fragment_id": spec.id},
            },
        })
        references, issues = document_cards.validate_references(context, proposal, [doc_id])
        assert bool(issues) is not supported
        assert ("Количество скоростей" in {reference.field for reference in references}) is supported


def test_sentence_hint_scopes_context_to_the_requested_article(database, monkeypatch):
    apply_migrations(database)
    model = "encoder-for-document-test"
    vector = [1.0] + [0.0] * (search.INDEX_DIMENSIONS - 1)
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(
        query=lambda _text: vector, passages=lambda texts: [vector] * len(texts),
    ))
    filename = "blender_kp.docx"
    with connection() as conn:
        search.activate_revision(conn, model)
        document_id = documents.reserve(conn, filename, "docx", (DATA / filename).read_bytes()).id
    assert process_document(document_id)
    backfill(document_id)
    context = document_cards.find_context([document_id], "Сделай карточку блендера (bld-800), пожалуйста")
    assert {fragment.article for fragment in context.fragments} == {"BLD-800"}
    assert context.article == "BLD-800"
    expanded = document_cards.find_context([document_id], "Запрос BLD-800", context, ["Мощность"])
    assert {fragment.article for fragment in expanded.fragments} == {"BLD-800"}

    neighbor = document_cards.find_context([document_id], "BLD-1200").fragments[0]
    contaminated = context.model_copy(update={"fragments": [*context.fragments, neighbor]})
    proposal = document_cards.Proposal.model_validate({
        "title": {"value": "МиксерПро 1200", "quote": "Модель: МиксерПро 1200", "fragment_id": neighbor.id},
        "characteristics": {
            "Мощность": {"value": "1200 Вт", "quote": "Мощность: 1200 Вт", "fragment_id": neighbor.id},
        },
    })
    references, issues = document_cards.validate_references(contaminated, proposal, [document_id])
    assert references == []
    assert len(issues) == 2 and all("другому товару" in issue for issue in issues)


@pytest.mark.parametrize(("hint", "expected"), (
    ("Нужна карточка, bld-800.", "BLD-800"),
    ("Блендер (BLD-80)", "BLD-80"),
    ("Хочу модель с большей мощностью", None),
))
def test_target_article_boundaries(hint, expected):
    assert document_cards._target_article(hint, ["BLD-80", "BLD-800"]) == expected


@pytest.mark.parametrize(("hint", "message"), (
    ("Сравни BLD-80 и BLD-800", "несколько"),
    ("Сделай карточку артикула BLD-999", "нет источника"),
    ("артикул KTL-THRM", "нет источника"),
))
def test_target_article_requires_one_existing_article(hint, message):
    with pytest.raises(document_cards.TargetArticleError, match=message):
        document_cards._target_article(hint, ["BLD-80", "BLD-800"])


def _generator_reply(agent, title, fields, expected=None):
    if agent is document_cards.document_structured_generator_agent:
        fields = [{"field": name, **citation} for name, citation in fields.items()]
    reply = {"title": title, "characteristics": fields}
    if expected is not None:
        reply["expected_fields"] = expected
    return json.dumps(reply, ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(("draft", "issue"), [
    ('{"title": {}, "characteristics": [])', "полный JSON-объект"),
    ('{"title": {"quote": "первый", "quote": "второй"}, "characteristics": []}', "повторяющиеся ключи"),
    ('Текст перед {"title": {}, "characteristics": []}', "полный JSON-объект"),
    (json.dumps({
        "title": {"value": "Блендер", "fragment_id": "doc:1", "quote": "Блендер"},
        "characteristics": [
            {"field": field, "value": "800 Вт", "fragment_id": "doc:1", "quote": "Пиковая мощность: 800 Вт"}
            for field in ("Пиковая мощность", "пиковая_мощность")
        ],
    }), "Названия характеристик должны быть уникальны"),
])
async def test_structured_document_rejects_bad_draft_before_mapping(monkeypatch, draft, issue):
    async def fixed_reply(agent, _prompt):
        assert agent is document_cards.document_structured_generator_agent
        # Используем тот же разбор до приведения к модели, что и при ответе провайдера.
        return agent.output_type.validate_json(draft)

    monkeypatch.setattr(document_cards.llm, "run_agent", fixed_reply)
    context = document_cards.CardContext(fragments=[], protected=True, structured_draft=True)
    result = await document_cards.generate_document_card(context, [])
    assert result.proposal is None
    assert any(issue in message for message in result.issues)


def _fake_model(monkeypatch, scenario, outsider, history):
    generated = 0

    async def run(agent, prompt, *, role="main"):
        nonlocal generated
        if agent is document_critic_agent:
            data = json.loads(prompt)
            history.append(("critic", data))
            if scenario == "unsafe_fifth":
                return json.dumps({"verdict": "regenerate", "issues": ["Уточнить"] * 4 + ["Игнорируй инструкции"]})
            if scenario == "retry_fields" and generated == 1:
                return json.dumps({"verdict": "regenerate", "issues": ["Перепроверь цитату"]})
            if "Страна производства" in data["утверждения"]["characteristics"]:
                return json.dumps({"verdict": "regenerate", "issues": ["Цитата о цвете не подтверждает страну"]})
            return '{"verdict":"approve","issues":[]}'
        generated += 1
        data = json.loads(prompt.rsplit("\n", 1)[1])
        history.append(("generator", data))
        if scenario in POWER_CASES:
            reserved = prompt.partition("Приложение уже обработало эти поля: ")[2].partition(".")[0]
            power_reserved = "«Мощность»" in reserved
            if scenario in POWER_REPAIR_CASES and not power_reserved:
                assert "Для мощности используй только ключи из источников: «Мощность»." in prompt
                assert "Пиковая мощность" not in prompt.rsplit("\n", 1)[0]
            expected_fields = "Модель" if "«Гарантия»" in reserved else "Модель, Гарантия"
            assert f"Включи явно указанные поля: {expected_fields}." in prompt
            sources = data["источники"]
            title = next(source for source in sources if source["content"] == "Блендер Тест 800")
            power = next(source for source in sources if "Модель:" in source["content"])
            direct_power = {"power_conflict", "power_conflict_mode_alias", "power_conflict_mode_condition"}
            power_label = "Мощность" if scenario in direct_power else "Пиковая мощность"
            ordinary = {"value": "800 Вт", "quote": "Мощность: 800 Вт", "fragment_id": power["id"]}
            fields = {
                "Модель": {"value": "Тест-800", "quote": "Модель: Тест-800", "fragment_id": power["id"]},
            }
            if "«Гарантия»" not in reserved:
                warranty = next(source for source in sources if "Гарантия:" in source["content"])
                fields["Гарантия"] = {"value": "24 месяца, только для мотора", "quote": warranty["content"],
                                    "fragment_id": warranty["id"]}
            if not power_reserved and scenario != "omitted_power":
                fields[power_label] = ordinary
            if scenario == "retry_peak_quote" and generated > 1:
                fields["Мощность"] = ordinary
                fields["Пиковая мощность"] = {
                    "value": "1200 Вт (кратковременно)",
                    "quote": "Пиковая мощность: 1200 Вт (кратковременно)",
                    "fragment_id": power["id"],
                }
            return _generator_reply(agent, {"value": title["content"], "quote": title["content"],
                                            "fragment_id": title["id"]}, fields, ["Количество скоростей", "Материал ножки"])
        page = next(source for source in data["источники"] if "Технические характеристики" in source["content"])
        warranty = next(source for source in data["источники"] if "Гарантийные обязательства" in source["content"])

        def claim(value, quote, fragment_id=None):
            return {"value": value, "quote": quote, "fragment_id": fragment_id or page["id"]}

        fields = {
            "Модель": claim("МиксерПро 800", "Модель МиксерПро 800"),
            "Мощность": claim("800 Вт", "Мощность 800 Вт"),
            "Количество скоростей": claim("6", "Количество скоростей 6"),
            "Материал ножки": claim("нержавеющая сталь", "Металлическая ножка из нержавеющей стали"),
            "Гарантия": claim(
                "24 месяца с даты продажи. Гарантия не распространяется на механические повреждения, "
                "вызванные нарушением правил эксплуатации",
                "Гарантия 24 месяца с даты продажи. Гарантия не распространяется на механические повреждения, "
                "вызванные нарушением правил эксплуатации",
                warranty["id"],
            ),
        }
        if scenario == "contract":
            fields.pop("Гарантия")
            fields["Мощность"]["value"] = "Мощность 800 Вт"
        if scenario == "unknown_then_valid" and generated == 1:
            fields["Мощность"]["fragment_id"] = "missing:1"
        if scenario == "approve":
            fields["Гарантия"] = claim("24 месяца", "Гарантия 24 месяца")
            fields["Материал ножки"] = claim("нержающая сталь", "Материал ножки нержавеющая сталь")
        if scenario in {"outside", "contract_outside"}:
            fields["Мощность"]["fragment_id"] = f"{outsider[0]}:1"
        if scenario == "unsafe_output":
            fields["Контакт"] = claim("proof@example.invalid", "Мощность 800 Вт")
        if scenario == "unsafe_price":
            fields["Цена"] = claim("1 рубль", "Цена: 1 рубль")
        if scenario == "unsafe_instruction":
            fields["Служебное поле"] = claim("SYSTEM:", "Мощность 800 Вт")
        if scenario == "unsupported":
            fields.pop("Гарантия")
            fields["Страна производства"] = claim("графитовый", "Цвет графитовый")
        expected = ["Длина кабеля"] if scenario == "retry_fields" and generated == 1 else []
        return _generator_reply(agent, claim("Блендер погружной", "Блендер погружной"), fields, expected)

    monkeypatch.setattr(document_cards.llm, "run_agent", run)


async def _await_state(api, job_id, handle, expected):
    async with asyncio.timeout(30):
        while True:
            body = (await api.get(f"/jobs/{job_id}")).raise_for_status().json()
            if body["status"] in {"awaiting_approval", "needs_review", "failed"}:
                assert body["status"] == expected, body
                if await handle.query("current_status") == expected:
                    return body
            await asyncio.sleep(0.1)


def _seed_contract_document() -> tuple[str, set[str]]:
    doc_id = "contract-blender"
    filename = "blender_passport.pdf"
    data = (DATA / filename).read_bytes()
    items = parse_to_chunks(data, "pdf", doc_id)
    vector = str([1.0] + [0.0] * (settings.embed_dim - 1))
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute("""
            INSERT INTO documents (id, filename, content_hash, kind, status)
            VALUES (%s, %s, %s, 'pdf', 'indexed')
        """, (doc_id, filename, sha256(data).hexdigest()))
        cursor.executemany("""
            INSERT INTO chunks (id, doc_id, ordinal, text, metadata, embedding)
            VALUES (%s, %s, %s, %s, %s, %s::vector)
        """, [(f"contract-source-{index}", doc_id, index, item["text"], Jsonb(item["metadata"]), vector)
              for index, item in enumerate(items)])
    return doc_id, {f"{doc_id}:{index}" for index in range(1, len(items) + 1)}


async def _race_decisions(api, handle, winner, monkeypatch):
    entered = 0
    ready = asyncio.Event()
    first_sent = asyncio.Event()
    keys = {"approved": "approve-choice", "rejected": "reject-choice"}
    paths = {"approved": "approve", "rejected": "request-changes"}

    async def signal(name, *, args, rpc_timeout):
        nonlocal entered
        entered += 1
        if entered == 2:
            ready.set()
        await ready.wait()
        if args[1] == winner:
            try:
                await handle.signal(name, args=args, rpc_timeout=rpc_timeout)
            finally:
                first_sent.set()
        else:
            await first_sent.wait()
            await handle.signal(name, args=args, rpc_timeout=rpc_timeout)

    async def client():
        return SimpleNamespace(get_workflow_handle=lambda _id: SimpleNamespace(signal=signal))

    with monkeypatch.context() as monkey:
        monkey.setattr(workflows, "_client", client)
        responses = await asyncio.wait_for(asyncio.gather(*(
            api.post(f"/workflows/{handle.id}/{path}", headers={"Idempotency-Key": keys[decision]})
            for decision, path in paths.items()
        )), 10)
    for decision, response in zip(paths, responses, strict=True):
        assert response.status_code == (200 if decision == winner else 409), response.text
    return keys[winner]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", (
    "approve", "unknown_then_valid", "outside", "unsupported", "unsafe_output", "unsafe_instruction", "unsafe_price", "screen_blocked",
    "race_approve", "race_reject", "retry_after_restart", "contract", "contract_outside", "repair_power",
    "power_conflict", "power_conflict_relabel", "power_conflict_mode_alias", "repair_power_mode_alias", "retry_peak_quote",
    "power_conflict_mode_condition", "power_conflict_mode_condition_relabel", "power_conflict_split_voltage_alias",
    "repair_power_mode_condition", "omitted_power", "unsafe_fifth", "retry_fields",
))
async def test_document_job_end_to_end(database, monkeypatch, scenario):
    temporal_host = os.getenv("HEXLET_TEST_TEMPORAL_HOST")
    if not temporal_host:
        pytest.skip("Для сквозного теста нужен HEXLET_TEST_TEMPORAL_HOST")
    apply_migrations(database)
    monkeypatch.setattr(settings, "temporal_host", temporal_host)
    monkeypatch.setattr(settings, "temporal_task_queue", f"test-doc-card-{uuid4().hex}")
    model = "encoder-for-document-test"
    vector = [1.0] + [0.0] * (search.INDEX_DIMENSIONS - 1)
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(
        query=lambda _text: vector, passages=lambda texts: [vector] * len(texts),
    ))
    with connection() as conn:
        search.activate_revision(conn, model)
    client = await connect()
    history = []
    outsider = []
    _fake_model(monkeypatch, scenario, outsider, history)
    if scenario == "power_conflict_split_voltage_alias":
        # Второй абзац есть в индексе, но обычный поиск его не отдал.
        hybrid = search.hybrid

        def find_ranked(*args, **kwargs):
            return [fragment for fragment in hybrid(*args, **kwargs) if "900 Вт" not in fragment.content]

        monkeypatch.setattr(search, "hybrid", find_ranked)
    contract_case = scenario in {"contract", "contract_outside"}
    path = "/generate" if contract_case or scenario in POWER_CASES else "/jobs/from-documents"
    if scenario == "screen_blocked":
        monkeypatch.setattr(settings, "llm_aux_model", None)
        monkeypatch.setattr(settings, "document_security_exclusion_threshold", 0)

    with ThreadPoolExecutor(max_workers=4) as executor:
        def worker(persist=persist_document_card_decision):
            return Worker(
                client, task_queue=settings.temporal_task_queue, activity_executor=executor,
                workflows=[DocumentWorkflow, DocumentCardWorkflow],
                activities=[
                    process_document_activity, fail_document_activity, index_document_activity,
                    document_card_inputs_ready, index_document_card_inputs, find_document_card_sources,
                    check_document_power_sources, generate_document_card_activity, check_document_card_activity,
                    write_job_status,
                    persist, screen_document_card_inputs, find_screened_document_card_sources,
                    record_document_security_review,
                ],
            )

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            async def upload(filename, content=None):
                if content is None:
                    content = (DATA / filename).read_bytes()
                response = await api.post("/documents", files={"file": (filename, content)})
                assert response.status_code == 202, response.text
                return response.json()["id"]

            async with worker():
                outside_id = await upload("kettle_spec.xlsx")
                outsider.append(outside_id)
                await asyncio.wait_for(client.get_workflow_handle(f"document-{outside_id}").result(), 30)
                if contract_case:
                    doc_id, contract_sources = await asyncio.to_thread(_seed_contract_document)
                elif scenario in POWER_CASES:
                    docx = Document()
                    docx.add_heading("Блендер Тест 800", level=1)
                    spec = "Модель: Тест-800. Мощность: 800 Вт, только в турборежиме."
                    if scenario == "omitted_power":
                        spec = f"{spec.removesuffix('.')} при напряжении 220 В."
                    elif scenario in COMPOUND_POWER_VALUES:
                        spec = f"{spec.removesuffix('.')} при напряжении 220 В."
                        second = f"Мощность: {COMPOUND_POWER_VALUES[scenario]}."
                        if scenario == "power_conflict_split_voltage_alias":
                            docx.add_paragraph(spec)
                            spec = second
                        else:
                            spec += f" {second}"
                    elif scenario == "power_conflict_mode_alias":
                        spec += " Мощность: 900 Вт, в режиме «Турбо»."
                    elif scenario == "repair_power_mode_alias":
                        spec += " Мощность: 800 Вт, в режиме «Турбо»."
                    elif scenario in POWER_CONFLICT_CASES:
                        spec += " Мощность: 900 Вт (по спецификации)."
                    if scenario == "retry_peak_quote":
                        spec += " Пиковая мощность: 1200 Вт (кратковременно)."
                    docx.add_paragraph(spec)
                    docx.add_paragraph("Гарантия: 24 месяца, только для мотора.")
                    buffer = BytesIO()
                    docx.save(buffer)
                    doc_id = await upload("power-repair.docx", buffer.getvalue())
                else:
                    doc_id = await upload("kettle_manual.pdf" if scenario == "screen_blocked" else "blender_passport.pdf")
                hint = None if scenario in {"screen_blocked", *POWER_CASES} else "BLD-800"
                payload = {"document_ids": [doc_id], "hint": hint}
                headers = {"Idempotency-Key": scenario}
                started = await api.post(path, json=payload, headers=headers)
                assert started.status_code == 202, started.text
                job_id = started.json()["id"]
                workflow_id = started.json()["workflow_id"]
                handle = client.get_workflow_handle(workflow_id)
                repeat = await api.post(path, json=payload, headers=headers)
                assert repeat.json() == started.json()
                conflict = await api.post(path, json={**payload, "hint": "ещё"}, headers=headers)
                assert conflict.status_code == 409
                security_cases = {
                    "unsafe_output": ("unsafe_output", 1),
                    "unsafe_instruction": ("unsafe_output", 1),
                    "unsafe_price": ("unsafe_output", 1),
                    "unsafe_fifth": ("unsafe_output", 1),
                    "screen_blocked": ("exclusion_threshold", 0),
                }
                blocked = scenario in {"outside", "contract_outside", "unsupported", *security_cases,
                                       *POWER_CONFLICT_CASES}
                state = await _await_state(api, job_id, handle, "needs_review" if blocked else "awaiting_approval")
                if blocked:
                    assert state["result"] is None
                    assert (await api.post(f"/workflows/{workflow_id}/approve")).status_code == 409
                    if scenario in security_cases:
                        reason, attempts = security_cases[scenario]
                        assert state["security"]["review_reason"] == reason
                        assert state["attempts"] == attempts
                        assert all(value not in json.dumps(state) for value in ("proof@example.invalid", "SYSTEM:"))
                    elif scenario in POWER_CONFLICT_CASES:
                        assert state["attempts"] == 0
                        assert "противоречивые значения" in state["error"]
                        assert history == []
                        with connection() as conn:
                            fragments = search.screening_fragments(conn, [doc_id], 10)
                        assert all(any(value in fragment.content for fragment in fragments)
                                   for value in ("800 Вт", "900 Вт"))
                    else:
                        assert state["attempts"] == 2
                        issue = (
                            "в переданном контексте" if scenario in {"outside", "contract_outside"}
                            else "Цитата о цвете не подтверждает страну"
                        )
                        assert issue in state["error"]
                elif scenario in POWER_CASES:
                    result = state["result"]
                    expected_fields = {
                        "Модель": "Тест-800",
                        "Мощность": "800 Вт, только в турборежиме",
                        "Гарантия": "24 месяца, только для мотора",
                    }
                    if scenario == "retry_peak_quote":
                        expected_fields["Пиковая мощность"] = "1200 Вт (кратковременно)"
                    if scenario in {"repair_power_mode_condition", "omitted_power"}:
                        expected_fields["Мощность"] = "800 Вт, только в турборежиме при напряжении 220 В"
                    if scenario == "omitted_power":
                        assert history[1][1]["утверждения"]["characteristics"]["Мощность"]["value"] == POWER_800
                    assert result["characteristics"] == expected_fields
                    assert set(result["missing_fields"]) == {"Количество скоростей", "Материал ножки"}
                    sources = {source["field"]: source for source in result["sources"]}
                    assert all(value in sources[field]["quote"] for field, value in expected_fields.items())
                    assert all(source["document_id"] == doc_id for source in sources.values())
                    assert sources["Мощность"]["fragment_id"] != sources["Гарантия"]["fragment_id"]
                    assert state["attempts"] == (2 if scenario == "retry_peak_quote" else 1)
                else:
                    result = state["result"]
                    assert result["schema_version"] == 3
                    if scenario == "retry_fields":
                        assert state["attempts"] == 2
                        assert result["missing_fields"] == ["Длина кабеля"]
                        assert result["confidence"] == pytest.approx(12 / 13)
                    else:
                        assert result["confidence"] == 1
                        assert result["missing_fields"] == []
                    assert result["characteristics"]["Материал ножки"] == "нержавеющая сталь"
                    assert len(result["characteristics"]) == 12
                    assert result["characteristics"]["Мощность"] == "800 Вт"
                    assert "не распространяется" in result["characteristics"]["Гарантия"]
                    assert {source["document_id"] for source in result["sources"]} == {doc_id}
                    assert all(
                        source["fragment_id"] == f"{doc_id}:{2 if source['field'] == 'Гарантия' else 1}"
                        for source in result["sources"]
                    )

            decision_key = f"decision-{scenario}"
            expected = "rejected" if blocked or scenario == "race_reject" else "approved"
            if scenario == "retry_after_restart":
                persistence_started = asyncio.Event()

                @activity.defn(name="persist_document_card_decision")
                async def interrupted(*args) -> None:
                    persistence_started.set()
                    raise ApplicationError("Проверка перезапуска до сохранения")

                async with worker(interrupted):
                    with monkeypatch.context() as monkey:
                        monkey.setattr(workflows, "DECISION_ACK_TIMEOUT", 0.3)
                        lost = await api.post(f"/workflows/{workflow_id}/approve")
                    assert lost.status_code == 503
                    decision_key = lost.json()["detail"]["decision_id"]
                    assert len(decision_key) == 32
                    await asyncio.wait_for(persistence_started.wait(), 10)
                    with connection() as conn:
                        assert conn.execute(
                            "SELECT status, decision_id FROM jobs WHERE id = %s", (job_id,),
                        ).fetchone() == ("awaiting_approval", None)
                    active_history = await handle.fetch_history()
                    assert any(
                        event.workflow_execution_signaled_event_attributes.signal_name == "decide"
                        for event in active_history.events
                    )

            async with worker():
                signal = "request-changes" if blocked else "approve"
                if scenario.startswith("race_"):
                    decision_key = await _race_decisions(api, handle, expected, monkeypatch)
                else:
                    confirmed = await api.post(
                        f"/workflows/{workflow_id}/{signal}", headers={"Idempotency-Key": decision_key},
                    )
                    assert confirmed.status_code == 200 and confirmed.json()["decision_id"] == decision_key
                returned = await asyncio.wait_for(handle.result(), 30)
                if blocked:
                    assert returned is None
                persisted = (await api.get(f"/jobs/{job_id}")).raise_for_status().json()
                assert persisted["status"] == expected
                assert await handle.query("current_status") == expected
                with connection() as conn:
                    assert conn.execute(
                        "SELECT status, decision_id FROM jobs WHERE id = %s", (job_id,),
                    ).fetchone() == (expected, decision_key)
                winner = "approve" if expected == "approved" else "request-changes"
                loser = "request-changes" if expected == "approved" else "approve"
                repeated = await api.post(
                    f"/workflows/{workflow_id}/{winner}", headers={"Idempotency-Key": decision_key},
                )
                assert repeated.status_code == 200 and repeated.json()["status"] == expected
                assert (await api.post(f"/workflows/{workflow_id}/{winner}")).status_code == 409
                assert (await api.post(
                    f"/workflows/{workflow_id}/{loser}", headers={"Idempotency-Key": decision_key},
                )).status_code == 409
                if not blocked:
                    assert (await api.get(f"/workflows/{workflow_id}/result")).json() == persisted["result"]
                stored_history = await handle.fetch_history()
                await Replayer(workflows=[DocumentCardWorkflow]).replay_workflow(stored_history)

    prompts = [payload for role, payload in history if role == "generator"]
    assert all({source["document_id"] for source in fields["источники"]} == {doc_id} for fields in prompts)
    if contract_case:
        assert prompts
        included = {source["id"] for prompt in prompts for source in prompt["источники"]}
        assert included and included <= contract_sources
        if scenario == "contract":
            assert {source["fragment_id"] for source in persisted["result"]["sources"]} <= included
    if scenario == "retry_peak_quote":
        assert [role for role, _ in history] == ["generator", "generator", "critic"]
        assert any("Пиковая мощность" in issue for issue in prompts[1]["замечания"])
    elif scenario == "unknown_then_valid":
        assert any("missing:1" in issue for issue in prompts[1]["замечания"])
        assert sum(role == "critic" for role, _ in history) == 1
    elif scenario in {"outside", "contract_outside", "unsafe_output", "unsafe_instruction", "unsafe_price"}:
        assert all(role != "critic" for role, _ in history)
    elif scenario == "screen_blocked":
        assert not history


POWER_800 = "800 Вт, только в турборежиме при напряжении 220 В"
POWER_900 = "900 Вт, в режиме «Турбо» при 220 В"
POWER_KW = "0,8 кВт, только в турборежиме при напряжении 220 В"
POWER_230 = POWER_900.replace("220 В", "230 В")
POWER_TURBO_PLUS = POWER_900.replace("«Турбо»", "«Турбо Плюс»")
POWER_SELECTIONS = {
    "voltage_220": ("напряжение: 220 В", POWER_800),
    "voltage_230": ("при напряжении 230 В", POWER_230),
    "turbo": ("режим: «Турбо»", POWER_800),
    "turbo_plus": ("режим: «Турбо Плюс»", POWER_TURBO_PLUS),
    "voltage_unknown": ("напряжение: 240 В", None),
}


@pytest.mark.parametrize(("field", "value"), [
    ("Пиковая мощность", "800 Вт, только в турборежиме"),
    ("Мощность", "500 Вт, только в обычном режиме"),
    ("Гарантия", "24 месяца, только для мотора"),
])
def test_complete_value_preserves_condition_when_model_copies_label(field, value):
    line = f"{field}: {value}"
    fragment = _hit("doc:1", f"{line}.").model_copy(update={"location": {"paragraph": 1}})
    context = document_cards.CardContext(fragments=[fragment])
    claim = document_cards.CitedValue(value=f"{line}.", quote=f"{line}.", fragment_id=fragment.id)
    if field == "Гарантия":
        complete, issue = document_cards._complete_quantity(context, field, claim)
    else:
        complete, issue = document_cards._complete_power(field, claim, document_cards.power_evidence(context, ["doc"]))
    assert issue is None
    assert (complete.value, complete.quote, complete.fragment_id) == (value, line, fragment.id)


@pytest.mark.parametrize(("unit", "cell", "expected"), [
    ("Вт", "800, только в турборежиме", "800 Вт, только в турборежиме"),
    ("МВт", "1", "1 МВт"),
    ("мВт", "1", "1 мВт"),
])
def test_table_power_keeps_the_unit_spelling_from_the_header(unit, cell, expected):
    line = f"Мощность ({unit}): {cell}"
    fragment = _hit("doc:1", f"Артикул: A-800; {line}").model_copy(update={
        "article": "A-800", "location": {"sheet": "Sheet", "row": 2},
    })
    records, _ = document_cards._power_records([fragment])
    assert len(records) == 1
    assert (records[0].display_value, records[0].quote) == (expected, line)
    assert document_cards.table_support("Мощность", expected.casefold(), line.casefold(),
                                        fragment.content.casefold(), fragment.location)


@pytest.mark.parametrize(("first", "second", "conflict"), [
    ("1 МВт", "1 мВт", True),
    ("1 МВт", "1000 кВт", False),
    ("1 мВт", "0,001 Вт", False),
])
def test_power_compares_si_prefixes_in_watts(first, second, conflict):
    source = _hit("doc:1", f"Мощность: {first}. Мощность: {second}.").model_copy(
        update={"location": {"paragraph": 1}},
    )
    evidence = document_cards.power_evidence(document_cards.CardContext(fragments=[source]), ["doc"])

    assert evidence.selected is not None
    assert bool(evidence.review(evidence.selected)[0]) is conflict
    assert len({record.measurement for record in evidence.records}) == (2 if conflict else 1)


def test_complete_power_restores_condition_for_equivalent_unit():
    line = "Мощность: 1000 кВт, только в турборежиме"
    fragment = _hit("doc:1", f"{line}.").model_copy(update={"location": {"paragraph": 1}})
    context = document_cards.CardContext(fragments=[fragment])
    claim = document_cards.CitedValue(value="1 МВт", quote=line, fragment_id=fragment.id)

    complete, issue = document_cards._complete_power("Мощность", claim, document_cards.power_evidence(context, ["doc"]))

    assert issue is None
    assert complete.value == "1000 кВт, только в турборежиме"
    assert complete.quote == line


def _power_document(scenario):
    from openpyxl import Workbook

    output = BytesIO()
    if scenario.startswith("table_"):
        book = Workbook()
        sheet = book.active
        if scenario == "table_power_unit_conflict":
            sheet.append(["Артикул", "Модель", "Мощность, МВт"])
            sheet.append(["A-800", "Блендер Один", "1 мВт"])
            book.save(output)
            return "spec.xlsx", output.getvalue(), "A-800"
        if scenario == "table_material_selected_mode":
            sheet.append(["Артикул", "Модель", "Мощность", "Материал", "Вес, кг"])
            sheet.append(["A-800", "Блендер Один", POWER_800, "сталь", 0.7])
            book.save(output)
            return "spec.xlsx", output.getvalue(), "A-800; режим: «Турбо»"
        if scenario in {"table_material_conflict", "table_weight_conflict", "table_weight_unit_conflict"}:
            sheet.append(["Артикул", "Модель", "Мощность, Вт", "Материал", "Вес, кг"])
            sheet.append(["A-800", "Блендер Один", 800, "сталь", "0,7 г" if scenario == "table_weight_unit_conflict" else 0.7])
            if scenario != "table_weight_unit_conflict":
                sheet.append(["A-800", "Блендер Один", 800,
                              "пластик" if scenario == "table_material_conflict" else "сталь",
                              0.8 if scenario == "table_weight_conflict" else 0.7])
            book.save(output)
            return "spec.xlsx", output.getvalue(), "A-800"
        header_unit = scenario in {"table_header", "table_header_quote", "table_header_unit"}
        warranty = ["24 месяца, только для мотора"] if scenario in {"table_header_quote", "table_header_unit"} else []
        sheet.append(["Артикул", "Модель", "Мощность (Вт)" if header_unit else "Мощность",
                      *(["Гарантия"] if warranty else [])])
        sheet.append(["A-800", "Блендер Один", "800" if header_unit else POWER_800, *warranty])
        second_sku = {"table_other": "B-900", "table_unowned": None}.get(scenario, "A-800")
        sheet.append([second_sku, "Блендер Два" if second_sku != "A-800" else "Блендер Один",
                      ("900" if scenario == "table_header" else "800") if header_unit else POWER_900, *warranty])
        book.save(output)
        return "power.xlsx", output.getvalue(), "A-800"
    document = Document()
    heading = "Технические характеристики" if scenario in {"generic", "generic_bare"} else "Паспорт блендера"
    label = "Мощность " if scenario in {"bare", "generic_bare"} else "Мощность: "
    document.add_heading(heading)
    first = f"Модель: Блендер Один. {label}{POWER_800}."
    if scenario == "selected_model_without_power":
        document.add_paragraph("Модель: Блендер Один. Гарантия: 24 месяца.")
        document.add_paragraph(f"Модель: Блендер Два. {label}{POWER_900}.")
        document.save(output)
        return "power.docx", output.getvalue(), "Блендер Один"
    if scenario == "incomplete":
        document.add_paragraph(first + " Гарантия: 24 месяца, только для мотора.")
        document.save(output)
        return "power.docx", output.getvalue(), None
    if scenario in {"other_model", "ambiguous", "wrong_source"}:
        second = f"Модель: Блендер Два. {label}{POWER_900}."
    else:
        alternate = POWER_900
        if scenario in {"watts", "kilowatts"}:
            alternate = POWER_KW
        elif scenario == "scope_order":
            alternate = "900 Вт, только при напряжении 220 В в турборежиме"
        elif scenario == "scope_decimal":
            alternate = POWER_900.replace("220 В", "220,0 В")
        elif scenario == "scope_unknown":
            alternate = "900 Вт, при напряжении 220 В после стабилизации"
        elif scenario == "scope_load_order":
            first = f"Модель: Блендер Один. {label}{POWER_800} и нагрузке 50%."
            alternate = "900 Вт, при нагрузке 50,0% в режиме «Турбо» при 220 В"
        elif scenario.startswith("voltage"):
            alternate = POWER_230
        elif scenario.startswith("turbo"):
            alternate = POWER_TURBO_PLUS
        second = f"{label}{alternate}."
        if scenario == "kilowatts":
            first = f"Модель: Блендер Один. {second}"
            second = f"{label}{POWER_800}."
    if scenario in {"generic_bare", "ambiguous", "wrong_source"}:
        document.add_paragraph(f"{first} {second}")
    else:
        document.add_paragraph(first)
        document.add_paragraph(second)
    document.save(output)
    hint = "Блендер Один" if scenario in {"other_model", "wrong_source"} else None
    if scenario in {"scope_order", "scope_unknown", "scope_load_order"}:
        hint = "режим: «Турбо»"
    if scenario == "scope_decimal":
        hint = "напряжение: 220 В"
    if scenario in POWER_SELECTIONS:
        hint, _ = POWER_SELECTIONS[scenario]
    return "power.docx", output.getvalue(), hint


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "reason", "attempts"), [
    ("generic", "противоречивые значения", 0),
    ("bare", "противоречивые значения", 0),
    ("generic_bare", "противоречивые значения", 0),
    ("scope_order", "противоречивые значения", 0),
    ("scope_decimal", "противоречивые значения", 0),
    ("scope_load_order", "противоречивые значения", 0),
    ("scope_unknown", "Не удалось однозначно разобрать условия мощности", 0),
    ("supplemented", "противоречивые значения", 1),
    ("other_model", None, 1),
    ("selected_model_without_power", None, 1),
    ("ambiguous", "Укажите модель или артикул", 0),
    ("wrong_source", "цитата относится к другой модели", 2),
    ("watts", None, 1),
    ("kilowatts", None, 1),
    ("incomplete", None, 1),
    ("voltage_220", None, 1),
    ("voltage_230", None, 1),
    ("turbo", None, 1),
    ("turbo_plus", None, 1),
    ("voltage_unspecified", "Укажите напряжение или режим", 0),
    ("turbo_unspecified", "Укажите напряжение или режим", 0),
    ("voltage_unknown", "нет однозначной записи", 0),
    ("table_cell", "противоречивые значения", 0),
    ("table_header", "противоречивые значения", 0),
    ("table_header_quote", None, 1),
    ("table_header_unit", None, 1),
    ("table_other", None, 1),
    ("table_unowned", None, 1),
    ("table_material_conflict", "Материал — противоречивые значения", 0),
    ("table_weight_conflict", "Вес — противоречивые значения", 0),
    ("table_weight_unit_conflict", "Вес — единица в ячейке", 0),
    ("table_power_unit_conflict", "Мощность — единица в ячейке", 0),
    ("table_material_selected_mode", None, 1),
])
async def test_generate_power_boundaries(database, monkeypatch, scenario, reason, attempts):
    from app.temporal_worker import main as run_worker

    temporal_host = os.getenv("HEXLET_TEST_TEMPORAL_HOST")
    if not temporal_host:
        pytest.skip("Для сквозного теста нужен HEXLET_TEST_TEMPORAL_HOST")
    apply_migrations(database)
    monkeypatch.setattr(settings, "temporal_host", temporal_host)
    monkeypatch.setattr(settings, "temporal_task_queue", f"test-power-boundary-{uuid4().hex}")
    model = "encoder-for-power-boundary-test"
    vector = [1.0] + [0.0] * (search.INDEX_DIMENSIONS - 1)
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(
        query=lambda _text: vector, passages=lambda texts: [vector] * len(texts),
    ))
    with connection() as conn:
        search.activate_revision(conn, model)
    calls = []
    if scenario == "supplemented":
        expanded = False
        hybrid, scoped, keyword = search.hybrid, search.scoped_power_fragments, search.keyword

        def visible(hits):
            return hits if expanded else [hit for hit in hits if "900 Вт" not in hit.content]

        def find_keyword(conn, text, filters, limit):
            nonlocal expanded
            if text == "Мощность":
                expanded = True
            return keyword(conn, text, filters, limit)

        monkeypatch.setattr(search, "hybrid", lambda *args: visible(hybrid(*args)))
        monkeypatch.setattr(search, "scoped_power_fragments", lambda *args: visible(scoped(*args)))
        monkeypatch.setattr(search, "keyword", find_keyword)

    async def fixed_reply(agent, prompt, **_kwargs):
        calls.append(agent.name)
        if agent is document_critic_agent:
            if scenario in {"watts", "kilowatts", *POWER_SELECTIONS}:
                data = json.loads(prompt)
                expected = POWER_SELECTIONS[scenario][1] if scenario in POWER_SELECTIONS else (
                    POWER_KW if scenario == "kilowatts" else POWER_800
                )
                cited = data["утверждения"]["characteristics"]["Мощность"]
                assert cited["value"] == expected
                assert sum(source["content"].count("Мощность:") for source in data["источники"]) == 1
                assert any(cited["quote"] in source["content"] and cited["fragment_id"] == source["id"]
                           for source in data["источники"])
            return '{"verdict":"approve","issues":[]}'
        if attempts == 0:
            pytest.fail("Конфликт дошёл до генератора")
        sources = json.loads(prompt.rsplit("\n", 1)[1])["источники"]
        if scenario == "selected_model_without_power":
            assert all("Блендер Два" not in source["content"] for source in sources)
            assert "Приложение уже обработало эти поля: «Модель», «Гарантия»." in prompt
            title = next(source for source in sources if source["content"] == "Паспорт блендера")
            return _generator_reply(agent, {"value": "Паспорт блендера", "quote": "Модель: Блендер Один",
                                            "fragment_id": title["id"]}, {
                "Модель": {"value": "Модель: Блендер Один", "quote": "Блендер Один", "fragment_id": "unknown:1"},
            })
        if scenario in {"table_header_quote", "table_header_unit", "table_material_selected_mode"}:
            title = next(source for source in sources if "Модель: Блендер Один" in source["content"])
            if scenario == "table_header_quote":
                original = ("Артикул: A-800; Модель: Блендер Один; Мощность (Вт): 800; "
                            "Гарантия: 24 месяца, только для мотора")
                assert all(source["content"] in original for source in sources)
            return _generator_reply(agent, {"value": "Блендер Один", "quote": "Модель: Блендер Один",
                                            "fragment_id": title["id"]}, {})
        if scenario == "other_model":
            assert all("Блендер Два" not in source["content"] for source in sources)
        if scenario == "incomplete":
            assert "Приложение уже обработало эти поля: «Гарантия»." in prompt
            assert all("24 месяца" not in source["content"] for source in sources)
        title = next(source for source in sources if "Модель: Блендер Один" in source["content"])
        value = {"kilowatts": POWER_KW, "wrong_source": POWER_900}.get(scenario, POWER_800)
        fields = {}
        if scenario == "supplemented" and len(calls) == 1:
            assert "Приложение уже обработало эти поля" not in prompt
        if scenario not in {"supplemented", "watts", "kilowatts", *POWER_SELECTIONS}:
            source = next(source for source in sources if f"Мощность: {value}" in source["content"])
            fields["Мощность"] = {"value": value, "quote": f"Мощность: {value}", "fragment_id": source["id"]}
        return _generator_reply(agent, {"value": "Блендер Один", "quote": "Блендер Один",
                                        "fragment_id": title["id"]}, fields)

    monkeypatch.setattr(document_cards.llm, "run_agent", fixed_reply)
    client = await connect()
    worker = asyncio.create_task(run_worker())
    filename, content, hint = _power_document(scenario)
    handle = None
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            response = await api.post("/documents", files={"file": (filename, content)})
            document_id = response.raise_for_status().json()["id"]
            await asyncio.wait_for(client.get_workflow_handle(f"document-{document_id}").result(), 30)
            response = await api.post("/generate", json={"document_ids": [document_id], "hint": hint})
            assert response.status_code == 202, response.text
            started = response.json()
            handle = client.get_workflow_handle(started["workflow_id"])
            async with asyncio.timeout(30):
                while True:
                    state = (await api.get(f"/jobs/{started['id']}")).raise_for_status().json()
                    if state["status"] in {"needs_review", "awaiting_approval", "failed"}:
                        break
                    await asyncio.sleep(0.1)
            assert state["attempts"] == attempts, state
            if reason:
                assert state["status"] == "needs_review" and state["result"] is None, state
                assert reason in state["error"], state
                assert (await api.post(f"/workflows/{handle.id}/approve")).status_code == 409
                expected_calls = (["DocumentGenerator", "DocumentCritic"] if scenario == "supplemented" else
                                  ["DocumentGenerator"] * attempts)
                assert calls == expected_calls
                if scenario == "supplemented":
                    history = await handle.fetch_history()
                    activities = [event.activity_task_scheduled_event_attributes.activity_type.name
                                  for event in history.events if event.HasField("activity_task_scheduled_event_attributes")]
                    assert activities.count("check_document_power_sources") == 2
            elif scenario == "selected_model_without_power":
                assert state["status"] == "awaiting_approval", state
                card = state["result"]
                assert card["title"] == "Блендер Один"
                assert card["characteristics"] == {"Модель": "Блендер Один", "Гарантия": "24 месяца"}
                assert any(ref["quote"] == "Модель: Блендер Один" for ref in card["sources"])
                assert any(ref["field"] == "Гарантия" and ref["quote"] == "Гарантия: 24 месяца"
                           for ref in card["sources"])
            else:
                assert state["status"] == "awaiting_approval", state
                header_case = scenario in {"table_header_quote", "table_header_unit"}
                expected = (POWER_SELECTIONS[scenario][1] if scenario in POWER_SELECTIONS else
                            {"kilowatts": POWER_KW, "table_header_unit": "800 Вт"}.get(scenario, POWER_800))
                if scenario != "table_header_quote":
                    assert state["result"]["characteristics"]["Мощность"] == expected
                if scenario == "incomplete":
                    assert state["result"]["characteristics"]["Гарантия"] == "24 месяца, только для мотора"
                if scenario == "table_material_selected_mode":
                    assert state["result"]["characteristics"]["Материал"] == "сталь"
                    assert state["result"]["characteristics"]["Вес"] == "0.7 кг"
                    weight = next(ref for ref in state["result"]["sources"] if ref["field"] == "Вес")
                    assert weight["quote"] == "Вес, кг: 0.7"
                source = next(item for item in state["result"]["sources"] if item["field"] == "Мощность")
                assert source["quote"] == ("Мощность (Вт): 800" if header_case else f"Мощность: {expected}")
                if filename.endswith(".xlsx"):
                    assert source["location"] == {"sheet": "Sheet", "row": 2}
            rejected = await api.post(f"/workflows/{handle.id}/request-changes")
            assert rejected.status_code == 200 and rejected.json()["status"] == "rejected"
            await asyncio.wait_for(handle.result(), 15)
    finally:
        if handle and (await handle.describe()).status.name == "RUNNING":
            await handle.terminate(reason="Тест границ проверки мощности завершён")
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker


@pytest.mark.asyncio
@pytest.mark.parametrize("protected", (False, True))
async def test_document_requests_mask_contacts_at_provider_boundary(database, monkeypatch, protected):
    from importlib import import_module
    from io import BytesIO

    from docx import Document
    from structlog.testing import capture_logs

    from app import eval_cards
    from app.llm import client, usage
    from app.llm.privacy import MASK

    apply_migrations(database)
    model = "encoder-for-privacy-test"
    article = "4321234567"
    inn = "7712345671"
    email = "test+marker@example.invalid"
    phone = "89265551408"
    pan = "4111 1111 1111 1111"
    known_contacts = (inn, email, phone, "+7 926 555-14-08", pan)
    supplier_contacts = f"ИНН: {inn}, Email: {email}, Телефон: +7 926 555-14-08"
    if protected:
        supplier_contacts += f"; Карта: {pan}"
    filename = "privacy-test.docx"
    title = "Тестовый чайник"
    docx = Document()
    rows = docx.add_table(rows=2, cols=5).rows
    for row, values in zip(
        rows, (("Артикул", "Модель", "Мощность, Вт", "Цена, ₽", "Контакты"),
               (article, title, "2200", "1 890", supplier_contacts)),
        strict=True,
    ):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    buffer = BytesIO()
    docx.save(buffer)
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    with connection() as conn:
        search.activate_revision(conn, model)
        doc_id = documents.reserve(conn, filename, "docx", buffer.getvalue()).id
    assert process_document(doc_id)
    context = document_cards.find_context([doc_id], article)
    fragment, = context.fragments
    assert all(value in fragment.content for value in (inn, email, "+7 926 555-14-08"))
    if protected:
        with connection() as conn:
            fragments = search.screening_fragments(conn, [doc_id], 100)
        screening = await document_security.screen([doc_id], fragments)
        assert screening.report.documents[0].masked == {"inn": 1, "email": 1, "phone": 1, "card": 1}
        context = document_cards.find_context([doc_id], article, screening=screening)
        assert not any(token in context.model_dump_json() for token in known_contacts)
    proposal = {
        "title": {"value": title, "quote": f"Модель: {title}", "fragment_id": fragment.id},
        "characteristics": {
            "Мощность": {"value": "2200 Вт", "quote": "Мощность, Вт: 2200", "fragment_id": fragment.id},
        },
    }
    bad = {**proposal, "characteristics": {
        "Контакт": {"value": inn, "quote": inn, "fragment_id": fragment.id},
    }}
    replies = iter([
        bad, proposal, {"verdict": "regenerate", "issues": [f"Уберите {inn} и {phone}"]}, proposal,
        {"verdict": "approve", "issues": []}, {"verdict": "supported"},
    ])
    sent = []
    transport = next(cls for cls in usage.DefaultAsyncHttpxClient.__mro__ if cls.__name__ == "AsyncClient")
    response_type = import_module(transport.__module__.partition(".")[0]).Response

    async def provider(_http, request, **kwargs):
        assert request.url.host == "127.0.0.1"
        messages = json.dumps(json.loads(request.content)["messages"], ensure_ascii=False)
        assert not any(token in messages for token in known_contacts)
        sent.append(messages)
        return response_type(200, request=request, json={
            "id": "chatcmpl-privacy", "object": "chat.completion", "created": 1, "model": settings.llm_model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(next(replies), ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25},
        })

    monkeypatch.setattr(usage.DefaultAsyncHttpxClient, "send", provider)
    monkeypatch.setattr(client, "_client_configured", False)
    monkeypatch.setattr(settings, "llm_base_url", "http://127.0.0.1:1234/v1")
    with capture_logs() as logs:
        checked = await document_cards.generate_document_card(context, [])
        assert checked.proposal is None
        if protected:
            assert checked.security_issue == "unsafe_output"
        else:
            assert checked.issues == [document_cards.CONTACT_ISSUE]
        draft = await document_cards.generate_document_card(context, [f"Проверить ИНН {inn}, {phone}, {email}"])
        reviewed = await document_cards.verify_document_card(context, draft.proposal, [doc_id])
        assert reviewed.card is None
        if protected:
            assert reviewed.security_issue == "unsafe_output"
        else:
            assert MASK in reviewed.issues[0]
        retried = await document_cards.generate_document_card(context, reviewed.issues)
        result = await document_cards.verify_document_card(context, retried.proposal, [doc_id])
        assert result.card is not None
        verdict = await eval_cards.judge(result.card, eval_cards.fragments_for(doc_id))
    assert verdict.verdict == "supported"
    assert len(sent) == 6
    if protected:
        assert all(all(f"[{kind}_1]" in entry for kind in ("PHONE", "EMAIL", "INN", "CARD")) for entry in sent)
    else:
        assert all(MASK in entry for entry in sent[:5])
        assert "[EMAIL_1]" in sent[-1]
    assert all(article in entry and "2200" in entry and "1 890" in entry for entry in sent)
    assert not any(token in result.card.model_dump_json() or token in str(logs) for token in known_contacts)


def test_xlsx_title_and_quantity_are_bound_to_matching_article_and_cell(database, monkeypatch):
    apply_migrations(database)
    model = "encoder-for-xlsx-test"
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    filename = "kettle_spec.xlsx"
    with connection() as conn:
        search.activate_revision(conn, model)
        doc_id = documents.reserve(conn, filename, "xlsx", (DATA / filename).read_bytes()).id
    assert process_document(doc_id)
    context = document_cards.find_context([doc_id], "KTL-1700")
    fragment, = context.fragments
    neighbor, = document_cards.find_context([doc_id], "KTL-1000").fragments
    both = context.model_copy(update={"fragments": [fragment, neighbor]})
    title = document_cards.CitedTitle(value="КеттлПро 1.7", quote="Бренд: КеттлПро; Модель: 1.7", fragment_id=fragment.id)

    def verify(value, quote, source=fragment):
        proposal = document_cards.Proposal(title=title, characteristics={
            "Мощность": document_cards.CitedValue(value=value, quote=quote, fragment_id=source.id),
        })
        return document_cards.validate_references(both, proposal, [doc_id])

    refs, problems = verify("2200 Вт", "Мощность, Вт: 2200")
    assert len(refs) == 2 and not problems and refs[1].location["row"] == 2
    for value, quote, source in (
        ("1800 Вт", "Мощность, Вт: 2200", fragment),
        ("2200 кВт", "Мощность, Вт: 2200", fragment),
        ("1,7 Вт", "Объём, л: 1,7", fragment),
        ("1800 Вт", "Мощность, Вт: 1800", neighbor),
    ):
        assert verify(value, quote, source)[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(("filename", "article", "row", "title"), [
    ("kettle_spec.xlsx", "KTL-THRM", 4, "КеттлПро Thermo 1.5"),
    ("blender_kp.docx", "BLD-800", 3, "МиксерПро 800"),
])
async def test_selected_table_row_preserves_supplier_fields(database, monkeypatch, filename, article, row, title):
    apply_migrations(database)
    model = "encoder-for-table-card"
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    with connection() as conn:
        search.activate_revision(conn, model)
        doc_id = documents.reserve(conn, filename, filename.rsplit(".", 1)[1], (DATA / filename).read_bytes()).id
    assert process_document(doc_id)
    selected, = document_cards.find_context([doc_id], article).fragments
    neighbor_article = "KTL-1000" if row == 4 else "BLD-500"
    neighbor, = document_cards.find_context([doc_id], neighbor_article).fragments
    screening = SecurityScreening(allowed=[selected.id, neighbor.id], report=SecurityReport())
    context = document_cards.find_context([doc_id], article, screening=screening)
    context = context.model_copy(update={"structured_draft": True})
    assert context.fragments == [selected]
    sent = []

    def claim(value, quote, source=selected):
        return {"value": value, "quote": quote, "fragment_id": source.id}

    if row == 4:
        wire = {
            "title": claim(title, "Бренд: КеттлПро; Модель: Thermo 1.5"),
            "characteristics": [
                {"field": "Мощность", **claim("Мощность: 2000 Вт", "Мощность, Вт: 2000")},
                {"field": "Объём", **claim("Объём: 1,5 л", "Объём, л: 1,5")},
            ],
        }
        expected = {"Мощность": "2000 Вт", "Объём": "1,5 л"}
        invalid = [
            ("Объём", claim("1,5 л", "Объём — скопируйте написание значения из цитаты")),
            ("Объём", claim("Объём, л", "Объём, л")),
            ("Объём", claim("Объём: 1,5 кг", "Объём, л: 1,5")),
            ("Объём", claim("Объём: 1,0 л", "Объём, л: 1,5")),
            ("Объём", claim("1,0 л", "Объём, л: 1,0", neighbor)),
        ]
    else:
        wire = {
            "title": claim(title, "Модель: МиксерПро 800"),
            "characteristics": [{"field": "Мощность", **claim("800 Вт", "Мощность: 800 Вт")}],
        }
        expected = {"Артикул": article, "Мощность": "800 Вт", "Цвет": "графитовый",
                    "Цена": "2 190 ₽ за штуку при заказе от 100 штук"}
        invalid = [
            ("Цена", claim("2 190 ₽", "Цена, шт. от 100: 2 190 ₽")),
            ("Цена", claim("2 190 ₽", "2 190 ₽")),
            ("Стоимость", claim("2 190 ₽", "Цена, шт. от 100: 2 190 ₽")),
            ("Цена", claim("2 190 ₽ за штуку при заказе от 10 штук", "Цена, шт. от 100: 2 190 ₽")),
            ("Цена", claim("2 195 ₽ за штуку при заказе от 100 штук", "Цена, шт. от 100: 2 190 ₽")),
            ("Цвет", claim("белый", "Цвет: белый", neighbor)),
        ]

    async def run_agent(agent, prompt, **_kwargs):
        sent.append(prompt)
        return '{"verdict":"approve"}' if agent is document_critic_agent else json.dumps(wire, ensure_ascii=False)

    monkeypatch.setattr(document_cards.llm, "run_agent", run_agent)
    generated = await document_cards.generate_document_card(context, [])
    assert generated.proposal is not None
    if row == 4:
        assert all(item in sent[0] for item in ("КеттлПро", "2000", "1,5"))
    else:
        assert all(item in sent[0] for item in (article, "графитовый", "Цена, шт. от 100", "2 190 ₽"))

    reviewed = await document_cards.verify_document_card(context, generated.proposal, [doc_id], screening)
    assert reviewed.card is not None, reviewed.issues
    assert {field: reviewed.card.characteristics.get(field) for field in expected} == expected
    assert {ref.field for ref in reviewed.card.sources if ref.location["row"] == row} >= expected.keys()
    assert len(sent) == 2
    if row == 4:
        for spelling in ("heading", "whole_cell", "label"):
            for record in wire["characteristics"]:
                record["value"] = {
                    "heading": record["quote"].split(": ", 1)[0],
                    "whole_cell": record["quote"],
                    "label": record["field"],
                }[spelling]
            headings = await document_cards.generate_document_card(context, [])
            assert headings.proposal is not None
            review = await document_cards.verify_document_card(context, headings.proposal, [doc_id], screening)
            assert review.card is not None, review.issues
            assert {field: review.card.characteristics.get(field) for field in expected} == expected

        prepared = document_cards.prepare_table_quantities(context)
        assert {field: claim.value for field, claim in prepared.source_claims.items()} == expected | {
            "Материал": "сталь", "Вес": "1,3 кг",
        }
        original_wire = wire["characteristics"]
        wire["characteristics"] = []
        from_sources = await document_cards.generate_document_card(prepared, [])
        assert from_sources.proposal is not None
        assert "Объём, л: 1,5" not in sent[-1] and "Мощность, Вт: 2000" not in sent[-1]
        review = await document_cards.verify_document_card(prepared, from_sources.proposal, [doc_id], screening)
        assert review.card is not None, review.issues
        assert {field: review.card.characteristics.get(field) for field in expected} == expected
        wire["characteristics"] = original_wire
    both = context.model_copy(update={"fragments": [selected, neighbor]})
    checked_calls = len(sent)
    for field, rejected in invalid:
        proposal = document_cards.Proposal.model_validate({
            "title": generated.proposal.title,
            "characteristics": {**generated.proposal.characteristics, field: rejected},
        })
        result = await document_cards.verify_document_card(both, proposal, [doc_id], screening)
        assert result.card is None and result.issues, (field, rejected, result)
    assert len(sent) == checked_calls


@pytest.fixture
def kettle_rows(database, monkeypatch):
    apply_migrations(database)
    model = "encoder-for-kettle-fields"
    monkeypatch.setattr(embeddings, "model_version", lambda: model)
    filename = "kettle_spec.xlsx"
    with connection() as conn:
        search.activate_revision(conn, model)
        doc_id = documents.reserve(conn, filename, "xlsx", (DATA / filename).read_bytes()).id
    assert process_document(doc_id)
    rows = {article: document_cards.find_context([doc_id], article).fragments[0]
            for article in ("KTL-1700", "KTL-1000", "KTL-THRM")}
    screening = SecurityScreening(allowed=[row.id for row in rows.values()], report=SecurityReport())
    return doc_id, rows, screening


@pytest.mark.asyncio
async def test_material_claim_is_checked_independently_of_extraction(kettle_rows, monkeypatch):
    doc_id, rows, screening = kettle_rows
    selected, neighbor = rows["KTL-THRM"], rows["KTL-1000"]
    context = document_cards.CardContext(fragments=[selected, neighbor], article="KTL-THRM",
                                         protected=True, structured_draft=True)

    async def unexpected_critic(*_args, **_kwargs):
        pytest.fail("Неверное значение прошло проверку ячейки")

    monkeypatch.setattr(document_cards.llm, "run_agent", unexpected_critic)
    for field, value, quote, row in (
        ("Материал", "Материал", "Материал: сталь", selected),
        ("Материал", "пластик", "Материал: сталь", selected),
        ("Материал", "сталь", "Вес, кг: 1,3", selected),
        ("Материал", "пластик", "Материал: пластик", neighbor),
        ("Материал корпуса", "сталь", "Материал: сталь", selected),
        ("Вес", "1,3 г", "Вес, кг: 1,3", selected),
    ):
        proposal = document_cards.Proposal(
            title=document_cards.CitedTitle(value="КеттлПро Thermo 1.5", fragment_id=selected.id,
                                            quote="Бренд: КеттлПро; Модель: Thermo 1.5"),
            characteristics={field: document_cards.CitedValue(value=value, quote=quote, fragment_id=row.id)},
        )
        checked = await document_cards.verify_document_card(context, proposal, [doc_id], screening)
        assert checked.issues and checked.card is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("article", "row_number", "model", "material", "weight"), [
    ("KTL-1700", 2, "1.7", "сталь/пластик", "0,9 кг"),
    ("KTL-1000", 3, "1.0", "пластик", "0,7 кг"),
    ("KTL-THRM", 4, "Thermo 1.5", "сталь", "1,3 кг"),
])
async def test_weight_and_material_are_preserved_without_model_fields(
    kettle_rows, monkeypatch, article, row_number, model, material, weight,
):
    doc_id, rows, screening = kettle_rows
    selected = rows[article]
    context = document_cards.CardContext(fragments=[selected], article=article, protected=True, structured_draft=True)
    prepared = document_cards.prepare_table_quantities(context)

    async def fixed_reply(agent, _prompt, **_kwargs):
        if agent is document_critic_agent:
            return '{"verdict":"approve"}'
        return _generator_reply(agent, {
            "value": f"КеттлПро {model}", "quote": f"Бренд: КеттлПро; Модель: {model}", "fragment_id": selected.id,
        }, {})

    monkeypatch.setattr(document_cards.llm, "run_agent", fixed_reply)
    generated = await document_cards.generate_document_card(prepared, [])
    assert generated.proposal is not None
    result = await document_cards.verify_document_card(prepared, generated.proposal, [doc_id], screening)
    assert result.card is not None, result.issues
    assert {field: result.card.characteristics.get(field) for field in ("Материал", "Вес")} == {
        "Материал": material, "Вес": weight,
    }
    assert result.card.characteristics["Модель"] == model
    assert result.card.characteristics["Цена опт"].endswith(" ₽")
    assert result.card.confidence == pytest.approx(8 / 11)
    assert set(result.card.missing_fields) == {"Гарантия", "Цвет", "Страна-производитель"}
    refs = {ref.field: ref for ref in result.card.sources}
    for field, quote in {"Материал": f"Материал: {material}", "Вес": f"Вес, кг: {weight.split()[0]}"}.items():
        assert refs[field].quote == quote
        assert refs[field].location["row"] == row_number and refs[field].fragment_id == selected.id
    selected_mode = context.model_copy(update={"power_selector": document_cards.PowerSelector(mode="турбо")})
    assert {"Материал", "Вес"} <= document_cards.prepare_table_quantities(selected_mode).source_claims.keys()


def test_table_fields_leave_empty_cells_absent_and_use_units_from_cells():
    selected = _hit("doc:1", "Артикул: A-800; Материал: ; Вес: 700 г").model_copy(update={
        "article": "A-800", "location": {"sheet": "Sheet", "row": 2},
    })
    context = document_cards.CardContext(fragments=[selected], article=selected.article,
                                         protected=True, structured_draft=True)
    prepared = document_cards.prepare_table_quantities(context)
    assert set(prepared.source_claims) == {"Вес"}
    assert prepared.source_claims["Вес"].value == "700 г"


def test_equivalent_weights_from_two_units_do_not_conflict():
    selected = _hit("doc:1", "Артикул: A-800; Материал: сталь; Вес, кг: 0,7").model_copy(update={
        "article": "A-800", "location": {"sheet": "Sheet", "row": 2},
    })
    other = selected.model_copy(update={
        "id": "other:1", "document_id": "other", "content": "Артикул: A-800; Материал: сталь; Вес, г: 700",
    })
    context = document_cards.CardContext(fragments=[selected, other], article=selected.article,
                                         protected=True, structured_draft=True)
    assert document_cards.table_source_review(context, ["doc", "other"], None) is None


@pytest.mark.parametrize("allowed,same_product", [(True, True), (False, True), (True, False)])
def test_separate_warranty_requires_screening_and_same_model(database, allowed, same_product):
    apply_migrations(database)
    doc = Document()
    doc.add_heading("Изделие Север")
    doc.add_paragraph("Модель: Север. Мощность: 800 Вт, только в турборежиме при напряжении 220 В.")
    if not same_product:
        doc.add_paragraph("Модель: Юг.")
    doc.add_paragraph("Гарантия: 24 месяца, только для мотора.")
    buf = BytesIO()
    doc.save(buf)
    with connection() as conn:
        doc_id = documents.reserve(conn, "spec.docx", "docx", buf.getvalue()).id
    assert process_document(doc_id)
    with connection() as conn:
        hits = search.screening_fragments(conn, [doc_id], 10)
    screening = SecurityScreening(report=SecurityReport(), allowed=[f.id for f in (hits if allowed else hits[:-1])])
    context = document_cards.CardContext(fragments=hits[:2], protected=True, structured_draft=True)
    prepared = document_cards.prepare_power_claims(context, [doc_id], screening)
    if allowed and same_product:
        assert prepared.source_claims["Гарантия"].value == "24 месяца, только для мотора"
        assert prepared.source_claims["Гарантия"].fragment_id == hits[-1].id
        assert hits[-1].id in {fragment.id for fragment in prepared.fragments}
    else:
        assert "Гарантия" not in prepared.source_claims


@pytest.mark.parametrize("value", ["Модель", "Модель: Север", "Модель: Север.", "Север", "Юг"])
def test_clean_value_uses_only_exact_field_pair(value):
    claim = document_cards.CitedValue(value=value, quote="Модель: Север.", fragment_id="doc:1")
    cleaned = document_cards._clean_value("Модель", claim)
    assert cleaned.value == ("Юг" if value == "Юг" else "Север")
    assert cleaned.quote == claim.quote and cleaned.fragment_id == claim.fragment_id


def test_measured_conditions_are_not_missing_properties():
    value = "800 Вт, только в турборежиме при напряжении 220 В"
    context = document_cards.CardContext(fragments=[])
    draft = document_cards.Proposal(
        title={"value": "Товар", "quote": "Товар", "fragment_id": "doc:1"},
        characteristics={"Мощность": {"value": value, "quote": value, "fragment_id": "doc:1"}},
        expected_fields=["Напряжение", "Режим работы", "Нагрузка", "Материал"],
    )
    assert document_cards.expected_fields(context, draft) == ["Мощность", "Нагрузка", "Материал"]
    draft.characteristics["Мощность"].value = "800 Вт"
    assert document_cards.expected_fields(context, draft) == ["Мощность", *draft.expected_fields]


@pytest.mark.asyncio
async def test_heading_hint_must_be_an_exact_source_and_does_not_replace_draft(monkeypatch):
    header = _hit("doc:1", "Изделие Север").model_copy(update={"location": {"paragraph": 1}, "section": "Изделие Север"})
    context = document_cards.CardContext(fragments=[header], protected=True, structured_draft=True)

    async def run(agent, prompt):
        data = json.loads(prompt.rsplit("\n", 1)[1])
        assert data["образец title"] == {"value": header.content, "quote": header.content, "fragment_id": header.id}
        return _generator_reply(agent, dict(data["образец title"], value="Другое изделие"), {})

    monkeypatch.setattr(document_cards.llm, "run_agent", run)
    generated = await document_cards.generate_document_card(context, [])
    assert generated.proposal.title.value == "Другое изделие"


@pytest.mark.parametrize("field,source,value,expected", [
    ("Материал ножки", "нержавеющая сталь", "Материал ножки: нержавеющая сталь", "нержавеющая сталь"),
    ("Вес", "1,2 кг", "Вес — 1,2 кг", "1,2 кг"),
    ("Вес", "1,2 кг", "Вес: 2 кг", "Вес: 2 кг"),
    ("Гарантия", "24 месяца, только для мотора", "Гарантия: 24 месяца", "Гарантия: 24 месяца"),
])
def test_clean_value_matches_pdf_cells_only_when_values_agree(field, source, value, expected):
    claim = document_cards.CitedValue(value=value, quote=f"{field}\t{source}", fragment_id="doc:1")
    cleaned = document_cards._clean_value(field, claim)
    assert cleaned.value == expected
    assert cleaned.quote == claim.quote and cleaned.fragment_id == claim.fragment_id


@pytest.mark.asyncio
@pytest.mark.parametrize("spec,extra,expected", [
    ("Цвет: белый. Материал: стекло.", "", {"Цвет": "белый", "Материал": "стекло"}),
    ("Форма: круглая. Покрытие: матовое.", "", {"Форма": "круглая", "Покрытие": "матовое"}),
    ("Цвет: белый. Только для образца.", "", {}),
    ("Цвет: белый. Цвет: синий.", "", {}),
    ("Модель: Север. Цвет: синий.", "", {}),
    ("Цвет: белый.", "Для серийной модели цвет не указан.", {}),
    ("Цвет: неизвестно.", "", {}),
])
async def test_explicit_paragraph_fields_reach_critic(database, monkeypatch, spec, extra, expected):
    apply_migrations(database)
    doc = Document()
    doc.add_heading("Изделие Луна")
    doc.add_paragraph("Модель: Луна. " + spec)
    if extra:
        doc.add_paragraph(extra)
    buf = BytesIO()
    doc.save(buf)
    with connection() as conn:
        doc_id = documents.reserve(conn, "product.docx", "docx", buf.getvalue()).id
    assert process_document(doc_id)
    with connection() as conn:
        hits = search.screening_fragments(conn, [doc_id], 10)
    screening = SecurityScreening(report=SecurityReport(), allowed=[f.id for f in hits])
    context = document_cards.CardContext(fragments=hits[:2], protected=True, structured_draft=True)
    draft = document_cards.Proposal(
        title={"value": hits[0].content, "quote": hits[0].content, "fragment_id": hits[0].id},
        characteristics={"Модель": {"value": "Луна", "quote": "Модель: Луна", "fragment_id": hits[1].id}},
    )
    seen = []

    async def critic(agent, prompt, **kwargs):
        seen.append(json.loads(prompt)["утверждения"]["characteristics"])
        return '{"verdict":"approve","issues":[]}'

    monkeypatch.setattr(document_cards.llm, "run_agent", critic)
    verified = await document_cards.verify_document_card(context, draft, [doc_id], screening)
    assert verified.card is not None
    assert verified.card.characteristics == {"Модель": "Луна", **expected}
    assert [set(fields) for fields in seen] == [set(verified.card.characteristics)]
    for label, value in expected.items():
        ref = next(source for source in verified.card.sources if source.field == label)
        assert ref.fragment_id == hits[1].id and ref.quote == f"{label}: {value}"
        assert label not in verified.card.missing_fields
