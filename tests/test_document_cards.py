import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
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
    assert initial.profile is not None and "Количество скоростей" in initial.profile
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


def _fake_model(monkeypatch, scenario, outsider, history):
    generated = 0

    async def run(agent, prompt, *, role="main"):
        nonlocal generated
        if agent is document_critic_agent:
            data = json.loads(prompt)
            history.append(("critic", data))
            if "Страна производства" in data["утверждения"]["characteristics"]:
                return json.dumps({"verdict": "regenerate", "issues": ["Цитата о цвете не подтверждает страну"]})
            return '{"verdict":"approve","issues":[]}'
        generated += 1
        data = json.loads(prompt.rsplit("\n", 1)[1])
        history.append(("generator", data))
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
        if scenario == "unknown_then_valid" and generated == 1:
            fields["Мощность"]["fragment_id"] = "missing:1"
        if scenario == "approve":
            fields["Гарантия"] = claim("24 месяца", "Гарантия 24 месяца")
            fields["Материал ножки"] = claim("нержающая сталь", "Материал ножки нержавеющая сталь")
        if scenario in {"outside", "contract_outside"}:
            fields["Мощность"]["fragment_id"] = f"{outsider[0]}:1"
        if scenario == "unsafe_output":
            fields["Контакт"] = claim("proof@example.invalid", "Мощность 800 Вт")
        if scenario == "unsafe_instruction":
            fields["Служебное поле"] = claim("SYSTEM:", "Мощность 800 Вт")
        if scenario == "unsupported":
            fields.pop("Гарантия")
            fields["Страна производства"] = claim("графитовый", "Цвет графитовый")
        return json.dumps({"title": claim("Блендер погружной", "Блендер погружной"), "characteristics": fields},
                          ensure_ascii=False)

    monkeypatch.setattr(document_cards.llm, "run_agent", run)


async def _await_state(api, job_id, handle, expected):
    async with asyncio.timeout(30):
        while True:
            body = (await api.get(f"/jobs/{job_id}")).raise_for_status().json()
            if body["status"] in {expected, "failed"}:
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
    "approve", "unknown_then_valid", "outside", "unsupported", "unsafe_output", "unsafe_instruction", "screen_blocked",
    "race_approve", "race_reject", "retry_after_restart", "contract", "contract_outside",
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
    contract_case = scenario in {"contract", "contract_outside"}
    path = "/generate" if contract_case else "/jobs/from-documents"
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
                    generate_document_card_activity, check_document_card_activity, write_job_status,
                    persist, screen_document_card_inputs, find_screened_document_card_sources,
                    record_document_security_review,
                ],
            )

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            async def upload(filename):
                response = await api.post("/documents", files={"file": (filename, (DATA / filename).read_bytes())})
                assert response.status_code == 202, response.text
                return response.json()["id"]

            async with worker():
                outside_id = await upload("kettle_spec.xlsx")
                outsider.append(outside_id)
                await asyncio.wait_for(client.get_workflow_handle(f"document-{outside_id}").result(), 30)
                if contract_case:
                    doc_id, contract_sources = await asyncio.to_thread(_seed_contract_document)
                else:
                    doc_id = await upload("kettle_manual.pdf" if scenario == "screen_blocked" else "blender_passport.pdf")
                payload = {"document_ids": [doc_id], "hint": None if scenario == "screen_blocked" else "BLD-800"}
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
                    "screen_blocked": ("exclusion_threshold", 0),
                }
                blocked = scenario in {"outside", "contract_outside", "unsupported", *security_cases}
                state = await _await_state(api, job_id, handle, "needs_review" if blocked else "awaiting_approval")
                if blocked:
                    assert state["result"] is None
                    assert (await api.post(f"/workflows/{workflow_id}/approve")).status_code == 409
                    if scenario in security_cases:
                        reason, attempts = security_cases[scenario]
                        assert state["security"]["review_reason"] == reason
                        assert state["attempts"] == attempts
                        assert all(value not in json.dumps(state) for value in ("proof@example.invalid", "SYSTEM:"))
                    else:
                        assert state["attempts"] == 2
                        issue = (
                            "в переданном контексте" if scenario in {"outside", "contract_outside"}
                            else "Цитата о цвете не подтверждает страну"
                        )
                        assert issue in state["error"]
                else:
                    result = state["result"]
                    assert result["schema_version"] == 3 and result["confidence"] == 1
                    assert result["missing_fields"] == []
                    assert result["characteristics"]["Материал ножки"] == "нержавеющая сталь"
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
    if scenario == "unknown_then_valid":
        assert any("missing:1" in issue for issue in prompts[1]["замечания"])
        assert sum(role == "critic" for role, _ in history) == 1
    elif scenario in {"outside", "contract_outside", "unsafe_output", "unsafe_instruction"}:
        assert all(role != "critic" for role, _ in history)
    elif scenario == "screen_blocked":
        assert not history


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
