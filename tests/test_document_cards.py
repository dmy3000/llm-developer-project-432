import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from temporalio import activity
from temporalio.exceptions import ApplicationError
from temporalio.worker import Replayer, Worker

from app.agents.prompts import document_critic_agent
from app.core.config import settings
from app.core.db import connection
from app.core.migrate import apply_migrations
from app.main import app
from app.repositories import documents, search
from app.routers import workflows
from app.schemas.search import SearchHit
from app.services import document_cards, embeddings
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
    generate_document_card_activity,
    index_document_card_inputs,
    persist_document_card_decision,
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

    async def run(agent, prompt):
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
        if scenario == "outside":
            fields["Мощность"]["fragment_id"] = f"{outsider[0]}:1"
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
    "approve", "unknown_then_valid", "outside", "unsupported",
    "race_approve", "race_reject", "retry_after_restart",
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

    with ThreadPoolExecutor(max_workers=4) as executor:
        def worker(persist=persist_document_card_decision):
            return Worker(
                client, task_queue=settings.temporal_task_queue, activity_executor=executor,
                workflows=[DocumentWorkflow, DocumentCardWorkflow],
                activities=[
                    process_document_activity, fail_document_activity, index_document_activity,
                    document_card_inputs_ready, index_document_card_inputs, find_document_card_sources,
                    generate_document_card_activity, check_document_card_activity, write_job_status,
                    persist,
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
                doc_id = await upload("blender_passport.pdf")
                payload = {"document_ids": [doc_id], "hint": "BLD-800"}
                headers = {"Idempotency-Key": scenario}
                started = await api.post("/jobs/from-documents", json=payload, headers=headers)
                assert started.status_code == 202, started.text
                job_id = started.json()["id"]
                workflow_id = started.json()["workflow_id"]
                handle = client.get_workflow_handle(workflow_id)
                repeat = await api.post("/jobs/from-documents", json=payload, headers=headers)
                assert repeat.json() == started.json()
                conflict = await api.post("/jobs/from-documents", json={**payload, "hint": "ещё"}, headers=headers)
                assert conflict.status_code == 409
                blocked = scenario in {"outside", "unsupported"}
                state = await _await_state(api, job_id, handle, "needs_review" if blocked else "awaiting_approval")
                if blocked:
                    assert state["result"] is None and state["attempts"] == 2
                    assert (await api.post(f"/workflows/{workflow_id}/approve")).status_code == 409
                    issue = "в переданном контексте" if scenario == "outside" else "Цитата о цвете не подтверждает страну"
                    assert issue in state["error"]
                else:
                    result = state["result"]
                    assert result["schema_version"] == 3 and result["confidence"] == 1
                    assert result["missing_fields"] == []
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
    if scenario == "unknown_then_valid":
        assert any("missing:1" in issue for issue in prompts[1]["замечания"])
        assert sum(role == "critic" for role, _ in history) == 1
    elif scenario == "outside":
        assert all(role != "critic" for role, _ in history)
