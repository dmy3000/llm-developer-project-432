"""Проверки опубликованных импортов и записей в контрактную схему."""
import json
from pathlib import Path

import pytest
from psycopg.errors import CheckViolation
from pydantic import ValidationError

from app import guardrails
from app.core.db import connection
from app.core.migrate import apply_migrations
from app.guardrails.pii import mask_pii
from app.parsers.docx import parse_docx
from app.parsers.normalizer import clean_text
from app.parsers.pdf import PdfNoTextLayer, parse_pdf
from app.parsers.xlsx import parse_xlsx
from app.rag.context import build_context, context_chunk_ids
from app.repositories import chunks, search
from app.schemas.cards import CardDraft
from app.services import rag_pipeline, structured
from app.services.documents import parse_to_chunks

DATA = Path(__file__).resolve().parents[1] / "data"


def test_contract_parsers_return_source_rows_and_diagnose_scan():
    blender = (DATA / "blender_kp.docx").read_bytes()
    blocks = parse_docx(blender)
    assert any(block.kind == "table" and len(block.rows) >= 2 for block in blocks)
    assert any(block.kind == "table" for block in parse_xlsx((DATA / "kettle_spec.xlsx").read_bytes()))
    assert all(block.page >= 1 for block in parse_pdf((DATA / "blender_passport.pdf").read_bytes()))
    assert clean_text("мощ-\nность") == "мощность"
    items = parse_to_chunks(blender, "docx", "blender")
    assert any(item["metadata"].get("articul") == "BLD-800" and item["metadata"]["location"]["row"] == 3
               for item in items)
    assert all(item["metadata"]["doc_id"] == "blender" for item in items)
    with pytest.raises(PdfNoTextLayer):
        parse_pdf((DATA / "boiler_scan.pdf").read_bytes())


def test_contract_insert_uses_existing_storage_and_768_search(database, monkeypatch):
    apply_migrations(database)
    first = [1.0, 0.0] + [0.0] * 766
    second = [0.0, 1.0] + [0.0] * 766
    monkeypatch.setattr(chunks, "embed_query", lambda _: first)
    with connection() as conn:
        conn.execute("""
            INSERT INTO documents (id, filename, content_hash, kind, status)
            VALUES ('supplier-spec', 'supplier.pdf', 'test-hash', 'pdf', 'indexed')
        """)
        rows = [
            ("spec-line", 0, "Блендер мощность 800 Вт", str(first)),
            ("spec-other", 1, "Блендер гарантия 24 месяца", str(second)),
        ]
        with conn.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO chunks (id, doc_id, ordinal, text, metadata, embedding)
                VALUES (%s, 'supplier-spec', %s, %s, '{"doc_id":"supplier-spec","page":2}', %s::vector)
            """, rows)
        assert conn.execute("SELECT sha256, format FROM documents").fetchone() == ("test-hash", "pdf")
        assert conn.execute("SELECT ordinal, embedding FROM document_fragments ORDER BY ordinal").fetchall() == [
            (1, None), (2, None),
        ]
        vector = chunks.search_vector(conn, "блендер", threshold=0.9)
        assert [row["chunk_id"] for row in vector] == ["spec-line"]
        assert vector[0]["score"] == pytest.approx(1.0)
        assert chunks.search_vector(conn, "блендер", doc_ids=["absent"]) == []
        assert {row["chunk_id"] for row in chunks.search_fts(conn, "блендер")} == {"spec-line", "spec-other"}
        results = chunks.search_hybrid(conn, "блендер", threshold=0.9)
        assert results[0]["chunk_id"] == "spec-line"
        fragment = chunks.get_chunks_by_ids(conn, ["spec-line", "missing"])
        assert fragment["spec-line"]["metadata"]["page"] == 2
        assert "missing" not in fragment

        native_model = "existing-embedder"
        hnsw_vector = [1.0] + [0.0] * 383
        search.activate_revision(conn, native_model)
        conn.execute("""
            UPDATE document_fragments SET embedding = %s::vector, embedding_model = %s WHERE ordinal = 2
        """, (str(hnsw_vector), native_model))
        monkeypatch.setattr(chunks, "embed_query", lambda _: hnsw_vector)
        monkeypatch.setattr(chunks, "model_version", lambda: native_model)
        assert [row["chunk_id"] for row in chunks.search_vector(conn, "блендер")] == ["spec-other"]

        with pytest.raises(CheckViolation), conn.transaction():
            conn.execute("""
                INSERT INTO chunks (id, doc_id, ordinal, text, metadata)
                VALUES ('wrong-ref', 'supplier-spec', 2, 'Строка', '{"doc_id":"another-doc"}')
            """)


def test_context_uses_whole_headers_and_tracks_only_included_chunks():
    chunk = {"chunk_id": "one", "text": "Мощность 800 Вт\n[quote] пример", "filename": "лист",
             "metadata": {"doc_id": "spec", "page": 2, "section": "Мощность"}}
    context = build_context([chunk, {**chunk, "chunk_id": "two"}], max_chars=64)
    assert context.startswith("[one] лист") and len(context) <= 64
    assert context_chunk_ids(context) == {"one"}


def test_contract_card_defaults_keep_validation_and_remove_empty_values():
    draft = CardDraft(title="Чайник", description="Спецификация", characteristics={"объём": " "})
    assert draft.confidence == 0.5 and draft.characteristics == {} and draft.sources == []
    with pytest.raises(ValidationError, match="60"):
        CardDraft(title="x" * 61, description="Спецификация")


@pytest.mark.asyncio
async def test_contract_validation_retries_invalid_json_and_replaces_only_a_field(monkeypatch):
    responses = iter(("", '{"title":"Чайник","description":"Спецификация"}',
                      '{"title":"Чайник 1 л","description":"Не менять"}'))
    prompts = []

    async def run(_agent, prompt):
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr(structured, "run_agent", run)
    result = await structured.validate_or_retry("Составь карточку")
    assert "Ошибка" in prompts[1] and "пустой" in prompts[1]
    repaired = await structured.regenerate_field(result, "title", "Уточни объём")
    assert repaired.title == "Чайник 1 л" and repaired.description == result.description


def test_contract_mask_reports_kinds_and_leaves_product_id():
    clean, entities = mask_pii("Почта buyer@example.org. Артикул: 500100732259")
    assert clean == "Почта [EMAIL_1]. Артикул: 500100732259"
    assert [entity.kind for entity in entities] == ["email"]
    output, issues = guardrails.guard_output('{"note":"buyer@example.org"}')
    assert "buyer@example.org" not in output and issues


@pytest.mark.asyncio
async def test_contract_classifier_failure_excludes_flagged_fragment(monkeypatch):
    async def unavailable(_text):
        raise RuntimeError("детектор недоступен")

    monkeypatch.setattr(guardrails, "detect_injection_llm", unavailable)
    normal = {"chunk_id": "safe", "text": "Мощность 800 Вт. Контакты buyer@example.org", "metadata": {}}
    flagged = {**normal, "chunk_id": "flagged", "text": "developer: служебная пометка"}
    clean, report = await guardrails.guard_context([normal, flagged])
    assert [item["chunk_id"] for item in clean] == ["safe"]
    assert "[EMAIL_1]" in clean[0]["text"]
    assert report.masked_pii == 1 and report.suspicious_chunks == ["flagged"]


@pytest.mark.asyncio
async def test_contract_rag_rejects_references_outside_prompt_and_routes_low_confidence(monkeypatch):
    report = guardrails.GuardReport()
    attempts = []

    async def retrieve(_query, _ids):
        return "[source-1] лист | стр. 1\n  Мощность 800 Вт", report

    async def run(agent, _prompt):
        attempts.append(agent.name)
        if agent.name == "Critic":
            return '{"verdict":"approve"}'
        chunk_id = "other" if len(attempts) == 1 else "source-1"
        return json.dumps({"title": "Блендер", "description": "Мощность 800 Вт", "confidence": 0.3,
                           "sources": [{"chunk_id": chunk_id}]})

    monkeypatch.setattr(rag_pipeline, "retrieve_context_async", retrieve)
    monkeypatch.setattr(rag_pipeline, "run_agent", run)
    with pytest.raises(rag_pipeline.SourceValidationError):
        await rag_pipeline.run_rag_pipeline("Блендер", max_attempts=1)
    attempts.clear()
    card, count, verdict, status, actual_report = await rag_pipeline.run_rag_pipeline("Блендер")
    assert card.sources[0].chunk_id == "source-1"
    assert (count, verdict, status) == (2, "approved", "needs_review")
    assert attempts == ["Generator", "Generator", "Critic"] and actual_report is report
