from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from app.core.config import settings
from app.core.db import connection
from app.core.migrate import MIGRATIONS_DIR, apply_migrations
from app.main import app
from app.repositories import search
from app.routers import search as search_router
from app.services import embeddings, search_index

MODEL = "test-encoder"


def vector(first=1.0, second=0.0):
    return [first, second, *([0.0] * (search.INDEX_DIMENSIONS - 2))]


def save_fragment(conn, document_id, content, *, brand="КеттлПро", article=None, status="indexed"):
    conn.execute(
        """
        INSERT INTO documents (id, sha256, filename, format, original, status)
        VALUES (%s, %s, %s, 'xlsx', ''::bytea, %s)
        """,
        (document_id, document_id, f"{document_id}.xlsx", status),
    )
    conn.execute(
        """
        INSERT INTO document_fragments (document_id, ordinal, content, page, page_kind, section, location, brand, article)
        VALUES (%s, 1, %s, 1, 'logical', 'Спецификация', '{"row": 2}', %s, %s)
        """,
        (document_id, content, brand, article),
    )


@pytest.fixture
def indexed_database(database, monkeypatch):
    apply_migrations(database)
    with connection() as conn:
        search.activate_revision(conn, MODEL)
    monkeypatch.setattr(embeddings, "model_version", lambda: MODEL)
    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(query=lambda _text: vector()))
    monkeypatch.setattr(settings, "search_semantic_threshold", 0.75)
    monkeypatch.setattr(settings, "search_keyword_threshold", 0.01)


@pytest.mark.parametrize(("models", "active"), (([MODEL], MODEL), ([MODEL, "other"], None)))
def test_revision_migration_preserves_existing_vectors(database, tmp_path, models, active):
    for migration in sorted(MIGRATIONS_DIR.glob("000[1-5]_*.sql")):
        copyfile(migration, tmp_path / migration.name)
    apply_migrations(database, tmp_path)
    with connection() as conn:
        for index, model in enumerate(models):
            document_id = f"doc-{index}"
            save_fragment(conn, document_id, "строка спецификации")
            conn.execute(
                "UPDATE document_fragments SET embedding = %s::vector, embedding_model = %s WHERE document_id = %s",
                (search.vector_parameter(vector(index, 1)), model, document_id),
            )
        select = "SELECT document_id, content, embedding, embedding_model FROM document_fragments ORDER BY document_id"
        before = conn.execute(select).fetchall()
    assert apply_migrations(database) == [
        "0006_embedding_revision", "0007_document_jobs", "0008_document_decisions", "0009_llm_usage",
        "0010_document_security", "0011_hexlet_contract",
    ]
    assert apply_migrations(database) == []
    with connection() as conn:
        assert conn.execute(select).fetchall() == before
        assert conn.execute("SELECT revision, activation FROM embedding_revision").fetchone() == (active, 0)


def test_modes_hybrid_ranks_intersection_and_returns_sources(indexed_database):
    with connection() as conn:
        save_fragment(conn, "both", "чайник гарантия 24 месяца", article="KTL-1700")
        save_fragment(conn, "semantic", "прибор для кипячения воды")
        save_fragment(conn, "keyword", "чайник комплектация", brand="Другой")
        save_fragment(conn, "old-model", "неактуальный вектор", brand="Другой")
        save_fragment(conn, "pending", "чайник ожидает обработку", status="processing")
        search.activate_revision(conn, "old")
        old = search.pending(conn, "old", 10, "old-model")
        assert search.write_batch(conn, search.require_revision(conn, "old"), old, [vector()]) == 1
        search.activate_revision(conn, MODEL)
        vectors = {"both": vector(), "semantic": vector(0.8, 0.6), "keyword": vector(0.0, 1.0)}
        for name, embedding in vectors.items():
            fragments = search.pending(conn, MODEL, 10, name)
            assert search.write_batch(conn, search.require_revision(conn, MODEL), fragments, [embedding]) == 1

    with TestClient(app) as client:
        for mode, expected in {
            "semantic": {"both", "semantic"},
            "keyword": {"both", "keyword"},
            "hybrid": {"both", "semantic", "keyword"},
        }.items():
            response = client.get("/search", params={"q": "чайник", "mode": mode})
            assert response.status_code == 200, response.text
            hits = response.json()
            assert {hit["document_id"] for hit in hits} == expected
            if mode != "keyword":
                assert hits[0]["id"] == "both:1"
                assert hits[0]["location"] == {"row": 2} and hits[0]["section"] == "Спецификация"

        filters = {"q": "чайник", "mode": "hybrid", "brand": "КЕТТЛПРО", "article": "ktl-1700"}
        assert [hit["id"] for hit in client.get("/search", params=filters).json()] == ["both:1"]
        assert client.get("/search", params={**filters, "document_id": "keyword"}).json() == []


def test_exact_article_survives_lexical_threshold_and_model_can_be_unavailable(indexed_database, monkeypatch):
    with connection() as conn:
        save_fragment(conn, "spec", "строка спецификации", article="KTL-1700")
        save_fragment(conn, "other", "строка спецификации", article="KTL-1000")
        save_fragment(conn, "letters", "другая строка", article="KTL-THRM")
    monkeypatch.setattr(settings, "search_keyword_threshold", 10)
    with TestClient(app) as client:
        hybrid = client.get("/search", params={"q": "ktl-1700", "mode": "hybrid"}).json()
        assert [row["id"] for row in hybrid] == ["spec:1"]

        def unavailable():
            raise embeddings.EmbeddingError("Модель недоступна")

        monkeypatch.setattr(embeddings, "encoder", unavailable)
        for mode in ("keyword", "hybrid"):
            for article, expected in ((" ktl-1700 ", "spec:1"), ("KTL-THRM", "letters:1")):
                response = client.get("/search", params={"q": article, "mode": mode})
                assert response.status_code == 200
                assert [row["id"] for row in response.json()] == [expected]
            for filters in ({"brand": "Другой"}, {"document_id": "other"}, {"article": "KTL-1000"}):
                response = client.get("/search", params={"q": "KTL-1700", "mode": mode, **filters})
                assert response.status_code == 200 and response.json() == []
        assert client.get("/search", params={"q": "ktl-1700", "mode": "semantic"}).status_code == 503
        assert client.get("/search", params={"q": " "}).status_code == 422


def test_exact_article_excludes_semantic_results_for_other_articles(indexed_database):
    with connection() as conn:
        save_fragment(conn, "spec", "строка спецификации", article="KTL-1700")
        save_fragment(conn, "neighbor", "строка спецификации", article="KTL-1000")
        fragments = search.pending(conn, MODEL, 10, None)
        assert search.write_batch(conn, search.require_revision(conn, MODEL), fragments, [vector(), vector()]) == 2
    with TestClient(app) as client:
        response = client.get("/search", params={"q": "KTL-1700", "mode": "hybrid"})
    assert response.status_code == 200
    assert [row["article"] for row in response.json()] == ["KTL-1700"]


@pytest.mark.parametrize(
    ("filters", "switch_revision", "expected_ids"),
    (
        ({}, False, ["spec:1"]),
        ({"article": "KTL-1000"}, False, []),
        ({}, True, ["spec:1"]),
    ),
)
def test_hybrid_rechecks_article_published_during_encoding(
    indexed_database, monkeypatch, filters, switch_revision, expected_ids,
):
    with connection() as conn:
        save_fragment(conn, "neighbor", "Объём 1 л", article="KTL-1000")
        fragments = search.pending(conn, MODEL, 10, None)
        assert search.write_batch(conn, search.require_revision(conn, MODEL), fragments, [vector()]) == 1

    def query(_text):
        with connection() as conn, conn.transaction():
            save_fragment(conn, "spec", "Артикул KTL-1700, объём 1,7 л", article="KTL-1700")
            if switch_revision:
                search.activate_revision(conn, "new")
        return vector()

    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(query=query))
    with TestClient(app) as client:
        response = client.get("/search", params={"q": "KTL-1700", "mode": "hybrid", **filters})
    assert response.status_code == 200
    assert [row["id"] for row in response.json()] == expected_ids


def test_keyword_uses_one_snapshot_for_article_check_and_results(indexed_database, monkeypatch):
    with connection() as conn:
        save_fragment(conn, "neighbor", "Совместимость с KTL-1700", article="KTL-1000")
    search_rows = search._search

    def publish_then_search(conn, statement, params):
        monkeypatch.setattr(search, "_search", search_rows)
        with connection() as publisher, publisher.transaction():
            save_fragment(publisher, "spec", "Артикул KTL-1700, объём 1,7 л", article="KTL-1700")
        return search_rows(conn, statement, params)

    monkeypatch.setattr(search, "_search", publish_then_search)
    with TestClient(app) as client:
        params = {"q": "KTL-1700", "mode": "keyword"}
        response = client.get("/search", params=params)
        assert response.status_code == 200
        assert [row["id"] for row in response.json()] == ["neighbor:1"]
        response = client.get("/search", params=params)
        assert response.status_code == 200
        assert [row["id"] for row in response.json()] == ["spec:1"]


@pytest.mark.parametrize("mode", ("keyword", "hybrid"))
def test_exact_article_ranks_relevant_text_before_id_and_preserves_score(indexed_database, mode):
    with connection() as conn:
        save_fragment(conn, "a-contacts", "Контакты поставщика", article="KTL-1700")
        save_fragment(conn, "z-spec", "Артикул KTL-1700, объём 1,7 л", article="KTL-1700")
        save_fragment(conn, "y-spec", "Артикул KTL-1700, объём 1,7 л", article="KTL-1700")
        conn.execute(
            """
            INSERT INTO document_fragments (document_id, ordinal, content, page, page_kind, section, location, article)
            SELECT document_id, 2, content, page, page_kind, section, location, article
            FROM document_fragments WHERE document_id = 'y-spec' AND ordinal = 1
            """,
        )
    with TestClient(app) as client:
        params = {"q": "KTL-1700", "mode": mode}
        first = client.get("/search", params={**params, "limit": 1})
        assert first.status_code == 200
        assert [(row["id"], row["score"]) for row in first.json()] == [("y-spec:1", 1.0)]
        all_hits = client.get("/search", params=params)
        assert all_hits.status_code == 200
        assert [row["id"] for row in all_hits.json()] == ["y-spec:1", "y-spec:2", "z-spec:1", "a-contacts:1"]


@pytest.mark.parametrize("field", ("q", "brand", "article", "document_id"))
def test_search_rejects_nul_before_database_or_encoder(monkeypatch, field):
    calls = []

    def unexpected_call():
        calls.append(True)
        raise AssertionError("Началась обработка некорректного запроса")

    monkeypatch.setattr(search_router, "connection", unexpected_call)
    monkeypatch.setattr(embeddings, "encoder", unexpected_call)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/search", params={"q": "чайник", field: "до\x00после"})
    assert response.status_code == 422
    assert calls == []


def test_old_process_cannot_replace_new_embedding(indexed_database, monkeypatch):
    with connection() as conn:
        save_fragment(conn, "spec", "строка спецификации")
        fragments = search.pending(conn, MODEL, 10, None)
        assert search.write_batch(conn, search.require_revision(conn, MODEL), fragments, [vector()]) == 1
    monkeypatch.setattr(embeddings, "model_version", lambda: "old")
    monkeypatch.setattr(embeddings, "encoder", lambda: pytest.fail("Старый воркер запустил модель"))
    with pytest.raises(embeddings.EmbeddingError):
        search_index.backfill()
    with connection() as conn:
        assert conn.execute("SELECT embedding_model FROM document_fragments").fetchall() == [(MODEL,)]


@pytest.mark.parametrize("reactivate", (False, True))
def test_revision_switch_discards_a_batch_that_was_computed_before_it(indexed_database, monkeypatch, reactivate):
    with connection() as conn:
        save_fragment(conn, "spec", "строка спецификации")
    computed = Event()
    resume = Event()

    def passages(texts):
        vectors = [vector() for _ in texts]
        computed.set()
        assert resume.wait(5)
        return vectors

    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(passages=passages))
    with ThreadPoolExecutor(max_workers=1) as threads:
        job = threads.submit(search_index.backfill)
        try:
            assert computed.wait(5)
            with connection() as conn:
                search.activate_revision(conn, "new")
                fragments = search.pending(conn, "new", 10, None)
                assert search.write_batch(conn, search.require_revision(conn, "new"), fragments, [vector()]) == 1
                if reactivate:
                    search.activate_revision(conn, MODEL)
        finally:
            resume.set()
        with pytest.raises(embeddings.EmbeddingError, match="(?i)ревизи"):
            job.result(10)

    with connection() as conn:
        assert conn.execute("SELECT embedding_model FROM document_fragments").fetchone() == ("new",)


def test_api_rechecks_active_revision_after_computing_query(indexed_database, monkeypatch):
    with connection() as conn:
        save_fragment(conn, "spec", "чайник гарантия", article="KTL-1700")

    def query(_text):
        with connection() as conn:
            search.activate_revision(conn, "new")
        return vector()

    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(query=query))
    with TestClient(app) as client:
        assert client.get("/search", params={"q": "чайник", "mode": "hybrid"}).status_code == 503
        assert client.get("/search", params={"q": "чайник", "mode": "semantic"}).status_code == 503
        for text, mode in (("чайник", "keyword"), ("KTL-1700", "hybrid")):
            response = client.get("/search", params={"q": text, "mode": mode})
            assert response.status_code == 200 and [row["id"] for row in response.json()] == ["spec:1"]
        monkeypatch.setattr(embeddings, "model_version", lambda: "new")
        assert client.get("/search", params={"q": "чайник", "mode": "semantic"}).json() == []
        assert [row["id"] for row in client.get("/search", params={"q": "чайник"}).json()] == ["spec:1"]


def test_semantic_finds_current_vectors_in_a_mixed_hnsw_index(indexed_database, monkeypatch):
    plans = []
    original_search = search._search

    def explain(conn, query, params):
        plans.append("\n".join(row[0] for row in conn.execute(sql.SQL("EXPLAIN ") + query, params)))
        return original_search(conn, query, params)

    monkeypatch.setattr(search, "_search", explain)
    with connection() as conn:
        for article in ("old", MODEL):
            save_fragment(conn, article, "строка спецификации")
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO document_fragments (
                    document_id, ordinal, content, page, page_kind, section, location, embedding, embedding_model
                )
                VALUES (%s, %s, 'строка спецификации', 1, 'logical', 'Спецификация', '{}', %s::vector, %s)
                """,
                [("old", i, search.vector_parameter(vector(1, i / 6000)), "old") for i in range(2, 602)]
                + [(MODEL, i, search.vector_parameter(vector(0.9, 0.4)), MODEL) for i in range(2, 5)],
            )
        conn.execute("ANALYZE document_fragments")
        conn.execute("SET enable_seqscan = off")
        conn.execute("SET enable_sort = off")
        conn.execute("SET hnsw.iterative_scan = off")
        try:
            hits = search.semantic(conn, vector(), MODEL, search.Filters(), 3)
            conn.execute(
                "UPDATE document_fragments SET embedding = %s::vector, embedding_model = %s WHERE embedding_model = 'old'",
                (search.vector_parameter(vector(0, 1)), MODEL),
            )
            after_backfill = search.semantic(conn, vector(), MODEL, search.Filters(), 3)
        finally:
            conn.execute("RESET enable_seqscan")
            conn.execute("RESET enable_sort")
            conn.execute("RESET hnsw.iterative_scan")
    assert {hit.id for hit in hits} == {f"{MODEL}:{i}" for i in range(2, 5)}
    assert "document_fragments_embedding_hnsw" not in plans[0]
    assert "document_fragments_embedding_hnsw" in plans[1]
    assert after_backfill == hits


def test_backfill_commits_batches_and_resumes_after_failure(indexed_database, monkeypatch):
    with connection() as conn:
        save_fragment(conn, "a", "Первый фрагмент")
        save_fragment(conn, "b", "Следующий фрагмент")
        search.activate_revision(conn, "old-version")
        fragments = search.pending(conn, "old-version", 10, "a")
        assert search.write_batch(conn, search.require_revision(conn, "old-version"), fragments, [vector()]) == 1
        search.activate_revision(conn, MODEL)
    monkeypatch.setattr(settings, "embedding_batch_size", 1)

    def interrupted(texts):
        if texts == ["Следующий фрагмент"]:
            raise embeddings.EmbeddingError("Контрольный сбой")
        return [vector()]

    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(passages=interrupted))

    with pytest.raises(embeddings.EmbeddingError, match="Контрольный"):
        search_index.backfill()
    with connection() as conn:
        assert [part.document_id for part in search.pending(conn, MODEL, 10, None)] == ["b"]
        assert conn.execute(
            "SELECT embedding_model FROM document_fragments WHERE document_id = 'a'"
        ).fetchone() == (MODEL,)

    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(passages=lambda texts: [vector() for _ in texts]))
    assert search_index.backfill() == 1
    assert search_index.backfill() == 0


def test_concurrent_backfill_writes_one_vector_per_fragment(indexed_database, monkeypatch):
    with connection() as conn:
        save_fragment(conn, "shared", "Один фрагмент")
    barrier = Barrier(2, timeout=5)

    def passages(texts):
        assert texts == ["Один фрагмент"]
        barrier.wait()
        return [vector()]

    monkeypatch.setattr(embeddings, "encoder", lambda: SimpleNamespace(passages=passages))
    with ThreadPoolExecutor(max_workers=2) as threads:
        whole_database = threads.submit(search_index.backfill)
        only_document = threads.submit(search_index.backfill, "shared")
        assert sorted([whole_database.result(10), only_document.result(10)]) == [0, 1]

    with connection() as conn:
        assert conn.execute(
            "SELECT count(*) FROM document_fragments WHERE embedding IS NOT NULL AND embedding_model = %s",
            (MODEL,),
        ).fetchone() == (1,)


@pytest.mark.parametrize("invalid", ([0.0], vector(0.0, 0.0), vector(float("nan"))))
def test_invalid_vectors_are_rejected_before_sql(invalid):
    with pytest.raises(embeddings.EmbeddingError):
        search.vector_parameter(invalid)
