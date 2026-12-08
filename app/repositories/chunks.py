"""Поиск по контракту chunks с раздельными семантическими индексами."""
from math import isfinite

from psycopg import Connection, sql
from psycopg.rows import dict_row

from app.core.config import settings
from app.rag.embedder import embed_query
from app.repositories import search
from app.services.embeddings import EmbeddingError, model_version

DEFAULT_TOP_K = 10
_FILTER = sql.SQL("""
    FROM chunks c JOIN documents d ON d.id = c.doc_id
    WHERE d.status = 'indexed' AND (%(docs)s::text[] IS NULL OR c.doc_id = ANY(%(docs)s))
""")
_FIELDS = sql.SQL("c.id AS chunk_id, c.text, c.metadata, d.filename")


def search_vector(conn: Connection, query: str, *, top_k=None, doc_ids=None, threshold=None) -> list[dict]:
    limit = DEFAULT_TOP_K if top_k is None else top_k
    if limit <= 0 or doc_ids == [] or not query.strip():
        return []
    values = embed_query(query)
    cutoff = settings.search_semantic_threshold if threshold is None else threshold
    if len(values) == search.INDEX_DIMENSIONS:
        filters = search.Filters(document_ids=tuple(doc_ids) if doc_ids is not None else None,
                                 semantic_threshold=cutoff)
        hits = search.semantic(conn, values, model_version(), filters, limit)
        statement = sql.SQL("""
            SELECT {fields}, c.doc_id || ':' || (c.ordinal + 1) AS native_id
            FROM chunks c JOIN documents d ON d.id = c.doc_id
            WHERE c.doc_id || ':' || (c.ordinal + 1) = ANY(%s)
        """).format(fields=_FIELDS)
        with conn.cursor(row_factory=dict_row) as cursor:
            rows = {row.pop("native_id"): row for row in cursor.execute(statement, ([hit.id for hit in hits],))}
        return [{**rows[hit.id], "score": hit.score} for hit in hits if hit.id in rows]
    if len(values) != settings.embed_dim or not all(isfinite(x) for x in values) or not any(values):
        raise EmbeddingError("Некорректный вектор для поиска по chunks")
    params = {"docs": doc_ids, "vector": "[" + ",".join(str(float(x)) for x in values) + "]",
              "threshold": cutoff, "limit": limit}
    statement = sql.SQL("""
        SELECT {fields}, 1 - (c.embedding <=> %(vector)s::vector) AS score
        {filters} AND c.embedding IS NOT NULL
          AND c.embedding <=> %(vector)s::vector <= 1 - %(threshold)s
        ORDER BY c.embedding <=> %(vector)s::vector, c.id
        LIMIT %(limit)s
    """).format(fields=_FIELDS, filters=_FILTER)
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(statement, params).fetchall()


def search_fts(conn: Connection, query: str, *, top_k=None, doc_ids=None) -> list[dict]:
    limit = DEFAULT_TOP_K if top_k is None else top_k
    if limit <= 0 or doc_ids == [] or not query.strip():
        return []
    statement = sql.SQL("""
        SELECT {fields}, ts_rank_cd(c.tsv, plainto_tsquery('russian', %(query)s))::float8 AS score
        {filters} AND c.tsv @@ plainto_tsquery('russian', %(query)s)
        ORDER BY score DESC, c.id
        LIMIT %(limit)s
    """).format(fields=_FIELDS, filters=_FILTER)
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(statement, {"docs": doc_ids, "query": query, "limit": limit}).fetchall()


def search_hybrid(conn: Connection, query: str, *, top_k=None, doc_ids=None, threshold=None) -> list[dict]:
    limit = DEFAULT_TOP_K if top_k is None else top_k
    if limit <= 0:
        return []
    lexical = search_fts(conn, query, top_k=limit * 2, doc_ids=doc_ids)
    try:
        semantic = search_vector(conn, query, top_k=limit * 2, doc_ids=doc_ids, threshold=threshold)
    except EmbeddingError:
        if not lexical:
            raise
        return lexical[:limit]
    merged = {}
    for ranking in (semantic, lexical):
        for rank, item in enumerate(ranking, 1):
            row = merged.setdefault(item["chunk_id"], {**item, "score": 0.0})
            row["score"] += 1 / (60 + rank)
    return sorted(merged.values(), key=lambda row: (-row["score"], row["chunk_id"]))[:limit]


def get_chunks_by_ids(conn: Connection, ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    statement = sql.SQL("""
        SELECT {fields} FROM chunks c JOIN documents d ON d.id = c.doc_id
        WHERE d.status = 'indexed' AND c.id = ANY(%s)
    """).format(fields=_FIELDS)
    with conn.cursor(row_factory=dict_row) as cursor:
        return {row["chunk_id"]: row for row in cursor.execute(statement, (ids,))}
