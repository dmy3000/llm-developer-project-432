"""Досчёт эмбеддингов и три способа поиска фрагментов в PostgreSQL."""
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite

from psycopg import Connection, sql
from psycopg.rows import dict_row

from app.core.config import settings
from app.schemas.search import SearchHit
from app.services.embeddings import EmbeddingError

INDEX_DIMENSIONS = 384

_FILTER = sql.SQL("""
    FROM document_fragments f JOIN documents d ON d.id = f.document_id
    WHERE d.status = 'indexed'
      AND (%(document_id)s::text IS NULL OR f.document_id = %(document_id)s)
      AND (%(document_ids)s::text[] IS NULL OR f.document_id = ANY(%(document_ids)s))
      AND (%(fragment_ids)s::text[] IS NULL OR f.document_id || ':' || f.ordinal = ANY(%(fragment_ids)s))
      AND (%(article)s::text IS NULL OR upper(f.article) = upper(%(article)s))
      AND (%(brand)s::text IS NULL OR upper(f.brand) = upper(%(brand)s))
      AND (%(section)s::text IS NULL OR f.section = %(section)s)
      AND (%(page)s::integer IS NULL OR f.page = %(page)s)
""")
_SEMANTIC = sql.SQL("""
    SELECT document_id, ordinal, 1 - distance AS score, false AS exact_article
    FROM (
        SELECT f.document_id, f.ordinal, f.embedding <=> %(vector)s::vector AS distance
        {filters}
          AND f.embedding_model = %(model)s AND f.embedding IS NOT NULL
        ORDER BY (f.embedding <=> %(vector)s::vector){exact}
        LIMIT %(candidate_limit)s
    ) nearest
    WHERE 1 - distance >= %(semantic_threshold)s
""")
_ARTICLE = sql.SQL("""
    SELECT f.document_id, f.ordinal, 1.0::float8 AS score,
           ts_rank_cd(f.search_vector, plainto_tsquery('russian', %(text)s)) AS relevance
    {filters}
      AND upper(f.article) = upper(%(text)s)
""")
_KEYWORD = sql.SQL("""
    SELECT document_id, ordinal, score, exact_article
    FROM (
        SELECT f.document_id, f.ordinal,
               CASE WHEN upper(f.article) = upper(%(text)s) THEN 1.0 ELSE 0.0 END
                   + ts_rank_cd(f.search_vector, plainto_tsquery('russian', %(text)s))::float8 AS score,
               coalesce(upper(f.article) = upper(%(text)s), false) AS exact_article
        {filters}
          AND (f.search_vector @@ plainto_tsquery('russian', %(text)s) OR upper(f.article) = upper(%(text)s))
    ) matched
    WHERE exact_article OR score >= %(keyword_threshold)s
    ORDER BY exact_article DESC, score DESC, document_id, ordinal
    LIMIT %(candidate_limit)s
""")
_HYBRID = sql.SQL("""
    SELECT document_id, ordinal, sum(weight)::float8 AS score, bool_or(exact_article) AS exact_article
    FROM (
        SELECT document_id, ordinal, exact_article,
               1.0 / (60 + row_number() OVER (ORDER BY score DESC, document_id, ordinal)) AS weight
        FROM semantic
        UNION ALL
        SELECT document_id, ordinal, exact_article,
               1.0 / (60 + row_number() OVER (ORDER BY exact_article DESC, score DESC, document_id, ordinal)) AS weight
        FROM keyword
    ) ranked
    GROUP BY document_id, ordinal
""")
_PROJECTION = sql.SQL("""
    SELECT f.document_id || ':' || f.ordinal AS id, f.document_id, d.filename, f.ordinal,
           f.content, r.score, f.page, f.page_kind, f.section, f.location, f.article, f.brand
    FROM results r
    JOIN document_fragments f USING (document_id, ordinal)
    JOIN documents d ON d.id = f.document_id
    ORDER BY {order}, r.document_id, r.ordinal
    LIMIT %(limit)s
""")
_RANKED_PROJECTION = _PROJECTION.format(order=sql.SQL("r.exact_article DESC, r.score DESC"))
_ARTICLE_PROJECTION = _PROJECTION.format(order=sql.SQL("r.relevance DESC"))


@dataclass(frozen=True)
class FragmentForEmbedding:
    document_id: str
    ordinal: int
    content: str
    embedding_model: str | None


@dataclass(frozen=True)
class EmbeddingRevision:
    model: str
    activation: int


@dataclass(frozen=True)
class Filters:
    document_id: str | None = None
    brand: str | None = None
    article: str | None = None
    document_ids: tuple[str, ...] | None = None
    fragment_ids: tuple[str, ...] | None = None
    semantic_threshold: float | None = None
    section: str | None = None
    page: int | None = None


def vector_parameter(values: list[float]) -> str:
    if settings.embedding_dimensions != INDEX_DIMENSIONS:
        raise EmbeddingError(f"Миграция индекса рассчитана на векторы размерности {INDEX_DIMENSIONS}")
    if len(values) != INDEX_DIMENSIONS or not all(isfinite(x) for x in values) or not any(values):
        raise EmbeddingError("Некорректный вектор для индекса")
    return "[" + ",".join(str(float(x)) for x in values) + "]"


def activate_revision(conn: Connection, model: str) -> None:
    result = conn.execute(
        """
        UPDATE embedding_revision
        SET activation = activation + (revision IS DISTINCT FROM %s)::integer, revision = %s
        WHERE singleton
        """,
        (model, model),
    )
    if result.rowcount != 1:
        raise EmbeddingError("В PostgreSQL отсутствует запись об активной ревизии")


def require_revision(conn: Connection, model: str, *, lock: bool = False) -> EmbeddingRevision:
    statement = sql.SQL("SELECT revision, activation FROM embedding_revision WHERE singleton")
    if lock:
        statement += sql.SQL(" FOR UPDATE")
    row = conn.execute(statement).fetchone()
    if row is None:
        raise EmbeddingError("В PostgreSQL отсутствует запись об активной ревизии")
    if row[0] is None:
        raise EmbeddingError("Активируйте локальную модель командой python -m app.index_embeddings --activate")
    if row[0] != model:
        raise EmbeddingError("Ревизия локальной модели отличается от активной в PostgreSQL")
    return EmbeddingRevision(*row)


def pending(conn: Connection, model: str, limit: int, document_id: str | None) -> list[FragmentForEmbedding]:
    rows = conn.execute(
        """
        SELECT f.document_id, f.ordinal, f.content, f.embedding_model
        FROM document_fragments f JOIN documents d ON d.id = f.document_id
        WHERE d.status = 'indexed' AND f.embedding_model IS DISTINCT FROM %s
          AND (%s::text IS NULL OR f.document_id = %s)
        ORDER BY f.document_id, f.ordinal LIMIT %s
        """,
        (model, document_id, document_id, limit),
    ).fetchall()
    return [FragmentForEmbedding(*row) for row in rows]


def write_batch(
    conn: Connection, revision: EmbeddingRevision, fragments: list[FragmentForEmbedding], vectors: list[list[float]],
) -> int:
    entries = [
        (
            vector_parameter(vector), revision.model, fragment.document_id, fragment.ordinal,
            fragment.embedding_model, revision.model,
        )
        for fragment, vector in zip(fragments, vectors, strict=True)
    ]
    with conn.transaction(), conn.cursor() as cursor:
        if require_revision(conn, revision.model, lock=True) != revision:
            raise EmbeddingError("Активная ревизия менялась во время досчёта эмбеддингов")
        cursor.executemany(
            """
            UPDATE document_fragments SET embedding = %s::vector, embedding_model = %s
            WHERE document_id = %s AND ordinal = %s AND embedding_model IS NOT DISTINCT FROM %s
              AND embedding_model IS DISTINCT FROM %s
            """,
            entries,
        )
        return cursor.rowcount


def _params(filters: Filters, limit: int) -> dict:
    return {
        "document_id": filters.document_id, "brand": filters.brand, "article": filters.article,
        "section": filters.section, "page": filters.page,
        "document_ids": list(filters.document_ids) if filters.document_ids is not None else None,
        "fragment_ids": list(filters.fragment_ids) if filters.fragment_ids is not None else None,
        "limit": limit, "candidate_limit": min(max(limit * 4, 20), 200),
        "semantic_threshold": (settings.search_semantic_threshold if filters.semantic_threshold is None
                               else filters.semantic_threshold),
        "keyword_threshold": settings.search_keyword_threshold,
    }


def _needs_exact_search(conn: Connection, model: str, filters: Filters) -> bool:
    if filters.document_ids is not None or any((filters.document_id, filters.brand, filters.article,
                                                filters.section, filters.page)):
        return True
    return conn.execute(
        "SELECT EXISTS (SELECT 1 FROM document_fragments WHERE embedding_model <> %s)",
        (model,),
    ).fetchone()[0]


def document_articles(conn: Connection, document_ids: list[str]) -> list[str]:
    return [row[0] for row in conn.execute(
        """
        SELECT DISTINCT f.article FROM document_fragments f JOIN documents d ON d.id = f.document_id
        WHERE d.status = 'indexed' AND f.document_id = ANY(%s) AND f.article IS NOT NULL AND f.article <> ''
        ORDER BY f.article
        """,
        (document_ids,),
    )]


def source_contents(
    conn: Connection, document_ids: list[str], fragment_ids: list[str], article: str | None = None,
) -> dict[str, str]:
    return dict(conn.execute(
        """
        SELECT f.document_id || ':' || f.ordinal AS fragment_id, f.content
        FROM document_fragments f JOIN documents d ON d.id = f.document_id
        WHERE d.status = 'indexed' AND f.document_id = ANY(%s)
          AND f.document_id || ':' || f.ordinal = ANY(%s)
          AND (%s::text IS NULL OR upper(f.article) = upper(%s))
        """,
        (document_ids, fragment_ids, article, article),
    ))


def screening_fragments(conn: Connection, document_ids: list[str], limit: int) -> list[SearchHit]:
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            """
            SELECT f.document_id || ':' || f.ordinal AS id, f.document_id, d.filename, f.ordinal,
                   f.content, 0.0::float8 AS score, f.page, f.page_kind, f.section, f.location, f.article, f.brand
            FROM document_fragments f JOIN documents d ON d.id = f.document_id
            WHERE d.status = 'indexed' AND f.document_id = ANY(%s)
            ORDER BY f.document_id, f.ordinal LIMIT %s
            """,
            (document_ids, limit),
        ).fetchall()
    return [SearchHit.model_validate(row) for row in rows]


def scoped_power_fragments(conn: Connection, filters: Filters) -> list[SearchHit]:
    query = sql.SQL("""
        SELECT f.document_id || ':' || f.ordinal AS id, f.document_id, d.filename, f.ordinal,
               f.content, 0.0::float8 AS score, f.page, f.page_kind, f.section, f.location, f.article, f.brand
        {filters}
          AND f.search_vector @@ to_tsquery('russian', 'мощность | гарантия | модель | артикул | sku | model')
        ORDER BY f.document_id, f.ordinal
    """).format(filters=_FILTER)
    return _search(conn, query, _params(filters, 0))


def _search(conn: Connection, query: sql.Composable, params: dict) -> list[SearchHit]:
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(query, params).fetchall()
    return [SearchHit.model_validate(row) for row in rows]


@contextmanager
def _read_snapshot(conn: Connection) -> Iterator[None]:
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        yield


def _exact_article(conn: Connection, text: str, filters: Filters, limit: int) -> list[SearchHit] | None:
    known = conn.execute(
        """
        SELECT EXISTS (
            SELECT 1 FROM document_fragments f JOIN documents d ON d.id = f.document_id
            WHERE d.status = 'indexed' AND upper(f.article) = upper(%s)
        )
        """,
        (text,),
    ).fetchone()[0]
    if not known:
        return None
    query = sql.SQL("WITH results AS ({}) ").format(_ARTICLE.format(filters=_FILTER)) + _ARTICLE_PROJECTION
    return _search(conn, query, dict(_params(filters, limit), text=text))


def exact_article(conn: Connection, text: str, filters: Filters, limit: int) -> list[SearchHit] | None:
    with _read_snapshot(conn):
        return _exact_article(conn, text, filters, limit)


def _vector_search(
    conn: Connection, template: sql.SQL, vector: list[float], model: str, filters: Filters, params: dict,
) -> list[SearchHit]:
    require_revision(conn, model)
    use_exact = _needs_exact_search(conn, model, filters)
    if not use_exact:
        # После досчёта HNSW может встретить записи о старых версиях строк.
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
    # Выражение с прибавлением нуля отключает HNSW и ранжирует все подходящие строки.
    exact = sql.SQL(" + 0") if use_exact else sql.SQL("")
    query = template.format(
        semantic=_SEMANTIC.format(filters=_FILTER, exact=exact),
        keyword=_KEYWORD.format(filters=_FILTER),
        hybrid=_HYBRID,
    ) + _RANKED_PROJECTION
    return _search(conn, query, dict(params, vector=vector_parameter(vector), model=model))


def semantic(
    conn: Connection, vector: list[float], model: str, filters: Filters, limit: int,
) -> list[SearchHit]:
    template = sql.SQL("WITH results AS ({semantic}) ")
    with _read_snapshot(conn):
        return _vector_search(conn, template, vector, model, filters, _params(filters, limit))


def keyword(conn: Connection, text: str, filters: Filters, limit: int) -> list[SearchHit]:
    with _read_snapshot(conn):
        exact = _exact_article(conn, text, filters, limit)
        if exact is not None:
            return exact
        query = sql.SQL("WITH results AS ({}) ").format(_KEYWORD.format(filters=_FILTER)) + _RANKED_PROJECTION
        return _search(conn, query, dict(_params(filters, limit), text=text))


def hybrid(
    conn: Connection, text: str, vector: list[float], model: str, filters: Filters, limit: int,
) -> list[SearchHit]:
    template = sql.SQL("WITH semantic AS ({semantic}), keyword AS ({keyword}), results AS ({hybrid}) ")
    with _read_snapshot(conn):
        exact = _exact_article(conn, text, filters, limit)
        if exact is not None:
            return exact
        return _vector_search(conn, template, vector, model, filters, dict(_params(filters, limit), text=text))
