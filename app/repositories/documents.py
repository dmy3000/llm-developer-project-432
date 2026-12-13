"""Оригиналы, состояния и фрагменты документов в PostgreSQL."""
from hashlib import sha256
from uuid import uuid4

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.schemas.documents import DocumentAccepted, DocumentOut
from app.services.documents.common import DocumentFormat, Fragment


def reserve(conn: Connection, filename: str, kind: DocumentFormat, data: bytes) -> DocumentAccepted:
    digest = sha256(data).hexdigest()
    with conn.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(
            """
            INSERT INTO documents (id, sha256, filename, format, original)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (sha256) DO NOTHING
            RETURNING id, status
            """,
            (uuid4().hex, digest, filename, kind, data),
        ).fetchone()
        if row is None:
            row = cursor.execute("SELECT id, status FROM documents WHERE sha256 = %s", (digest,)).fetchone()
    if row is None:
        raise LookupError("Сохранённый документ отсутствует")
    return DocumentAccepted.model_validate(row)


def get(conn: Connection, document_id: str) -> DocumentOut | None:
    return next(iter(get_many(conn, [document_id])), None)


def get_many(conn: Connection, document_ids: list[str]) -> list[DocumentOut]:
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            """
            SELECT id, filename, status, error,
                   (SELECT count(*) FROM document_fragments WHERE document_id = documents.id) AS fragment_count
            FROM documents WHERE id = ANY(%s) ORDER BY id
            """,
            (document_ids,),
        ).fetchall()
    return [DocumentOut.model_validate(row) for row in rows]


def search_headings(conn: Connection, document_ids: list[str], fragment_ids: tuple[str, ...] | None = None) -> list[str]:
    rows = conn.execute(
        """
        SELECT d.filename, f.section, left(f.content, 180)
        FROM document_fragments f JOIN documents d ON d.id = f.document_id
        WHERE d.status = 'indexed' AND d.id = ANY(%s) AND f.ordinal <= 2
          AND (%s::text[] IS NULL OR f.document_id || ':' || f.ordinal = ANY(%s))
        ORDER BY d.filename, d.id, f.ordinal
        """,
        (document_ids, list(fragment_ids) if fragment_ids is not None else None, list(fragment_ids or ())),
    )
    return list(dict.fromkeys(
        " ".join(dict.fromkeys((filename.rsplit(".", 1)[0].replace("_", " "), section, excerpt)))
        for filename, section, excerpt in rows
    ))


def matching_word_forms(conn: Connection, values: list[str], quotes: list[str]) -> list[bool]:
    return [row[0] for row in conn.execute(
        """
        SELECT to_tsvector('russian', quote) @@ phraseto_tsquery('russian', value)
        FROM unnest(%s::text[], %s::text[]) WITH ORDINALITY AS pairs(value, quote, position)
        ORDER BY position
        """,
        (values, quotes),
    )]


def start_processing(conn: Connection, document_id: str) -> tuple[DocumentFormat, bytes] | None:
    row = conn.execute(
        """
        UPDATE documents SET status = 'processing', updated_at = now()
        WHERE id = %s AND status IN ('pending', 'processing')
        RETURNING format, original
        """,
        (document_id,),
    ).fetchone()
    if row is not None:
        return row
    if conn.execute("SELECT 1 FROM documents WHERE id = %s", (document_id,)).fetchone() is None:
        raise LookupError("Документ для обработки отсутствует")
    return None


def publish(conn: Connection, document_id: str, fragments: list[Fragment]) -> None:
    if not fragments:
        raise ValueError("Для индексации нужен хотя бы один фрагмент")
    with conn.transaction(), conn.cursor() as cursor:
        row = cursor.execute(
            "SELECT status FROM documents WHERE id = %s FOR UPDATE",
            (document_id,),
        ).fetchone()
        if row is None:
            raise LookupError("Документ для индексации отсутствует")
        if row[0] != "processing":
            return
        cursor.executemany(
            """
            INSERT INTO document_fragments
                (document_id, ordinal, content, page, page_kind, section, location, article, brand)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (document_id, ordinal, fragment.content, fragment.page, fragment.page_kind,
                 fragment.section, Jsonb(fragment.location), fragment.article, fragment.brand)
                for ordinal, fragment in enumerate(fragments, 1)
            ],
        )
        cursor.execute(
            "UPDATE documents SET status = 'indexed', updated_at = now() WHERE id = %s",
            (document_id,),
        )


def record_error(conn: Connection, document_id: str, status: str, message: str) -> None:
    conn.execute(
        """
        UPDATE documents SET status = %s, error = %s, updated_at = now()
        WHERE id = %s AND status IN ('pending', 'processing')
        """,
        (status, message, document_id),
    )


def evaluation_fragments(conn: Connection, document_id: str) -> dict[str, dict]:
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            """
            SELECT f.document_id || ':' || f.ordinal AS id, f.document_id, d.filename, f.content,
                   f.page, f.page_kind, f.section, f.location, f.article
            FROM document_fragments f JOIN documents d ON d.id = f.document_id
            WHERE f.document_id = %s
            """,
            (document_id,),
        )
        return {row["id"]: row for row in rows}
