"""Гибридный поиск в отдельной операции с PostgreSQL."""
from app.core.db import connection
from app.repositories.chunks import search_hybrid


def retrieve(query: str, doc_ids: list[str] | None = None, *, top_k: int | None = None) -> list[dict]:
    with connection() as conn:
        return search_hybrid(conn, query, doc_ids=doc_ids, top_k=top_k)
