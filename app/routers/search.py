"""Поиск сохранённых фрагментов с оценкой и координатами источника."""
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from app.core.db import connection
from app.repositories import search
from app.schemas.search import SearchHit, SearchMode
from app.services import embeddings

router = APIRouter(tags=["search"])
_TEXT_PATTERN = r"^[^\x00]*$"


@router.get("/search", response_model=list[SearchHit])
def find_fragments(
    q: Annotated[str, Query(min_length=1, max_length=1000, pattern=_TEXT_PATTERN)],
    mode: SearchMode = "hybrid",
    limit: Annotated[int, Query(ge=1, le=50)] = 5,
    document_id: Annotated[str | None, Query(min_length=1, max_length=100, pattern=_TEXT_PATTERN)] = None,
    brand: Annotated[str | None, Query(min_length=1, max_length=255, pattern=_TEXT_PATTERN)] = None,
    article: Annotated[str | None, Query(min_length=1, max_length=255, pattern=_TEXT_PATTERN)] = None,
) -> list[SearchHit]:
    text = q.strip()
    if not text:
        raise HTTPException(422, "Поисковый запрос пуст")
    filters = search.Filters(document_id=document_id, brand=brand, article=article)
    try:
        if mode == "keyword":
            with connection() as conn:
                return search.keyword(conn, text, filters, limit)
        if mode == "hybrid":
            with connection() as conn:
                exact = search.exact_article(conn, text, filters, limit)
                if exact is not None:
                    return exact
        version = embeddings.model_version()
        vector = embeddings.encoder().query(text)
        with connection() as conn:
            if mode == "semantic":
                return search.semantic(conn, vector, version, filters, limit)
            return search.hybrid(conn, text, vector, version, filters, limit)
    except embeddings.EmbeddingError as error:
        raise HTTPException(503, str(error)) from error
    except (OperationalError, PoolTimeout) as error:
        raise HTTPException(503, "PostgreSQL недоступен") from error
