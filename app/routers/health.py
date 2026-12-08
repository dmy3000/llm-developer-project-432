from fastapi import APIRouter
from fastapi.responses import JSONResponse
from psycopg import Error
from psycopg.errors import UndefinedTable
from psycopg_pool import PoolTimeout

from app.core.db import connection

router = APIRouter(tags=["health"])


@router.get("/health")
@router.get("/health/live")
def live():
    return {"status": "ok"}


@router.get("/health/ready")
def ready():
    try:
        with connection(timeout=1) as conn:
            row = conn.execute(
                """
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector'
                  AND to_regclass(format('%I.schema_migrations', current_schema())) IS NOT NULL
                  AND to_regclass(format('%I.jobs', current_schema())) IS NOT NULL
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0002_jobs')
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0003_job_workflows')
                  AND to_regclass(format('%I.documents', current_schema())) IS NOT NULL
                  AND to_regclass(format('%I.document_fragments', current_schema())) IS NOT NULL
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0004_documents')
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0005_fragment_search')
                  AND to_regclass(format('%I.embedding_revision', current_schema())) IS NOT NULL
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0006_embedding_revision')
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0007_document_jobs')
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0008_document_decisions')
                  AND to_regclass(format('%I.llm_usage', current_schema())) IS NOT NULL
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0009_llm_usage')
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0010_document_security')
                  AND to_regclass(format('%I.chunks', current_schema())) IS NOT NULL
                  AND to_regclass(format('%I.llm_calls', current_schema())) IS NOT NULL
                  AND EXISTS (SELECT 1 FROM schema_migrations WHERE version = '0011_hexlet_contract')
                """
            ).fetchone()
    except UndefinedTable:
        return JSONResponse(status_code=503, content={"status": "unavailable", "migrated": False})
    except (Error, PoolTimeout):
        return JSONResponse(status_code=503, content={"status": "unavailable", "database": False})
    if row is None:
        return JSONResponse(status_code=503, content={"status": "unavailable", "migrated": False})
    return {"status": "ok", "vector": row[0]}
