from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from structlog.contextvars import bound_contextvars

from app.core.db import close_pool, pool
from app.core.logging import get_logger, setup_logging
from app.routers import cards, documents, generate, health, jobs, search, workflows

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    pool()
    try:
        yield
    finally:
        close_pool()


app = FastAPI(title="card-pipeline", lifespan=lifespan)


@app.middleware("http")
async def identify_request(request: Request, call_next):
    request_id = uuid4().hex
    with bound_contextvars(request_id=request_id):
        response = await call_next(request)
        route = request.scope.get("route")
        log.info("http_request_finished", method=request.method,
                 route=route.path if route else None, status=response.status_code)
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(cards.router)
app.include_router(jobs.router)
app.include_router(generate.router)
app.include_router(workflows.router)
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(search.router)
