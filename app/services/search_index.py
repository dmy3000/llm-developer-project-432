"""Досчёт векторов пачками после разбора или по отдельной команде."""
from app.core.config import settings
from app.core.db import connection
from app.core.logging import get_logger
from app.repositories import search
from app.services import embeddings
from app.services.embeddings import EmbeddingError

log = get_logger(__name__)


def backfill(document_id: str | None = None) -> int:
    version = embeddings.model_version()
    with connection() as conn:
        revision = search.require_revision(conn, version)
    total = 0
    while True:
        with connection() as conn:
            if search.require_revision(conn, version) != revision:
                raise EmbeddingError("Активная ревизия менялась во время досчёта эмбеддингов")
            fragments = search.pending(conn, version, settings.embedding_batch_size, document_id)
        if not fragments:
            return total
        vectors = embeddings.encoder().passages([item.content for item in fragments])
        with connection() as conn:
            written = search.write_batch(conn, revision, fragments, vectors)
        total += written
        log.info("embedding_batch_saved", document_id=document_id, written=written, total=total)
