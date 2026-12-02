"""Локальная подготовка модели и идемпотентный досчёт эмбеддингов."""
import argparse

from app.core.db import close_pool, connection
from app.core.logging import setup_logging
from app.repositories import search
from app.services import embeddings
from app.services.search_index import backfill


def main() -> None:
    parser = argparse.ArgumentParser(description="Досчитать эмбеддинги разобранных документов")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--download", action="store_true", help="Скачать зафиксированную ревизию модели")
    action.add_argument("--activate", action="store_true", help="Активировать локальную ревизию для поиска и досчёта")
    parser.add_argument("--document-id", help="Ограничить досчёт одним документом")
    args = parser.parse_args()
    if args.download:
        embeddings.download_model()
        print(f"Модель сохранена в {embeddings.model_path()}")
        return
    setup_logging()
    try:
        if args.activate:
            if args.document_id is not None:
                parser.error("--document-id применяется только при досчёте")
            model = embeddings.model_version()
            search.vector_parameter(embeddings.encoder().query("проверка модели"))
            with connection() as conn:
                search.activate_revision(conn, model)
            print(f"Активная ревизия: {model}")
        else:
            count = backfill(args.document_id)
            print(f"Записано эмбеддингов: {count}")
    except embeddings.EmbeddingError as error:
        parser.exit(1, f"{error}\n")
    finally:
        close_pool()


if __name__ == "__main__":
    main()
