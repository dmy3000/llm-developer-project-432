"""Применение SQL-миграций из db/migrations."""
from pathlib import Path

import psycopg

from app.core.config import settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "db" / "migrations"


def apply_migrations(database_url: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    migrations = sorted(directory.glob("*.sql"))
    if not migrations:
        raise ValueError(f"Миграции не найдены в {directory}")

    applied = []
    with psycopg.connect(database_url) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('card_pipeline_migrations'))")
        exists = conn.execute(
            "SELECT to_regclass(format('%I.schema_migrations', current_schema())) IS NOT NULL"
        ).fetchone()
        versions = set()
        if exists[0]:
            versions = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
        for migration in migrations:
            if migration.stem in versions:
                continue
            conn.execute(migration.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (migration.stem,))
            applied.append(migration.stem)
    return applied


def main() -> None:
    versions = apply_migrations(settings.database_url)
    if versions:
        for version in versions:
            print(f"Применена миграция {version}")
    else:
        print("Новых миграций нет")


if __name__ == "__main__":
    main()
