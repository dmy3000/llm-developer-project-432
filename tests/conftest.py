import os
import sys
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.core.db import close_pool


@pytest.fixture
def database(monkeypatch):
    database_url = os.getenv("HEXLET_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Для интеграционных тестов нужен HEXLET_TEST_DATABASE_URL")

    schema = f"test_hexlet_{uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            url = make_conninfo(database_url, options=f"-c search_path={schema},public")
            monkeypatch.setattr(settings, "database_url", url)
            yield url
        finally:
            close_pool()
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
