"""Соединения с PostgreSQL на время операции."""
from contextlib import contextmanager
from threading import Lock

from psycopg_pool import ConnectionPool

from app.core.config import settings

_pool_lock = Lock()
_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ConnectionPool(
                settings.database_url,
                kwargs={"autocommit": True, "connect_timeout": 3},
                min_size=1,
                max_size=6,
                timeout=5,
                check=ConnectionPool.check_connection,
                open=False,
            )
            _pool.open(wait=False)
        return _pool


def close_pool() -> None:
    global _pool
    with _pool_lock:
        current, _pool = _pool, None
    if current is not None:
        current.close()


@contextmanager
def connection(timeout: float | None = None):
    with pool().connection(timeout=timeout) as conn:
        yield conn
