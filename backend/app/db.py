"""Database connection handling. The engine is created lazily so the API can start (and report health) without a database."""
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from .config import get_settings

log = logging.getLogger("yieldguard.db")
_engine: Engine | None = None
_factory: sessionmaker[Session] | None = None


class DatabaseUnavailable(RuntimeError):
    """No database is configured or it cannot be reached."""


def configure(url: str | None) -> None:
    """(Re)build the engine. Tests call this with their own URL."""
    global _engine, _factory
    if _engine is not None:
        _engine.dispose()
    connect_args = {"connect_timeout": 3} if url and "psycopg" in url else {}
    _engine = create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, connect_args=connect_args, future=True) if url else None
    _factory = sessionmaker(_engine, expire_on_commit=False) if _engine else None


def get_engine() -> Engine | None:
    if _engine is None and _factory is None and get_settings().database_url:
        configure(get_settings().database_url)
    return _engine


def get_session() -> Iterator[Session]:
    """FastAPI dependency. Raises DatabaseUnavailable when there is no database; handlers map that to HTTP 503."""
    if get_engine() is None or _factory is None:
        raise DatabaseUnavailable("The database is not configured.")
    session = _factory()
    try:
        yield session
    finally:
        session.close()


def database_state() -> str:
    """'connected' | 'unconfigured' | 'unreachable' (actual round trip, not just a TCP connect)."""
    engine = get_engine()
    if engine is None:
        return "unconfigured"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return "connected"
    except Exception:  # noqa: BLE001
        log.warning("database health check failed", exc_info=False)
        return "unreachable"


@contextmanager
def session_scope() -> Iterator[Session]:
    """Session for code that runs outside a request dependency (startup sync, best-effort writes)."""
    if get_engine() is None or _factory is None:
        raise DatabaseUnavailable("The database is not configured.")
    session = _factory()
    try:
        yield session
    finally:
        session.close()
