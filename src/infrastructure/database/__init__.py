"""
Database Infrastructure
=======================

Manages database connections, session lifecycle, and engine configuration.

Supports PostgreSQL (asyncpg) and SQLite (aiosqlite) so the service desk
can run self-hosted without extra infrastructure.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from src.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""
    pass


_engine: AsyncEngine | None = None
_session_maker: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Get the database engine, raising if it has not been initialized."""
    global _engine
    if _engine is None:
        raise RuntimeError("Database engine not initialized. Call init_database() first.")
    return _engine


def _normalize_url(database_url: str) -> str:
    """Normalize connection URLs for the async drivers we support."""
    url = database_url.replace("sslmode=", "ssl=")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if "neon.tech" in url and "ssl=" not in url:
        url += ("&" if "?" in url else "?") + "ssl=require"
    if url.startswith("sqlite:///"):
        url = url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    import os
    if os.getenv("VERCEL") and url.startswith("sqlite"):
        url = "sqlite+aiosqlite:////tmp/aigenius.db"
    return url


def init_database() -> AsyncEngine:
    """Initialize the database engine and session maker."""
    global _engine, _session_maker

    database_url = _normalize_url(settings.database_url)
    engine_kwargs: dict = {"echo": settings.debug}

    if database_url.startswith("sqlite"):
        # Ensure the parent directory exists for file-backed SQLite.
        if ":///" in database_url and not database_url.endswith(":memory:"):
            db_path = database_url.split(":///", 1)[1]
            if db_path and db_path != ":memory:":
                Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        engine_kwargs["connect_args"] = {"check_same_thread": False}
    else:
        engine_kwargs["pool_size"] = settings.db_pool_size
        engine_kwargs["max_overflow"] = settings.db_max_overflow
        engine_kwargs["pool_pre_ping"] = True

    _engine = create_async_engine(database_url, **engine_kwargs)
    _session_maker = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )
    return _engine


async def close_database() -> None:
    """Close the database engine and dispose of connections."""
    global _engine, _session_maker
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_maker = None


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield a request-scoped session and commit on success."""
    global _session_maker
    if _session_maker is None:
        raise RuntimeError("Database not initialized. Call init_database() first.")

    async with _session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def get_session_context() -> AsyncGenerator[AsyncSession, None]:
    """Async context manager for background tasks and scripts."""
    global _session_maker
    if _session_maker is None:
        raise RuntimeError("Database not initialized. Call init_database() first.")

    async with _session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def create_tables() -> None:
    """Create all database tables. Development helper; production should migrate."""
    # Import models so they are registered on Base.metadata.
    from src.sla.infrastructure import models as sla_models  # noqa: F401
    from src.triage.infrastructure import models as triage_models  # noqa: F401
    from src.desk import models as desk_models  # noqa: F401

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_ticket_columns)


def _ensure_ticket_columns(sync_conn) -> None:
    """Add unified-ticket columns when an older tickets table already exists."""
    from sqlalchemy import inspect, text

    inspector = inspect(sync_conn)
    if "tickets" not in inspector.get_table_names():
        return

    existing = {col["name"] for col in inspector.get_columns("tickets")}
    additions = {
        "organization_id": "CHAR(36)",
        "number": "INTEGER",
        "desk_id": "CHAR(36)",
        "request_type_id": "CHAR(36)",
        "requester_id": "CHAR(36)",
        "assignee_id": "CHAR(36)",
        "team_id": "CHAR(36)",
        "category": "VARCHAR(120)",
        "subcategory": "VARCHAR(120)",
        "custom_fields": "JSON",
        "workload_points": "INTEGER DEFAULT 2",
        "assignment_state": "VARCHAR(40) DEFAULT 'unassigned'",
        "assignment_explanation": "TEXT",
        "accepted_at": "TIMESTAMP",
        "acceptance_deadline": "TIMESTAMP",
        "response_due_at": "TIMESTAMP",
        "resolution_due_at": "TIMESTAMP",
        "language": "VARCHAR(16)",
        "duplicate_of_id": "CHAR(36)",
        "parent_id": "CHAR(36)",
        "satisfaction_score": "INTEGER",
        "resolution_summary": "TEXT",
        "ai_recommendation": "JSON",
        "required_skills": "JSON",
        "confidential": "BOOLEAN DEFAULT 0",
    }
    for name, ddl in additions.items():
        if name not in existing:
            sync_conn.execute(text(f"ALTER TABLE tickets ADD COLUMN {name} {ddl}"))
