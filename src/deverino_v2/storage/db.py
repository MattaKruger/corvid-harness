"""Async engine + session factory for SQL event storage.

Production uses SQLAlchemy 2.0 async with the ``asyncpg`` dialect driver;
SQLite uses the same adapter in storage contract tests.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


def make_sessionmaker(database_url: str) -> async_sessionmaker[AsyncSession]:
    """Build an async sessionmaker for the configured database URL."""
    engine = create_async_engine(database_url, pool_pre_ping=True)
    return async_sessionmaker(engine, expire_on_commit=False)


__all__ = ["make_sessionmaker"]
