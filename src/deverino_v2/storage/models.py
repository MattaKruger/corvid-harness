"""SQLAlchemy 2.0 ORM models — the table mapping for the Postgres blackboard.

The schema is created by Alembic migrations (``migrations/``); these models are
the ORM mapping used for reads/writes, not the DDL source of truth. JSONB on
Postgres (the dialect-aware :data:`JSONB` type).
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, Integer, String, Text, func
from sqlalchemy import JSON
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# JSONB on Postgres, JSON on everything else (SQLite for tests). The old harness
# used the same dialect-variant trick; it keeps one model set portable across both.
_Json = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for the blackboard tables."""


class EventRow(Base):
    __tablename__ = "events"

    offset: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    type: Mapped[str] = mapped_column(String(64), index=True)
    event_id: Mapped[str] = mapped_column(Text)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict] = mapped_column(_Json)


class ProjectionSnapshotRow(Base):
    __tablename__ = "projection_snapshots"

    name: Mapped[str] = mapped_column(Text, primary_key=True)
    last_offset: Mapped[int] = mapped_column(BigInteger)
    snapshot: Mapped[dict] = mapped_column(_Json)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SessionRow(Base):
    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32))
    objective: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DurableStateRow(Base):
    __tablename__ = "durable_state"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload: Mapped[dict] = mapped_column(_Json)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SharedMemoryRow(Base):
    __tablename__ = "shared_memory"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    key: Mapped[str] = mapped_column(String(255))
    payload: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


__all__ = [
    "Base",
    "EventRow",
    "ProjectionSnapshotRow",
    "SessionRow",
    "DurableStateRow",
    "SharedMemoryRow",
]
