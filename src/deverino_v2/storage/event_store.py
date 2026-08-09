"""SQL-backed :class:`EventStore` — the durable source of truth.

Dialect-portable: runs against SQLite (tests, via ``aiosqlite``) and Postgres
(prod, via ``asyncpg`` + docker). Implements the same async append/read interface
as :class:`~deverino_v2.events.EventStore` over the ``events`` table.

Offset allocation atomically increments the singleton ``event_log_position``
row in the event insert transaction. PostgreSQL's row lock serializes concurrent
writers; rollback restores the counter. SQLite exercises the same statements.
"""

from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..events.base import BaseEvent, EventEnvelope, deserialize_event
from .models import EventLogPositionRow, EventRow


class SqlEventStore:
    """Append-only event log backed by a SQL store (SQLite or Postgres)."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker
        self._last_offset: int | None = None

    async def append(self, event: BaseEvent) -> EventEnvelope:
        payload = event.model_dump(mode="json")
        async with self._sm() as session:
            stmt = (
                update(EventLogPositionRow)
                .where(EventLogPositionRow.id == 1)
                .values(last_offset=EventLogPositionRow.last_offset + 1)
                .returning(EventLogPositionRow.last_offset)
            )
            offset = await session.scalar(stmt)
            if offset is None:
                raise RuntimeError(
                    "event_log_position row is missing; run Alembic migrations"
                )
            session.add(
                EventRow(
                    offset=offset,
                    type=event.type,
                    event_id=event.event_id,
                    session_id=event.session_id,
                    timestamp=event.timestamp,
                    payload=payload,
                )
            )
            await session.commit()
        self._last_offset = offset
        return EventEnvelope(offset=offset, event=event)

    async def read(self, from_offset: int = 0) -> list[EventEnvelope]:
        async with self._sm() as session:
            stmt = select(EventRow).where(EventRow.offset >= from_offset).order_by(EventRow.offset)
            rows = (await session.execute(stmt)).scalars().all()
        return [EventEnvelope(offset=r.offset, event=deserialize_event(r.payload)) for r in rows]

    @property
    def last_offset(self) -> int | None:
        # Cached on append — the store is the only appender and the harness is
        # single-process. For the true persisted value (e.g. after an external
        # write), use :meth:`last_offset_async`.
        return self._last_offset

    async def last_offset_async(self) -> int | None:
        async with self._sm() as session:
            stmt = select(EventRow.offset).order_by(EventRow.offset.desc()).limit(1)
            offset = await session.scalar(stmt)
        self._last_offset = offset
        return offset


__all__ = ["SqlEventStore"]
