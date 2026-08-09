"""SQL-backed :class:`EventStore` — the durable source of truth.

Dialect-portable: runs against SQLite (tests, via ``aiosqlite``) and Postgres
(prod, via ``asyncpg`` + docker). Implements
:class:`~deverino_v2.blackboard.EventStoreProtocol` over the ``events`` table.

Offset assignment is ``max(offset) + 1`` inside the append transaction. The
harness is single-process (SOUL §8: "not a production service, no worker fleet"),
and :class:`~deverino_v2.events.EventBus` already serializes publishes with its
``asyncio.Lock`` — so only one ``append`` is in flight at a time within a process.
A Postgres sequence was considered for cross-process safety, but that is not a
property of this harness; the portable ``max+1`` keeps one code path for both
dialects (SQLite has no sequence). ``last_offset`` is cached on append (sync
property, matching the in-memory store's semantics) since the store is the only
appender.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..events.base import BaseEvent, EventEnvelope, deserialize_event
from .models import EventRow


class SqlEventStore:
    """Append-only event log backed by a SQL store (SQLite or Postgres)."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker
        self._last_offset: int | None = None

    async def append(self, event: BaseEvent) -> EventEnvelope:
        payload = event.model_dump(mode="json")
        async with self._sm() as session:
            current_max = await session.scalar(select(func.max(EventRow.offset)))
            offset = (current_max or -1) + 1
            session.add(
                EventRow(
                    offset=offset,
                    type=event.type,
                    event_id=str(event.event_id),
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
