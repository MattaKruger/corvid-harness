"""The SQL-backed blackboard facade (SQLite for tests, Postgres for prod).

Same shape as :class:`~deverino_v2.blackboard.InMemoryBlackboard`: it reuses the
in-memory repos (which derive read models from the bus via projections and
publish events through the bus) but swaps the in-memory snapshot store for a
SQL-backed one. Durability comes from:

1. the :class:`~deverino_v2.storage.SqlEventStore` (the log), and
2. the :class:`~deverino_v2.storage.SqlSnapshotStore` (batched projection snapshots).

On startup :meth:`load_or_rebuild` restores each projection from its SQL
snapshot, then replays the log from ``last_offset + 1`` so the in-memory read
models catch up to the durable log.

The materialized ``durable_state``/``shared_memory`` *tables* (queryable directly
from SQL without replay) are a future optimization; for 2a the durable log +
batched snapshots is the durability story, and the read models live in memory
(rebuilt on startup). This keeps one projection code path shared with the
in-memory backend.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..blackboard.facade import SnapshotStoreLike
from ..blackboard.memory import MemoryRepo
from ..blackboard.session import SessionProjection
from ..blackboard.state_repo import StateRepo
from ..events.bus import EventBus
from .snapshot import SqlSnapshotStore


class SqlBlackboard:
    """The blackboard facade over a SQL event log + SQL snapshots."""

    def __init__(self, bus: EventBus, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self.bus = bus
        self.current_session_id: str = ""
        self.snapshots: SnapshotStoreLike = SqlSnapshotStore(sessionmaker)
        self.memory = MemoryRepo(bus=bus)
        self.state = StateRepo(bus=bus)
        self.session = SessionProjection()
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)
        bus.subscribe(self.session.apply)

    def set_session(self, session_id: str) -> None:
        self.current_session_id = session_id
        self.memory.session_id = session_id
        self.state.session_id = session_id

    @property
    def projections(self) -> tuple:
        return (self.memory, self.state, self.session)

    async def load_or_rebuild(self, store: Any) -> None:
        """Restore from SQL snapshots, then replay the Postgres log tail."""
        for name, proj in (
            ("memory", self.memory),
            ("durable_state", self.state),
            ("session", self.session),
        ):
            snapshot = await self.snapshots.load(name)
            if snapshot is not None:
                last_offset, data = snapshot
                if hasattr(proj, "from_snapshot"):
                    proj.from_snapshot(data, last_offset)  # type: ignore[attr-defined]
        from_offset = max(p.last_offset for p in self.projections) + 1
        for envelope in await store.read(from_offset=from_offset):
            for proj in self.projections:
                await proj.apply(envelope)

    async def snapshot_all(self) -> None:
        await self.snapshots.save("memory", self.memory.last_offset, self.memory.to_snapshot())
        await self.snapshots.save(
            "durable_state", self.state.last_offset, self.state.to_snapshot()
        )
        await self.snapshots.save(
            "session",
            self.session.last_offset,
            {"rows": await self.session.list_recent(limit=1000)},
        )


__all__ = ["SqlBlackboard"]
