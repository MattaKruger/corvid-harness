"""In-memory blackboard — the test/default implementation behind the same
Protocols as the Postgres backed one.

No SQLAlchemy, no Postgres. ``make_deps`` selects this when no ``DATABASE_URL``
is configured; tests build it directly. The durable projections subscribe to the
bus and derive their read models (multi-session internally, keyed by
``event.session_id``); snapshots are held in an in-memory
:class:`InMemorySnapshotStore` so the restart/replay path is exercised without a
database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..events.bus import EventBus
from .facade import SnapshotStoreLike
from .memory import MemoryRepo
from .session import SessionProjection
from .state_repo import StateRepo


@dataclass
class InMemorySnapshotStore:
    """In-memory ``(name, last_offset, snapshot)`` store — the restart seam for tests."""

    _rows: dict[str, tuple[int, Any]] = field(default_factory=dict)

    async def load(self, name: str) -> tuple[int, Any] | None:
        return self._rows.get(name)

    async def save(self, name: str, last_offset: int, snapshot: Any) -> None:
        self._rows[name] = (last_offset, snapshot)


class InMemoryBlackboard:
    """The facade: holds the repos + snapshot store, wires durable projections.

    ``current_session_id`` is the *conversation* id (set by the REPL entry points
    once per conversation — not the per-run ``ctx.run_id``, which changes each
    turn). The repos use it for ``read``/``write``; ``apply`` keys by
    ``event.session_id`` so a log replay populates every conversation.
    """

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.current_session_id: str = ""
        self.snapshots: SnapshotStoreLike = InMemorySnapshotStore()
        self.memory = MemoryRepo(bus=bus)
        self.state = StateRepo(bus=bus)
        self.session = SessionProjection()
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)
        bus.subscribe(self.session.apply)

    def set_session(self, session_id: str) -> None:
        """Set the current conversation id on every repo (the REPL calls this once)."""
        self.current_session_id = session_id
        self.memory.session_id = session_id
        self.state.session_id = session_id

    @property
    def projections(self) -> tuple:
        return (self.memory, self.state, self.session)

    async def load_or_rebuild(self, store) -> None:
        """Restore each durable projection from its snapshot, then replay the log."""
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
        # Replay anything after the projections' last_offset (or the whole log if
        # no snapshot). Each projection's ``apply`` is idempotent given its own
        # ``last_offset`` only matters for snapshotting.
        from_offset = max(p.last_offset for p in self.projections) + 1
        for envelope in await store.read(from_offset=from_offset):
            for proj in self.projections:
                await proj.apply(envelope)

    async def snapshot_all(self) -> None:
        """Persist every projection's ``(last_offset, snapshot)`` (batch boundary)."""
        await self.snapshots.save("memory", self.memory.last_offset, self.memory.to_snapshot())
        await self.snapshots.save(
            "durable_state", self.state.last_offset, self.state.to_snapshot()
        )
        await self.snapshots.save(
            "session",
            self.session.last_offset,
            {"rows": await self.session.list_recent(limit=1000)},
        )


__all__ = ["InMemoryBlackboard", "InMemorySnapshotStore"]
