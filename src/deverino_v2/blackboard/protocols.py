"""Protocol seams for the blackboard — the contracts in-memory fakes and the
Postgres implementations both satisfy.

Kept narrow: an :class:`EventStoreProtocol` (so :class:`~deverino_v2.events.EventBus`
accepts either the in-memory :class:`~deverino_v2.events.EventStore` or a
:class:`~deverino_v2.storage.PostgresEventStore`), per-repo ``Reader``/``Writer``
Protocols, a :class:`Projection` Protocol, and a :class:`SnapshotStore` for the
batched snapshot/replay seam. No ``__getattr__`` magic — a new write method must be
declared on the ``Writer`` Protocol, so it cannot leak through a hardcoded set.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..events.base import BaseEvent, EventEnvelope


@runtime_checkable
class EventStoreProtocol(Protocol):
    """Append-only event log — the source of truth."""

    async def append(self, event: BaseEvent) -> EventEnvelope: ...

    async def read(self, from_offset: int = 0) -> list[EventEnvelope]: ...

    @property
    def last_offset(self) -> int | None: ...


class SnapshotStore(Protocol):
    """Generic projection snapshot persistence (the restart seam).

    A projection persists ``(name, last_offset, snapshot)`` on a batch boundary;
    on startup it loads the snapshot and replays ``store.read(last_offset + 1)``.
    """

    async def load(self, name: str) -> tuple[int, Any] | None:
        """Return ``(last_offset, snapshot)`` or ``None`` if no snapshot exists."""

    async def save(self, name: str, last_offset: int, snapshot: Any) -> None: ...


class StateReader(Protocol):
    async def load(self) -> StatePayload: ...


class StateWriter(Protocol):
    async def append(self, section: str, text: str) -> None: ...

    async def set_fact(self, key: str, value: str) -> None: ...

    async def set_summary(self, summary: str) -> None: ...


class MemoryReader(Protocol):
    async def read(self, key: str) -> str | None: ...

    async def list_keys(self) -> list[str]: ...


class MemoryWriter(Protocol):
    async def write(self, key: str, payload: str | dict[str, Any]) -> None: ...


class SessionReader(Protocol):
    async def get(self, session_id: str) -> dict[str, Any] | None: ...

    async def list_recent(self, limit: int = 20) -> list[dict[str, Any]]: ...


class Projection(Protocol):
    """A durable blackboard projection: subscribes to the bus, derives a read
    model, and persists ``last_offset`` + snapshot on a batch boundary."""

    async def apply(self, envelope: EventEnvelope) -> None: ...

    async def rebuild_from(self, store: EventStoreProtocol) -> None: ...


# These are re-exported from here so callers depend on the Protocol module, not
# the concrete repo.
from .state import StatePayload  # noqa: E402

__all__ = [
    "EventStoreProtocol",
    "SnapshotStore",
    "StateReader",
    "StateWriter",
    "MemoryReader",
    "MemoryWriter",
    "SessionReader",
    "Projection",
]
