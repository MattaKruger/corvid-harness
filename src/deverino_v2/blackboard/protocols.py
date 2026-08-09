"""Protocol seams for event stores and typed blackboard repositories.

Kept narrow: an :class:`EventStoreProtocol` (so :class:`~deverino_v2.events.EventBus`
accepts either the in-memory :class:`~deverino_v2.events.EventStore` or a
:class:`~deverino_v2.storage.SqlEventStore`), per-repo ``Reader``/``Writer``
Protocols, and a :class:`Projection` Protocol. No ``__getattr__`` magic — a new
write method must be declared on the ``Writer`` Protocol.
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
    """A projection that derives a read model from event envelopes."""

    async def apply(self, envelope: EventEnvelope) -> None: ...

    async def rebuild_from(self, store: EventStoreProtocol) -> None: ...


# These are re-exported from here so callers depend on the Protocol module, not
# the concrete repo.
from .state import StatePayload  # noqa: E402

__all__ = [
    "EventStoreProtocol",
    "StateReader",
    "StateWriter",
    "MemoryReader",
    "MemoryWriter",
    "SessionReader",
    "Projection",
]
