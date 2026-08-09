"""Append-only event log — the source of truth.

The store does one thing: append events with monotonic offsets and replay them. It has no
notion of subscribers or projections — that's the :class:`~deverino_v2.events.bus.EventBus`.

Methods are ``async`` so the same interface is satisfied by a future Postgres-backed
adapter without touching callers (the persistence seam stays stable).
"""

from __future__ import annotations

from .base import BaseEvent, EventEnvelope


class EventStore:
    """In-memory append-only log. The single source of truth for state derivation."""

    def __init__(self) -> None:
        self._events: list[EventEnvelope] = []
        self._next_offset: int = 0

    async def append(self, event: BaseEvent) -> EventEnvelope:
        offset = self._next_offset
        self._next_offset += 1
        envelope = EventEnvelope(offset=offset, event=event)
        self._events.append(envelope)
        return envelope

    async def read(self, from_offset: int = 0) -> list[EventEnvelope]:
        """Replay envelopes with ``offset >= from_offset`` in append order."""
        return [e for e in self._events if e.offset >= from_offset]

    @property
    def last_offset(self) -> int | None:
        """Offset of the most recent append, or ``None`` if the log is empty."""
        return self._events[-1].offset if self._events else None


__all__ = ["EventStore"]
