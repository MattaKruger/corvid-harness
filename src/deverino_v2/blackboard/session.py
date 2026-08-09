"""The session projection — session metadata derived from ``SessionStarted``.

Read-mostly. Populates the ``sessions`` read model from the
:class:`~deverino_v2.events.SessionStarted` event. No ``session_messages`` table
(the framework owns history). Listed recent sessions for onboarding/continuity.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from ..events import EventStore, SessionStarted
from ..events.base import EventEnvelope


@dataclass
class SessionProjection:
    """Derives session rows; keeps recent sessions (insertion order, newest first)."""

    _by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    _recent: "OrderedDict[str, None]" = field(default_factory=OrderedDict)
    last_offset: int = -1

    async def apply(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        if isinstance(event, SessionStarted):
            row = {
                "session_id": event.session_id,
                "status": "active",
                "objective": event.prompt,
                "created_at": event.timestamp,
            }
            self._by_id[event.session_id] = row
            self._recent[event.session_id] = None
            self._recent.move_to_end(event.session_id, last=False)
        self.last_offset = envelope.offset

    async def rebuild_from(self, store: EventStore) -> None:
        self._by_id.clear()
        self._recent.clear()
        self.last_offset = -1
        for envelope in await store.read():
            await self.apply(envelope)

    # --- Reader ---------------------------------------------------------------

    async def get(self, session_id: str) -> dict[str, Any] | None:
        return dict(self._by_id[session_id]) if session_id in self._by_id else None

    async def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        ids = list(self._recent)[:limit]
        return [dict(self._by_id[sid]) for sid in ids if sid in self._by_id]


SessionReader = SessionProjection

__all__ = ["SessionProjection", "SessionReader"]
