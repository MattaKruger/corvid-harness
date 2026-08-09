"""Projections — derived read models that subscribe to the event log.

A projection never mutates the log; it derives state incrementally from each
envelope and records the last offset it applied. A fresh process rebuilds every
projection by replaying the complete log through the event bus.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .base import AssistantResponded, EventEnvelope, SessionStarted, ToolCalled
from .store import EventStore


@dataclass
class SessionState:
    """A minimal projection: session metadata + a tally derived from the event log."""

    session_id: str | None = None
    started_at: datetime | None = None
    tool_calls: int = 0
    last_output: str | None = None
    last_offset: int = -1

    async def apply(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        if isinstance(event, SessionStarted):
            self.session_id = event.session_id
            self.started_at = event.timestamp
        elif isinstance(event, ToolCalled):
            self.tool_calls += 1
        elif isinstance(event, AssistantResponded):
            self.last_output = event.output
        self.last_offset = envelope.offset

    async def rebuild_from(self, store: EventStore) -> None:
        """Reset and rederive from the log."""
        self.session_id = None
        self.started_at = None
        self.tool_calls = 0
        self.last_output = None
        self.last_offset = -1
        for envelope in await store.read():
            await self.apply(envelope)


__all__ = ["SessionState"]
