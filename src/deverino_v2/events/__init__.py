"""Event-sourced spine: one typed event log that is the source of truth.

Public surface:
- :class:`BaseEvent`, :class:`EventEnvelope`, the concrete events
- :class:`EventStore` (append-only log), :class:`EventBus` (write boundary)
- :class:`SessionState` (example projection)
- :func:`deserialize_event`, :data:`EVENT_REGISTRY` (serialization)
"""

from __future__ import annotations

from .base import (
    AssistantResponded,
    BaseEvent,
    ContextMapDistilled,
    ContextObservation,
    EventEnvelope,
    EVENT_REGISTRY,
    FactSet,
    MemoryWritten,
    SessionStarted,
    StateAppended,
    SummarySet,
    ToolCalled,
    ToolReturned,
    deserialize_event,
    register_event,
)
from .bus import EventBus
from .projections import SessionState
from .store import EventStore

__all__ = [
    "BaseEvent",
    "ContextObservation",
    "ContextMapDistilled",
    "EventEnvelope",
    "EVENT_REGISTRY",
    "register_event",
    "deserialize_event",
    "SessionStarted",
    "ToolCalled",
    "ToolReturned",
    "AssistantResponded",
    "MemoryWritten",
    "StateAppended",
    "FactSet",
    "SummarySet",
    "EventStore",
    "EventBus",
    "SessionState",
]
