"""Event-sourced spine: one typed event log that is the source of truth.

Public surface:
- :class:`BaseEvent`, :class:`EventEnvelope`, the concrete events
- :class:`EventStore` (append-only log), :class:`EventBus` (write boundary)
- :class:`SessionState` (example projection)
- :func:`deserialize_event`, :data:`EVENT_REGISTRY` (serialization)
"""

from __future__ import annotations

from .base import (
    EVENT_REGISTRY,
    AssistantResponded,
    BaseEvent,
    ContextMapDistilled,
    ContextObservation,
    EventEnvelope,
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
    "EVENT_REGISTRY",
    "AssistantResponded",
    "BaseEvent",
    "ContextMapDistilled",
    "ContextObservation",
    "EventBus",
    "EventEnvelope",
    "EventStore",
    "FactSet",
    "MemoryWritten",
    "SessionStarted",
    "SessionState",
    "StateAppended",
    "SummarySet",
    "ToolCalled",
    "ToolReturned",
    "deserialize_event",
    "register_event",
]
