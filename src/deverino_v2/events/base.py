"""The event hierarchy and registry — the typed payload of the source-of-truth log.

Design (rewrite doc, Feature 1 + Principle #2):

- **One** typed ``BaseEvent`` hierarchy (pydantic models), **one** registry. The old
  parallel ``ContextMapEvent`` family merges in here later; no second stream, no
  ``ContextEventBridge``.
- Events are **immutable** (``frozen=True``): once appended they never change.
- Events carry only domain payload — no double-wrapping. The log position (offset) lives
  on the :class:`EventEnvelope`, not on the event, so the same event type is reused
  regardless of where it's stored.
- A ``type`` discriminator + :func:`register_event` registry gives stable
  serialization for the append-only table and replay.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Max length of tool args/result captured on an event. Events are the source of truth,
# not a bulk transport — large payloads belong in the blackboard, not the log.
_MAX_PAYLOAD = 2000


class BaseEvent(BaseModel):
    """Base for every event in the single hierarchy."""

    model_config = ConfigDict(frozen=True)

    type: str
    event_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    session_id: str
    workspace_key: str = ""


@dataclass(frozen=True, slots=True)
class EventEnvelope:
    """An event plus its position in the append-only log.

    The store assigns ``offset`` on append; subscribers receive envelopes so
    projections can track replay progress.
    """

    offset: int
    event: BaseEvent


# --- Registry ----------------------------------------------------------------

EVENT_REGISTRY: dict[str, type[BaseEvent]] = {}


def register_event(cls: type[BaseEvent]) -> type[BaseEvent]:
    """Register an event subclass by its ``type`` discriminator default."""
    default = cls.model_fields["type"].default
    if not isinstance(default, str):
        raise TypeError(f"{cls.__name__} must declare a string `type` default")
    if default in EVENT_REGISTRY:
        raise ValueError(f"duplicate event type {default!r}")
    EVENT_REGISTRY[default] = cls
    return cls


def deserialize_event(payload: dict) -> BaseEvent:
    """Reconstruct an event from a serialized dict via the registry."""
    type_name = payload["type"]
    cls = EVENT_REGISTRY.get(type_name)
    if cls is None:
        raise KeyError(f"unknown event type {type_name!r}")
    return cls.model_validate(payload)


# --- Concrete events --------------------------------------------------------

@register_event
class SessionStarted(BaseEvent):
    type: Literal["session_started"] = "session_started"
    prompt: str = ""


@register_event
class ToolCalled(BaseEvent):
    type: Literal["tool_called"] = "tool_called"
    tool_name: str
    args: str = ""


@register_event
class ToolReturned(BaseEvent):
    type: Literal["tool_returned"] = "tool_returned"
    tool_name: str
    result: str = ""
    # ``True`` when the call was refused by policy (dedup/budget ``ToolFailed``) or otherwise
    # did not execute the tool handler. The control-plane circuit breaker derives its
    # consecutive-failure count from this flag (the log is the source of truth).
    failed: bool = False


@register_event
class AssistantResponded(BaseEvent):
    type: Literal["assistant_responded"] = "assistant_responded"
    output: str = ""


# --- Blackboard events (Feature 2) -------------------------------------------
# Durable context + shared memory. Append-only on this log; projections derive the
# read models. Payloads are small (``_truncate``); bulk content lives in blackboard
# side tables, not here.

@register_event
class MemoryWritten(BaseEvent):
    type: Literal["memory_written"] = "memory_written"
    key: str
    payload: str = ""


@register_event
class StateAppended(BaseEvent):
    type: Literal["state_appended"] = "state_appended"
    section: str
    text: str


@register_event
class FactSet(BaseEvent):
    type: Literal["fact_set"] = "fact_set"
    key: str
    value: str


@register_event
class SummarySet(BaseEvent):
    type: Literal["summary_set"] = "summary_set"
    summary: str


class ContextObservation(BaseModel):
    """A bounded, stable-key workspace orientation fact."""

    model_config = ConfigDict(frozen=True)

    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    kind: Literal[
        "dispute",
        "schema",
        "architecture",
        "insight",
        "boundary",
        "entity",
        "result",
        "constant",
        "obsolete",
    ]
    summary: str = Field(min_length=1, max_length=800)
    source_event_ids: tuple[uuid.UUID, ...] = Field(min_length=1)


@register_event
class ContextMapDistilled(BaseEvent):
    type: Literal["context_map_distilled"] = "context_map_distilled"
    observations: tuple[ContextObservation, ...] = Field(max_length=32)
    processed_through_offset: int = Field(ge=0)

    @model_validator(mode="after")
    def unique_observation_keys(self) -> "ContextMapDistilled":
        keys = [observation.key for observation in self.observations]
        if len(keys) != len(set(keys)):
            raise ValueError("observations must have unique keys")
        return self


def _truncate(value: str, limit: int = _MAX_PAYLOAD) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


__all__ = [
    "BaseEvent",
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
    "ContextObservation",
    "ContextMapDistilled",
    "_truncate",
]
