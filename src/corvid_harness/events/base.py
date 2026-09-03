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
from datetime import UTC, datetime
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
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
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


def register_event[EventClassT: type[BaseEvent]](cls: EventClassT) -> EventClassT:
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
    # ``True`` only when the tool handler failed or requested a model-visible retry.
    failed: bool = False


@register_event
class ToolRefused(BaseEvent):
    """A policy decision made before the tool handler starts."""

    type: Literal["tool_refused"] = "tool_refused"
    tool_name: str
    reason: str


@register_event
class AssistantResponded(BaseEvent):
    type: Literal["assistant_responded"] = "assistant_responded"
    output: str = ""


# --- Blackboard events (Feature 2) -------------------------------------------
# Durable context + shared memory. Append-only on this log; projections derive the
# read models. Payloads are small (``_truncate``); bulk content lives in blackboard
# side tables, not here.

StateSection = Literal[
    "notes",
    "decisions",
    "next_actions",
    "open_questions",
    "constraints",
    "changelog",
]


@register_event
class MemoryWritten(BaseEvent):
    type: Literal["memory_written"] = "memory_written"
    key: str
    payload: str = ""


# --- Agent memory (MindMemOS layer, Phase 1) ---------------------------------
# A typed, provenance-linked, supersedable record layer. Distinct from
# ``MemoryWritten`` above, which stays a session-scoped latest-wins scratchpad:
# widening that event would change the meaning of every one already in the log.
# See docs/20260815-mindmemos-memory-layer-spec.md §4.4.1.

MemoryKind = Literal[
    "fact",
    "preference",
    "decision",
    "procedure",
    "constraint",
    "episode",
    "correction",
    "result",
]
MemoryScope = Literal["workspace", "session"]


@register_event
class MemoryRecorded(BaseEvent):
    """One accepted memory record — never a batch.

    The payload is an exact superset of the record's log-derived fields, because a
    projection rebuilt from the log alone must reproduce the record. ``created_at``
    comes from :attr:`BaseEvent.timestamp`; ``status``/``superseded_by`` are derived
    from :class:`MemorySuperseded`. ``scope_key`` cannot be derived from
    ``session_id`` (which carries the conversation id here, not ``ctx.run_id``), so
    it is explicit.
    """

    type: Literal["memory_recorded"] = "memory_recorded"
    memory_id: uuid.UUID
    scope_key: str
    kind: MemoryKind
    content: str
    scope: MemoryScope = "workspace"
    stable_key: str | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    source_event_ids: tuple[uuid.UUID, ...] = ()
    # How the record was produced. ``extracted`` arrives with model-backed extraction;
    # only ``explicit`` is published today.
    method: Literal["explicit", "extracted"] = "explicit"


@register_event
class MemorySuperseded(BaseEvent):
    """Retires a record without deleting it. ``superseded_by`` is unset for obsolescence."""

    type: Literal["memory_superseded"] = "memory_superseded"
    memory_id: uuid.UUID
    superseded_by: uuid.UUID | None = None
    status: Literal["superseded", "obsolete"] = "superseded"


@register_event
class DreamingCompleted(BaseEvent):
    """Observability event: dreaming consolidation ran and produced a summary."""

    type: Literal["dreaming_completed"] = "dreaming_completed"
    records_scanned: int = 0
    clusters_processed: int = 0
    actions_taken: int = 0


@register_event
class StateAppended(BaseEvent):
    type: Literal["state_appended"] = "state_appended"
    section: StateSection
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
    def unique_observation_keys(self) -> ContextMapDistilled:
        keys = [observation.key for observation in self.observations]
        if len(keys) != len(set(keys)):
            raise ValueError("observations must have unique keys")
        return self


# --- Retrieval pipeline events (arXiv → Vespa) --------------------------------
# Lifecycle signals only. The handover is explicit that the log records status, not
# content: papers, chunks, and vectors live in the corpus directory and in Vespa, and the
# log carries identifiers and counts so an ingest run stays observable and resumable
# without the log becoming a bulk data store
# (``docs/handover/vespa-handover.md:282-315``).
#
# No projection consumes these yet. That is deliberate — a projection with no reader is
# state nobody derives anything from. Add one when something needs to answer a question
# about the corpus from the log rather than from the manifest.


@register_event
class CorpusSnapshotCreated(BaseEvent):
    type: Literal["corpus_snapshot_created"] = "corpus_snapshot_created"
    query: str
    paper_count: int = 0


@register_event
class DocumentsFetched(BaseEvent):
    type: Literal["documents_fetched"] = "documents_fetched"
    downloaded: int = 0
    failed: int = 0


@register_event
class DocumentsParsed(BaseEvent):
    type: Literal["documents_parsed"] = "documents_parsed"
    # Which corpus this run fed. Two ingest runs published indistinguishable events before
    # this field existed, and a log that cannot answer "which corpus" is a degraded log.
    # Defaulted so replay of already-written logs stays valid.
    corpus: str = "papers"
    parser: str = ""
    parser_version: str = ""
    parsed: int = 0
    # Papers that fell back to abstract-only. A rising count is the signal that extraction
    # is broken for a class of PDFs, which a plain success count would hide.
    degraded: int = 0


@register_event
class ChunksEmbedded(BaseEvent):
    type: Literal["chunks_embedded"] = "chunks_embedded"
    # Which corpus this run fed. Two ingest runs published indistinguishable events before
    # this field existed, and a log that cannot answer "which corpus" is a degraded log.
    # Defaulted so replay of already-written logs stays valid.
    corpus: str = "papers"
    model: str = ""
    chunk_count: int = 0


@register_event
class VespaFeedCompleted(BaseEvent):
    type: Literal["vespa_feed_completed"] = "vespa_feed_completed"
    # Which corpus this run fed. Two ingest runs published indistinguishable events before
    # this field existed, and a log that cannot answer "which corpus" is a degraded log.
    # Defaulted so replay of already-written logs stays valid.
    corpus: str = "papers"
    fed: int = 0
    failed: int = 0


@register_event
class VespaFeedFailed(BaseEvent):
    type: Literal["vespa_feed_failed"] = "vespa_feed_failed"
    # Which corpus this run fed. Two ingest runs published indistinguishable events before
    # this field existed, and a log that cannot answer "which corpus" is a degraded log.
    # Defaulted so replay of already-written logs stays valid.
    corpus: str = "papers"
    error: str = ""


def _truncate(value: str, limit: int = _MAX_PAYLOAD) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


__all__ = [
    "EVENT_REGISTRY",
    "AssistantResponded",
    "BaseEvent",
    "ChunksEmbedded",
    "ContextMapDistilled",
    "ContextObservation",
    "CorpusSnapshotCreated",
    "DocumentsFetched",
    "DocumentsParsed",
    "EventEnvelope",
    "FactSet",
    "MemoryKind",
    "MemoryRecorded",
    "MemoryScope",
    "MemorySuperseded",
    "MemoryWritten",
    "SessionStarted",
    "StateAppended",
    "StateSection",
    "SummarySet",
    "ToolCalled",
    "ToolRefused",
    "ToolReturned",
    "VespaFeedCompleted",
    "VespaFeedFailed",
    "_truncate",
    "deserialize_event",
    "register_event",
]
