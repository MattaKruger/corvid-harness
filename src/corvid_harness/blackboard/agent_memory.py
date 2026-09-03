"""The :class:`AgentMemory` repo — typed, supersedable memory derived from the log.

Phase 1 of ``docs/20260815-mindmemos-memory-layer-spec.md``. Distinct from
:class:`~corvid_harness.blackboard.memory.MemoryRepo`, which stays a session-scoped
latest-wins scratchpad: this layer is typed, workspace-scoped, provenance-linked, and
keeps superseded records (spec §4.4.1).

The spec named two objects, ``MemoryService`` (write) and ``MemoryProjection`` (read
model). They are one class here for a load-bearing reason: the Phase 2 permitted view
(``SkillBlackboard._view``) closes a ``_can_write`` gate on the object it hands a skill,
so a write method living on a *different* object than the read model would need a second
permission mechanism. Both existing repos are shaped this way, and §4.4 is explicit that
memory must not invent a second pattern.

Writes publish through :class:`~corvid_harness.events.EventBus`; nothing mutates the read
model outside :meth:`apply`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from ..events import MemoryRecorded, MemorySuperseded
from ..events.base import EventEnvelope, MemoryKind, MemoryScope

if TYPE_CHECKING:
    from ..events.bus import EventBus

# Corrections and constraints outrank the facts they qualify, so a truncated result set
# never keeps a fact while dropping the constraint that limits it. Mirrors the context
# map's ``_KIND_PRIORITY`` (``context_map.py:27-36``) in shape, not in membership.
_KIND_PRIORITY: dict[str, int] = {
    "correction": 0,
    "constraint": 1,
    "decision": 2,
    "preference": 3,
    "procedure": 4,
    "fact": 5,
    "result": 6,
    "episode": 7,
}


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """A memory read model assembled from events, embedded in nothing.

    A frozen dataclass rather than a Pydantic model per the repo's split: what is
    validated and persisted is the *event*; this is handed to callers in-process.
    """

    memory_id: uuid.UUID
    stable_key: str | None
    scope: MemoryScope
    scope_key: str
    kind: MemoryKind
    content: str
    valid_from: datetime | None
    valid_to: datetime | None
    source_event_ids: tuple[uuid.UUID, ...]
    status: Literal["active", "superseded", "obsolete"]
    superseded_by: uuid.UUID | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class MemoryHit:
    memory: MemoryRecord
    score: float


@dataclass(frozen=True, slots=True)
class MemoryWriteRequest:
    kind: MemoryKind
    content: str
    # Chosen by the skill author, not by the model: scope is a property of the skill, so a
    # manifest should not expose it as a parameter (docs/20260815-memory-scope-and-provenance.md
    # §3). The default is the reachable one.
    scope: MemoryScope = "workspace"
    stable_key: str | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    # Empty in Phases 1 and 2: an explicit write has no event id to cite. Populated by
    # model-backed extraction, which cites the evidence batch it distilled (spec §5.1).
    source_event_ids: tuple[uuid.UUID, ...] = ()


@dataclass(frozen=True, slots=True)
class MemorySearchRequest:
    query: str = ""
    scope: MemoryScope | None = None
    valid_at: datetime | None = None
    limit: int | None = None


@dataclass
class AgentMemory:
    """Typed memory read model + the write path (publishes ``MemoryRecorded``).

    ``session_id`` is the conversation id set by the blackboard, not ``ctx.run_id``: a
    session-scoped memory keyed by the run id would be unreadable on the next turn.
    Records from other conversations are kept on replay (dropping them would make the
    projection depend on which process replayed it) and filtered out at query time.

    ``_can_write`` gates both write methods; :class:`SkillBlackboard` hands a skill a
    gate-closed copy when the manifest grants only ``agent_memory: read``.
    """

    bus: EventBus
    session_id: str = ""
    max_record_chars: int = 800
    max_hits: int = 8
    # ponytail: one dict, linear scan on search. Secondary indexes by stable key, scope
    # and kind buy nothing at conversation-sized volumes; add them when a scan is measured.
    _records: dict[uuid.UUID, MemoryRecord] = field(default_factory=dict)
    # Closed by ``SkillBlackboard._view`` on a read-only grant; the facade's repo is
    # always writable. Matches ``MemoryRepo._can_write`` so one gate covers both.
    _can_write: bool = True

    # --- Writer ---------------------------------------------------------------

    async def write(self, request: MemoryWriteRequest) -> MemoryRecord:
        """Record one memory, superseding the active record under the same stable key.

        Raises ``PermissionError`` on a read-only view and ``ValueError`` on unbounded
        content — both before publishing anything, so a failed write leaves the log and
        the projection untouched (spec §7).
        """
        self._require_write(f"record a {request.kind} memory")
        if not request.content:
            raise ValueError("memory content must not be empty")
        if len(request.content) > self.max_record_chars:
            msg = (
                f"memory content is {len(request.content)} chars, over the "
                f"{self.max_record_chars} limit — large payloads belong in the blackboard"
            )
            raise ValueError(msg)

        memory_id = uuid.uuid4()
        await self.bus.publish(
            MemoryRecorded(
                session_id=self.session_id,
                memory_id=memory_id,
                scope=request.scope,
                scope_key=self._scope_key(request.scope),
                kind=request.kind,
                content=request.content,
                stable_key=request.stable_key,
                valid_from=request.valid_from,
                valid_to=request.valid_to,
                source_event_ids=request.source_event_ids,
            )
        )
        if request.stable_key is not None:
            for prior in self._active_with_key(request.stable_key, memory_id):
                await self.supersede(prior.memory_id, superseded_by=memory_id)
        return self._records[memory_id]

    async def supersede(
        self,
        memory_id: uuid.UUID,
        *,
        superseded_by: uuid.UUID | None = None,
        status: Literal["superseded", "obsolete"] = "superseded",
    ) -> None:
        """Retire a record. History is kept; the record leaves the active set."""
        self._require_write(f"supersede memory {memory_id}")
        await self.bus.publish(
            MemorySuperseded(
                session_id=self.session_id,
                memory_id=memory_id,
                superseded_by=superseded_by,
                status=status,
            )
        )

    # --- Reader ---------------------------------------------------------------

    async def search(self, request: MemorySearchRequest) -> list[MemoryHit]:
        """Rank the visible active records. Deterministic and total (spec §5.4)."""
        hits = [
            MemoryHit(memory=record, score=_overlap(request.query, record.content))
            for record in self._records.values()
            if self._is_candidate(record, request)
        ]
        hits.sort(key=lambda hit: self._rank_key(hit, request.query))
        return hits[: request.limit if request.limit is not None else self.max_hits]

    def _is_candidate(self, record: MemoryRecord, request: MemorySearchRequest) -> bool:
        if record.status != "active":
            return False
        if record.scope_key != self._scope_key(record.scope):
            return False
        if request.scope is not None and record.scope != request.scope:
            return False
        return _valid_at(record, request.valid_at)

    def _rank_key(self, hit: MemoryHit, query: str) -> tuple:
        record = hit.memory
        return (
            0 if query and record.stable_key == query else 1,
            _KIND_PRIORITY[record.kind],
            -hit.score,
            -record.created_at.timestamp(),
            # Records published in one batch share a timestamp; without this the order
            # would be dict insertion order dressed up as a ranking.
            str(record.memory_id),
        )

    # --- Projection -----------------------------------------------------------

    async def apply(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        if isinstance(event, MemoryRecorded):
            self._records[event.memory_id] = MemoryRecord(
                memory_id=event.memory_id,
                stable_key=event.stable_key,
                scope=event.scope,
                scope_key=event.scope_key,
                kind=event.kind,
                content=event.content,
                valid_from=event.valid_from,
                valid_to=event.valid_to,
                source_event_ids=event.source_event_ids,
                status="active",
                superseded_by=None,
                created_at=event.timestamp,
            )
        elif isinstance(event, MemorySuperseded):
            prior = self._records.get(event.memory_id)
            if prior is not None:
                self._records[event.memory_id] = replace(
                    prior, status=event.status, superseded_by=event.superseded_by
                )

    # --- Internals ------------------------------------------------------------

    def _require_write(self, action: str) -> None:
        if not self._can_write:
            msg = f"skill has agent_memory=none|read — cannot {action}"
            raise PermissionError(msg)

    def _scope_key(self, scope: MemoryScope) -> str:
        return self.session_id if scope == "session" else self.bus.workspace_key

    def _active_with_key(self, stable_key: str, exclude: uuid.UUID) -> list[MemoryRecord]:
        return [
            record
            for record in self._records.values()
            if record.stable_key == stable_key
            and record.status == "active"
            and record.memory_id != exclude
        ]


def _valid_at(record: MemoryRecord, moment: datetime | None) -> bool:
    """An unset end is unbounded; a record with no window is always a candidate."""
    if moment is None:
        return True
    if record.valid_from is not None and moment < record.valid_from:
        return False
    return not (record.valid_to is not None and moment >= record.valid_to)


def _overlap(query: str, content: str) -> float:
    """Fraction of the query's words present in the content. 0.0 for an empty query."""
    words = set(query.lower().split())
    if not words:
        return 0.0
    return len(words & set(content.lower().split())) / len(words)


__all__ = [
    "AgentMemory",
    "MemoryHit",
    "MemoryRecord",
    "MemorySearchRequest",
    "MemoryWriteRequest",
]
