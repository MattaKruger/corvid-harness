"""The :class:`PaperMemoryService` — paper-id and topic lookup over agent memory.

Phase 2 of ``docs/20260815-paper-memory-subsystem-draft.md`` (§8.2, Option B). Phase 1 was a
``papers.*`` stable-key convention over :class:`~deverino_v2.blackboard.agent_memory.AgentMemory`
and nothing else; this adds the two reads that convention cannot serve — "do we hold a lead on
``2608.12569v1``" and "list everything under ``papers.harness``". Lexical recall is not among
them: ``remember`` already ranks by word overlap, so §7's ``search(query)`` is deliberately
absent here.

**Structured fields are derived, not stored.** ``MemoryRecorded`` is unchanged: paper ids are
parsed back out of ``content`` and topic keys out of the stable key. That is why
:meth:`PaperMemoryService.write` renders the ids into content itself rather than trusting the
caller's prose — the write path enforces the convention the read path parses. §8.3's escalation
to paper-specific event fields applies only if this stops round-tripping cleanly.

The service is not a projection. It holds no state, subscribes to nothing, and is rebuildable
by construction. It reaches skills through :class:`~deverino_v2.blackboard.facade.Blackboard`
because that is where the permission gate lives, and it is gated by the existing
``agent_memory`` grant: these are the same records in the same event stream, so a second
permission key would be a fiction (draft §10.6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .agent_memory import MemoryRecord, MemorySearchRequest, MemoryWriteRequest

if TYPE_CHECKING:
    from ..events.base import MemoryKind
    from .agent_memory import AgentMemory

# The namespace draft §5 defines. Everything outside it is an ordinary agent memory and stays
# invisible to this service, so ``remember`` and ``paper_memory`` do not shadow each other.
_NAMESPACE = "papers."

# Versioned arXiv ids only. A claim about a paper is a claim about a version (the workflow's
# step 2), and the corpus renders ``2608.12569v1`` everywhere the model can see an id.
_PAPER_ID = re.compile(r"^\d{4}\.\d{4,5}v\d+$")
_RENDERED_ID = re.compile(r"\b(\d{4}\.\d{4,5}v\d+)\b")

# ponytail: exists only because ``AgentMemory.search`` truncates at ``max_hits`` (8 by
# default), and a namespace listing that silently drops records is worse than no listing.
# Filtering happens here, after the scan. Push the filter into ``AgentMemory`` when the record
# count makes a full scan measurable.
_SCAN_LIMIT = 1000


@dataclass(frozen=True, slots=True)
class PaperMemoryRecord:
    """A memory record plus what was parsed out of it.

    Wraps rather than copies. Draft §6.2 sketched a flat model duplicating every
    :class:`MemoryRecord` field, which was written before the derive-from-content decision:
    once the structured fields are derived, the record *is* a ``MemoryRecord`` with two
    projections beside it.
    """

    memory: MemoryRecord
    paper_ids: tuple[str, ...]
    topic_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PaperMemoryWriteRequest:
    """One curated lead. ``stable_key`` is required — a paper memory without one accumulates
    beside its own revisions instead of superseding them, which is the whole point of §4.1."""

    stable_key: str
    content: str
    paper_ids: tuple[str, ...] = ()
    kind: MemoryKind = "fact"


@dataclass(frozen=True, slots=True)
class PaperMemorySearchRequest:
    """``paper_ids`` matches a record citing *any* of them, which is how a lead reads: one
    record can carry three ids and a lookup for one of them should find it."""

    paper_ids: tuple[str, ...] = ()
    topic: str = ""
    limit: int | None = None


@dataclass
class PaperMemoryService:
    """Validated writes and structured reads over the ``papers.*`` slice of agent memory.

    ``_can_write`` mirrors :class:`AgentMemory`'s gate rather than reusing it: the facade's
    ``AgentMemory`` is a shared singleton that is always writable, so ``SkillBlackboard._view``
    closes the gate on the copy it hands the skill, and the copy is this service.
    """

    memory: AgentMemory
    _can_write: bool = True

    # --- Writer ---------------------------------------------------------------

    async def write(self, request: PaperMemoryWriteRequest) -> PaperMemoryRecord:
        """Record one lead, superseding the active record under the same stable key.

        Validates before publishing anything, so a rejected write leaves the log untouched.
        """
        if not self._can_write:
            msg = "skill has agent_memory=none|read — cannot record a paper memory"
            raise PermissionError(msg)
        if not request.stable_key.startswith(_NAMESPACE):
            msg = (
                f"paper-memory stable key {request.stable_key!r} must start with "
                f"{_NAMESPACE!r} (e.g. papers.harness.memory-design)"
            )
            raise ValueError(msg)
        for paper_id in request.paper_ids:
            if not _PAPER_ID.match(paper_id):
                msg = (
                    f"{paper_id!r} is not a versioned arXiv id — expected the form "
                    "2608.12569v1, exactly as read_paper echoes it back"
                )
                raise ValueError(msg)

        record = await self.memory.write(
            MemoryWriteRequest(
                kind=request.kind,
                content=_render(request.paper_ids, request.content),
                stable_key=request.stable_key,
            )
        )
        return _derive(record)

    # --- Reader ---------------------------------------------------------------

    async def search(self, request: PaperMemorySearchRequest) -> list[PaperMemoryRecord]:
        """Active ``papers.*`` records, filtered by paper id and topic.

        Ranking is :class:`AgentMemory`'s, unchanged — an exact-id or topic filter leaves
        little for a score to decide, and a second ranking would be a second contract.
        """
        hits = await self.memory.search(MemorySearchRequest(limit=_SCAN_LIMIT))
        records = [
            _derive(hit.memory)
            for hit in hits
            if hit.memory.stable_key is not None
            and hit.memory.stable_key.startswith(_NAMESPACE)
        ]
        if request.paper_ids:
            wanted = set(request.paper_ids)
            records = [r for r in records if wanted.intersection(r.paper_ids)]
        if request.topic:
            topic = _normalise(request.topic)
            records = [r for r in records if _topic_matches(topic, r.topic_keys)]
        return records[: request.limit] if request.limit is not None else records


def _render(paper_ids: tuple[str, ...], content: str) -> str:
    """Prefix the cited ids in the exact form :func:`_derive` reads back.

    The model writes prose; this makes the ids machine-findable without depending on how it
    phrased them. Ids already spelled in the content are not repeated.
    """
    missing = [f"arXiv:{paper_id}" for paper_id in paper_ids if paper_id not in content]
    return f"{', '.join(missing)} — {content}" if missing else content


def _derive(record: MemoryRecord) -> PaperMemoryRecord:
    """Parse the structured fields back out of a stored record."""
    key = record.stable_key or ""
    return PaperMemoryRecord(
        memory=record,
        paper_ids=tuple(dict.fromkeys(_RENDERED_ID.findall(record.content))),
        topic_keys=tuple(
            _normalise(segment)
            for segment in key.removeprefix(_NAMESPACE).split(".")
            if segment
        ),
    )


def _topic_matches(topic: str, keys: tuple[str, ...]) -> bool:
    """Whether a requested topic names one of a record's key segments.

    An exact segment wins outright; failing that, one shared word is enough. The manifest
    asks for a segment and a model supplies a phrase: the live run this was written for
    passed ``test-time optimisation query embeddings retrieval`` against a record keyed
    ``papers.harness.test_time_tuning``, got nothing back, and wrote a duplicate lead for a
    paper the workspace already held.

    ponytail: any shared word, with no stop-list and no scoring. Over-matching returns a
    lead the caller then reads and discards; under-matching loses one silently, which is
    what happened. Score the overlap when a namespace grows big enough for the noise to
    cost something.
    """
    if topic in keys:
        return True
    wanted = set(topic.replace("-", " ").split())
    return any(wanted & set(key.replace("-", " ").split()) for key in keys)


def _normalise(segment: str) -> str:
    """Topic segments compare case- and separator-insensitively.

    The convention in draft §5 is hyphenated (``memory-design``) and the first record written
    under it used an underscore (``test_time_tuning``). Matching only one of them would make a
    real record unfindable by its own name.
    """
    return segment.casefold().replace("_", "-")


__all__ = [
    "PaperMemoryRecord",
    "PaperMemorySearchRequest",
    "PaperMemoryService",
    "PaperMemoryWriteRequest",
]
