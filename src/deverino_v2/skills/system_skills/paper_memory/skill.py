"""paper_memory — record and recall leads about papers in the corpus.

Phase 2 of ``docs/20260815-paper-memory-subsystem-draft.md``. The formatting sits here and
every decision that matters — what a valid id is, how ids and topics are derived, what counts
as a paper memory — belongs to :class:`~deverino_v2.blackboard.paper_memory.PaperMemoryService`.

The shape is ``remember``'s: write when there is content, then always return the lookup. It is
the pattern a model already meets in this workspace, and it means a write is never silent.
"""

from __future__ import annotations

from typing import Any, get_args

from deverino_v2.blackboard import (
    PaperMemoryRecord,
    PaperMemorySearchRequest,
    PaperMemoryWriteRequest,
)
from deverino_v2.events.base import MemoryKind
from deverino_v2.skills import SkillContext

_KINDS = frozenset(get_args(MemoryKind))


def _render(record: PaperMemoryRecord) -> str:
    cited = ", ".join(record.paper_ids) or "no papers cited"
    return f"- [{record.memory.stable_key}] ({cited})\n  {record.memory.content}"


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Record a paper lead, then list the leads matching the lookup."""
    papers = ctx.blackboard.paper_memory
    content = (arguments.get("content") or "").strip()
    paper_ids = tuple(str(item) for item in arguments.get("paper_ids") or ())
    wrote = ""

    if content:
        # Model output is untrusted here: an unknown kind would fail Pydantic validation
        # inside the event and take the turn down, rather than coming back as a tool result
        # the model can correct. The service validates the ids and the key namespace.
        kind = arguments.get("kind") or "fact"
        if kind not in _KINDS:
            return f"{kind!r} is not a memory kind. Use one of: {', '.join(sorted(_KINDS))}."
        try:
            await papers.write(
                PaperMemoryWriteRequest(
                    stable_key=str(arguments.get("stable_key") or ""),
                    content=content,
                    paper_ids=paper_ids,
                    kind=kind,
                )
            )
        except ValueError as exc:  # malformed id, wrong namespace, over the limit
            return f"Not recorded: {exc}"
        wrote = "Recorded. "
        # The ids described the new record, not a filter; listing only its own papers would
        # hide everything else held under the same topic.
        paper_ids = ()

    topic = (arguments.get("topic") or "").strip()
    records = await papers.search(
        PaperMemorySearchRequest(paper_ids=paper_ids, topic=topic)
    )
    if not records:
        scope = " for " + (topic or ", ".join(paper_ids)) if topic or paper_ids else ""
        return f"{wrote}No paper leads held{scope}."
    body = "\n".join(_render(record) for record in records)
    return f"{wrote}{len(records)} paper lead(s):\n{body}"


__all__ = ["execute"]
