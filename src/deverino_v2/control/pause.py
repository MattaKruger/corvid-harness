"""The pause primitive + the control-plane projection.

:class:`RunPaused` is the exception a control-plane hook raises to abort the run cleanly. It
is **not** :class:`pydantic_ai.exceptions.ToolFailed` — ``ToolFailed`` is *model-visible* (the
model sees a failed-tool result and adapts, no retry budget consumed), which is the opposite of
"stop the run." A custom exception raised from a hook propagates and aborts ``agent.run`` (the
pydantic-ai skill, TOOLS-ADVANCED.md:72: "Any other exception propagates and aborts the run"),
so the REPL catches :class:`RunPaused`.

:class:`RunControl` is a projection (like :class:`SessionState`) that subscribes to the bus and
derives the control-plane state the hooks read: the consecutive-tool-failure count. The log
stays the source of truth — a projection can rebuild the count from ``ToolReturned(failed=...)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..events import EventEnvelope, EventStore, ToolReturned


class PauseReason(StrEnum):
    """Why the run was paused. Token/request/tool-call budgets are NOT here — those are
    :class:`UsageLimitExceeded`, owned by the framework."""

    human_action_required = "human_action_required"
    consecutive_failures = "consecutive_failures"


class RunPaused(Exception):
    """Raised by a control-plane hook to abort the run cleanly.

    Carries enough for the REPL to surface the pause to the user: the ``reason``, the
    ``content`` to pass through verbatim (for ``human_action_required``), and the breached
    ``threshold`` (for ``consecutive_failures``) for observability.
    """

    def __init__(
        self,
        reason: PauseReason,
        *,
        content: str | None = None,
        threshold: str | None = None,
    ) -> None:
        self.reason = reason
        self.content = content
        self.threshold = threshold
        super().__init__(f"run paused: {reason.value}")


@dataclass
class RunControl:
    """Control-plane projection: the consecutive-tool-failure count.

    Subscribes to the bus; increments on ``ToolReturned(failed=True)`` and resets on a
    successful ``ToolReturned(failed=False)``. The circuit-breaker hook reads
    :attr:`consecutive_failures` and raises :class:`RunPaused` when it exceeds ``max_retries``.
    Tracks ``last_offset`` like any projection (the snapshot/replay seam).
    """

    max_retries: int = 3
    consecutive_failures: int = 0
    last_offset: int = -1

    async def apply(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        if isinstance(event, ToolReturned):
            if event.failed:
                self.consecutive_failures += 1
            else:
                self.consecutive_failures = 0
        self.last_offset = envelope.offset

    async def rebuild_from(self, store: EventStore) -> None:
        """Reset and rederive from the log (the snapshot-replay path)."""
        self.consecutive_failures = 0
        self.last_offset = -1
        for envelope in await store.read():
            await self.apply(envelope)


__all__ = ["PauseReason", "RunPaused", "RunControl"]
