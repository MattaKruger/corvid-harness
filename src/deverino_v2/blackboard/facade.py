"""The :class:`Blackboard` facade Protocol — what lives on ``Deps.blackboard``.

A single field on :class:`~deverino_v2.deps.Deps`, not five. The facade exposes
the repos (``memory``/``state``/``session``), a ``current_session_id`` (the
conversation id, set by the REPL/TUI once per conversation — not the per-run
``ctx.run_id``), a ``set_session`` setter, and the durable-projection snapshot
hooks. The concrete in-memory implementation is
:class:`~deverino_v2.blackboard.InMemoryBlackboard`; the Postgres backed one (in
:mod:`deverino_v2.storage`) satisfies the same shape.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .memory import MemoryRepo
from .session import SessionProjection
from .state_repo import StateRepo


@runtime_checkable
class SnapshotStoreLike(Protocol):
    async def load(self, name: str) -> tuple[int, Any] | None: ...
    async def save(self, name: str, last_offset: int, snapshot: Any) -> None: ...


@runtime_checkable
class Blackboard(Protocol):
    """The blackboard facade — repos + snapshot store + durable projections."""

    current_session_id: str
    snapshots: SnapshotStoreLike
    memory: MemoryRepo
    state: StateRepo
    session: SessionProjection

    def set_session(self, session_id: str) -> None: ...
    async def load_or_rebuild(self, store: Any) -> None: ...
    async def snapshot_all(self) -> None: ...


__all__ = ["Blackboard", "SnapshotStoreLike"]
