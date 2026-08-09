"""Feature 2 — the Postgres blackboard.

The event log is the source of truth; the blackboard's tables are derived read
models (populated by projections subscribed to the bus) plus bulk-content side
tables. Repositories expose explicit typed ``Reader``/``Writer`` Protocol
interfaces — no ``__getattr__`` proxy. A ``Writer`` publishes an event via the
bus; it never mutates a table directly. Projections persist ``last_offset`` +
snapshot on a batch boundary (run end / N-event interval / clean shutdown), so
restart replays from ``last_offset + 1``.

This package owns the seams + the in-memory fakes used by tests. The Postgres
backed implementations live in :mod:`deverino_v2.storage`.
"""

from __future__ import annotations

from .facade import Blackboard
from .in_memory import InMemoryBlackboard
from .permissions import RepoPermission, SkillBlackboard, SkillPermissions
from .protocols import (
    EventStoreProtocol,
    MemoryReader,
    MemoryWriter,
    Projection,
    SnapshotStore,
    StateReader,
    StateWriter,
)
from .state import StatePayload, StateSection
from .session import SessionProjection, SessionReader
from .memory import MemoryProjection, MemoryRepo
from .state_repo import StateRepo

__all__ = [
    "Blackboard",
    "InMemoryBlackboard",
    "EventStoreProtocol",
    "MemoryReader",
    "MemoryWriter",
    "StateReader",
    "StateWriter",
    "Projection",
    "SnapshotStore",
    "RepoPermission",
    "SkillBlackboard",
    "SkillPermissions",
    "StatePayload",
    "StateSection",
    "SessionProjection",
    "SessionReader",
    "MemoryProjection",
    "MemoryRepo",
    "StateRepo",
]
