"""Storage-agnostic blackboard projections and typed repository interfaces."""

from __future__ import annotations

from .facade import Blackboard
from .memory import MemoryProjection, MemoryRepo
from .permissions import RepoPermission, SkillBlackboard, SkillPermissions
from .protocols import (
    EventStoreProtocol,
    MemoryReader,
    MemoryWriter,
    Projection,
    StateReader,
    StateWriter,
)
from .session import SessionProjection, SessionReader
from .state import StatePayload, StateSection
from .state_repo import StateRepo

__all__ = [
    "Blackboard",
    "EventStoreProtocol",
    "MemoryReader",
    "MemoryWriter",
    "StateReader",
    "StateWriter",
    "Projection",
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
