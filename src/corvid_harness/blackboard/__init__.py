"""Storage-agnostic blackboard projections and typed repository interfaces."""

from __future__ import annotations

from .agent_memory import (
    AgentMemory,
    MemoryHit,
    MemoryRecord,
    MemorySearchRequest,
    MemoryWriteRequest,
)
from .facade import Blackboard
from .memory import MemoryRepo
from .paper_memory import (
    PaperMemoryRecord,
    PaperMemorySearchRequest,
    PaperMemoryService,
    PaperMemoryWriteRequest,
)
from .permissions import RepoPermission, SkillBlackboard, SkillPermissions
from .state import StatePayload, StateSection
from .state_repo import StateRepo

__all__ = [
    "AgentMemory",
    "Blackboard",
    "MemoryHit",
    "MemoryRecord",
    "MemoryRepo",
    "MemorySearchRequest",
    "MemoryWriteRequest",
    "PaperMemoryRecord",
    "PaperMemorySearchRequest",
    "PaperMemoryService",
    "PaperMemoryWriteRequest",
    "RepoPermission",
    "SkillBlackboard",
    "SkillPermissions",
    "StatePayload",
    "StateRepo",
    "StateSection",
]
