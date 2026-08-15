"""Storage-agnostic blackboard projections derived from the event log."""

from __future__ import annotations

from ..events.bus import EventBus
from .agent_memory import AgentMemory
from .memory import MemoryRepo
from .state_repo import StateRepo


class Blackboard:
    """Blackboard repositories subscribed to the event bus.

    ``memory`` is the session-scoped scratchpad; ``agent_memory`` is the typed,
    supersedable memory layer. They are separate repos with separate events and
    separate permission keys (see ``agent_memory.py``). The two memory limits are
    passed in rather than read here, so ``make_deps`` stays the one config reader.
    """

    def __init__(
        self,
        bus: EventBus,
        *,
        memory_max_record_chars: int = 800,
        memory_max_hits: int = 8,
    ) -> None:
        self.bus = bus
        self.memory = MemoryRepo(bus)
        self.state = StateRepo(bus)
        self.agent_memory = AgentMemory(
            bus,
            max_record_chars=memory_max_record_chars,
            max_hits=memory_max_hits,
        )
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)
        bus.subscribe(self.agent_memory.apply)

    def set_session(self, session_id: str) -> None:
        self.memory.session_id = session_id
        self.state.session_id = session_id
        self.agent_memory.session_id = session_id


__all__ = ["Blackboard"]
