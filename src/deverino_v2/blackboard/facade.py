"""Storage-agnostic blackboard projections derived from the event log."""

from __future__ import annotations

from ..events.bus import EventBus
from .memory import MemoryRepo
from .state_repo import StateRepo


class Blackboard:
    """Blackboard repositories subscribed to the event bus."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.memory = MemoryRepo(bus)
        self.state = StateRepo(bus)
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)

    def set_session(self, session_id: str) -> None:
        self.memory.session_id = session_id
        self.state.session_id = session_id


__all__ = ["Blackboard"]
