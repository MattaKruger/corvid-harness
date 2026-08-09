"""Storage-agnostic blackboard projections derived from the event log."""

from __future__ import annotations

from ..events.bus import EventBus
from .memory import MemoryRepo
from .session import SessionProjection
from .state_repo import StateRepo


class Blackboard:
    """Blackboard repositories subscribed to the event bus."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.current_session_id = ""
        self.memory = MemoryRepo(bus)
        self.state = StateRepo(bus)
        self.session = SessionProjection()
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)
        bus.subscribe(self.session.apply)

    def set_session(self, session_id: str) -> None:
        self.current_session_id = session_id
        self.memory.session_id = session_id
        self.state.session_id = session_id

    @property
    def projections(self) -> tuple[MemoryRepo, StateRepo, SessionProjection]:
        return (self.memory, self.state, self.session)


__all__ = ["Blackboard"]
