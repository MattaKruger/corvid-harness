"""The :class:`StateRepo` — durable context, derived from the log.

A :class:`StatePayload` is a *projection*: the repo folds
:class:`~deverino_v2.events.StateAppended`/:class:`~deverino_v2.events.FactSet`/
:class:`~deverino_v2.events.SummarySet` events into a fresh frozen value (no
in-place mutation, no ``version++``/``dirty``). Multi-session internally (keyed
by ``session_id`` on ``apply``); ``read``/``write`` use the *current* session
(the conversation id, set by the blackboard — not the per-run ``ctx.run_id``).
The ``Writer`` methods publish events via the bus; the projection derives.
Snapshotted at ``last_offset``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..events import EventStore, FactSet, StateAppended, SummarySet
from ..events.base import EventEnvelope
from .state import StatePayload

if TYPE_CHECKING:
    from ..events.bus import EventBus


@dataclass
class StateRepo:
    """Durable-state read model + the write path (publishes events)."""

    bus: EventBus
    session_id: str = ""
    _payloads: dict[str, StatePayload] = field(default_factory=dict)
    last_offset: int = -1
    _can_write: bool = True

    @property
    def _payload(self) -> StatePayload:
        return self._payloads.get(self.session_id, StatePayload.empty())

    @property
    def current_payload(self) -> StatePayload:
        """Sync read of the current session's durable payload (for prompt-block render)."""
        return self._payload

    # --- Writer ---------------------------------------------------------------

    async def append(self, section: str, text: str) -> None:
        if not self._can_write:
            msg = f"skill has state=none|read — cannot append to section {section!r}"
            raise PermissionError(msg)
        await self.bus.publish(
            StateAppended(session_id=self.session_id, section=section, text=text)
        )

    async def set_fact(self, key: str, value: str) -> None:
        if not self._can_write:
            msg = f"skill has state=none|read — cannot set fact {key!r}"
            raise PermissionError(msg)
        await self.bus.publish(FactSet(session_id=self.session_id, key=key, value=value))

    async def set_summary(self, summary: str) -> None:
        if not self._can_write:
            msg = "skill has state=none|read — cannot set summary"
            raise PermissionError(msg)
        await self.bus.publish(SummarySet(session_id=self.session_id, summary=summary))

    # --- Reader ---------------------------------------------------------------

    async def load(self) -> StatePayload:
        return self._payload

    # --- Projection -----------------------------------------------------------

    async def apply(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        if isinstance(event, StateAppended):
            cur = self._payloads.get(event.session_id, StatePayload.empty())
            self._payloads[event.session_id] = cur.append(event.section, event.text)  # type: ignore[arg-type]
        elif isinstance(event, FactSet):
            cur = self._payloads.get(event.session_id, StatePayload.empty())
            self._payloads[event.session_id] = cur.set_fact(event.key, event.value)
        elif isinstance(event, SummarySet):
            cur = self._payloads.get(event.session_id, StatePayload.empty())
            self._payloads[event.session_id] = cur.set_summary(event.summary)
        self.last_offset = envelope.offset

    async def rebuild_from(self, store: EventStore) -> None:
        self._payloads.clear()
        self.last_offset = -1
        for envelope in await store.read():
            await self.apply(envelope)

    def to_snapshot(self) -> dict[str, dict]:
        return {sid: p.to_dict() for sid, p in self._payloads.items()}

    def from_snapshot(self, snapshot: dict[str, dict], last_offset: int) -> None:
        self._payloads = {sid: StatePayload.from_dict(p) for sid, p in snapshot.items()}
        self.last_offset = last_offset


__all__ = ["StateRepo"]
