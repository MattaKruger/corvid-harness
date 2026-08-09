"""The :class:`MemoryRepo` — shared memory, derived from the log.

Latest-wins semantics (resolved decision #4): every ``MemoryWritten`` appends to
the log (history preserved); the projection keeps the newest value per
``(session_id, key)``. The internal store is keyed by ``session_id`` so a log
replay on restart populates every conversation; ``read``/``write`` operate on the
*current* session (set by the blackboard from the conversation id — not the
per-run ``ctx.run_id``, which changes each turn).

A write publishes a :class:`~deverino_v2.events.MemoryWritten` event via the
bus — it never mutates a table directly. The projection subscribes and
materializes the read model, snapshotted at ``last_offset``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..events import EventStore, MemoryWritten
from ..events.base import EventEnvelope

if TYPE_CHECKING:
    from ..events.bus import EventBus


@dataclass
class MemoryRepo:
    """Shared-memory read model + the write path (publishes ``MemoryWritten``).

    Multi-session internally (``_values[session_id][key]``); ``read``/``write``
    use :attr:`session_id` (the current conversation), set by the blackboard.
    ``write`` is the skill-facing ``Writer`` — it publishes an event, it does not
    mutate state directly. Write permission is enforced here (the write path).
    """

    bus: EventBus
    session_id: str = ""
    _values: dict[str, dict[str, str]] = field(default_factory=dict)
    last_offset: int = -1
    _can_write: bool = True

    # --- Writer ---------------------------------------------------------------

    async def write(self, key: str, payload: str | dict[str, Any]) -> None:
        if not self._can_write:
            msg = f"skill has memory=none|read — cannot write memory key {key!r}"
            raise PermissionError(msg)
        body = payload if isinstance(payload, str) else str(payload)
        await self.bus.publish(
            MemoryWritten(session_id=self.session_id, key=key, payload=body)
        )

    # --- Reader ---------------------------------------------------------------

    async def read(self, key: str) -> str | None:
        return self._values.get(self.session_id, {}).get(key)

    async def list_keys(self) -> list[str]:
        return sorted(self._values.get(self.session_id, {}))

    # --- Projection -----------------------------------------------------------

    async def apply(self, envelope: EventEnvelope) -> None:
        event = envelope.event
        if isinstance(event, MemoryWritten):
            self._values.setdefault(event.session_id, {})[event.key] = event.payload
        self.last_offset = envelope.offset

    async def rebuild_from(self, store: EventStore) -> None:
        self._values.clear()
        self.last_offset = -1
        for envelope in await store.read():
            await self.apply(envelope)

    def to_snapshot(self) -> dict[str, dict[str, str]]:
        return {sid: dict(v) for sid, v in self._values.items()}

    def from_snapshot(self, values: dict[str, dict[str, str]], last_offset: int) -> None:
        self._values = {sid: dict(v) for sid, v in values.items()}
        self.last_offset = last_offset


# A thin alias expressing the projection role of the same object.
MemoryProjection = MemoryRepo


__all__ = ["MemoryRepo", "MemoryProjection"]
