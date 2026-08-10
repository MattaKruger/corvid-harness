"""Deterministic, event-derived workspace context map."""

from __future__ import annotations

import math

from .events import ContextMapDistilled, ContextObservation, EventEnvelope

_KIND_PRIORITY = {
    "dispute": 0,
    "schema": 1,
    "architecture": 2,
    "insight": 3,
    "boundary": 4,
    "entity": 5,
    "result": 6,
    "constant": 7,
}


class ContextMap:
    """Project distilled events into a stable, bounded context block."""

    def __init__(self, token_budget: int = 1024) -> None:
        if token_budget <= 0:
            raise ValueError("context map token budget must be positive")
        self.token_budget = token_budget
        self.processed_through_offset = -1
        self._observations: dict[str, ContextObservation] = {}

    async def apply(self, envelope: EventEnvelope) -> None:
        """Apply one log envelope; unrelated events do not affect this projection."""
        event = envelope.event
        if not isinstance(event, ContextMapDistilled):
            return
        for observation in event.observations:
            if observation.kind == "obsolete":
                self._observations.pop(observation.key, None)
            else:
                self._observations[observation.key] = observation
        self.processed_through_offset = event.processed_through_offset

    @property
    def observations(self) -> tuple[ContextObservation, ...]:
        """Current active observations in deterministic display order."""
        return tuple(self._ordered_observations())

    def render(self) -> str:
        """Render the bounded user-data block, or an empty string when no entry fits."""
        lines: list[str] = []
        remaining = self.token_budget
        for observation in self._ordered_observations():
            line = self._render_observation(observation)
            cost = math.ceil(len(line) / 4)
            if cost <= remaining:
                lines.append(line)
                remaining -= cost
        return "" if not lines else "<context-map>\n" + "\n".join(lines) + "\n</context-map>"

    def _ordered_observations(self) -> list[ContextObservation]:
        return sorted(
            self._observations.values(),
            key=lambda observation: (_KIND_PRIORITY[observation.kind], observation.key),
        )

    @staticmethod
    def _render_observation(observation: ContextObservation) -> str:
        return f"- {observation.kind} [{observation.key}]: {observation.summary}"


__all__ = ["ContextMap"]
