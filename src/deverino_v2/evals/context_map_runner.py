"""Run context-map Distiller evaluation cases against isolated event state."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from ..agent import build_model
from ..context_map import ContextMap
from ..events import (
    BaseEvent,
    ContextMapDistilled,
    EventBus,
    EventStore,
    FactSet,
    StateAppended,
    SummarySet,
    ToolReturned,
)
from .context_map_models import ContextMapEvalInput, ContextMapEvalTurn, EvidenceSpec

ContextMapEvalTask = Callable[[ContextMapEvalInput], Awaitable[ContextMapEvalTurn]]

_SESSION_ID = "context-map-eval"


def _evidence_event(spec: EvidenceSpec) -> BaseEvent:
    if spec.type == "tool_returned":
        return ToolReturned(
            session_id=_SESSION_ID, tool_name=spec.tool_name or "", result=spec.result or ""
        )
    if spec.type == "state_appended":
        return StateAppended(
            session_id=_SESSION_ID, section=spec.section or "notes", text=spec.text or ""
        )
    if spec.type == "fact_set":
        return FactSet(session_id=_SESSION_ID, key=spec.key or "", value=spec.value or "")
    return SummarySet(session_id=_SESSION_ID, summary=spec.summary or "")


def make_context_map_eval_task(provider: str) -> ContextMapEvalTask:
    """Build a task callable for ``Dataset.evaluate`` with per-case isolation.

    ``prior_observations`` is seeded by publishing a real ``ContextMapDistilled`` event
    through the bus (not applied directly to the projection) so it consumes the store's
    real offset 0. Evidence published afterward then lands at offset 1 onward, exactly
    where ``refresh()`` expects to resume — applying the seed out-of-band would otherwise
    desynchronize ``processed_through_offset`` from the store and silently skip the first
    real evidence event.
    """

    async def run_case(inputs: ContextMapEvalInput) -> ContextMapEvalTurn:
        bus = EventBus(EventStore(), "context-map-eval-workspace")
        context_map = ContextMap(bus, token_budget=inputs.token_budget)
        bus.subscribe(context_map.apply)

        if inputs.prior_observations:
            await bus.publish(
                ContextMapDistilled(
                    session_id=_SESSION_ID,
                    observations=list(inputs.prior_observations),
                    processed_through_offset=0,
                )
            )

        for spec in inputs.evidence:
            await bus.publish(_evidence_event(spec))

        await context_map.refresh(build_model(provider), _SESSION_ID)

        return ContextMapEvalTurn(
            observations=list(context_map.observations),
            processed_through_offset=context_map.processed_through_offset,
        )

    return run_case


__all__ = ["ContextMapEvalTask", "make_context_map_eval_task"]
