"""Bounded inputs and outputs for context-map Distiller evaluation cases."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from ..events import ContextObservation
from ..events.base import StateSection


class EvidenceSpec(BaseModel):
    """One synthetic eligible event, matching ContextMap._evidence_parts' four kinds."""

    type: Literal["tool_returned", "state_appended", "fact_set", "summary_set"]
    tool_name: str | None = None
    result: str | None = None
    section: StateSection | None = None
    text: str | None = None
    key: str | None = None
    value: str | None = None
    summary: str | None = None

    @model_validator(mode="after")
    def _require_fields_for_type(self) -> Self:
        # Mirrors exactly what context_map_runner._evidence_event reads per branch, so a case
        # author's typo (e.g. `text:` under `type: fact_set` instead of `value:`) fails loudly
        # here instead of silently producing an empty/malformed evidence event.
        required: tuple[str, ...]
        if self.type == "tool_returned":
            required = ("result",)
        elif self.type == "state_appended":
            required = ("section", "text")
        elif self.type == "fact_set":
            required = ("key", "value")
        else:
            required = ("summary",)
        missing = [field for field in required if getattr(self, field) is None]
        if missing:
            raise ValueError(
                f"EvidenceSpec(type={self.type!r}) is missing required field(s): "
                f"{', '.join(missing)}"
            )
        return self


class ContextMapEvalInput(BaseModel):
    """One isolated context-map case with a selectable update pipeline."""

    prior_observations: list[ContextObservation] = Field(default_factory=list)
    evidence: list[EvidenceSpec]
    token_budget: int = 1024
    pipeline: Literal["monolithic", "cartographer"] = "cartographer"


class ContextMapEvalTurn(BaseModel):
    """Bounded projection plus refresh-cost measurements for one evaluation case."""

    observations: list[ContextObservation]
    processed_through_offset: int
    request_count: int = 0
    batch_count: int = 0
    refresh_latency_seconds: float = 0.0
    deferred_eligible_events: int = 0


__all__ = ["ContextMapEvalInput", "ContextMapEvalTurn", "EvidenceSpec"]
