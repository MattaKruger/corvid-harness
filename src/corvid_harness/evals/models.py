"""Bounded inputs and outputs for agent evaluation cases."""

from __future__ import annotations

from pydantic import BaseModel


class EvalInput(BaseModel):
    """One provider-backed agent turn and its optional fixture tree."""

    prompt: str
    fixture: str | None = None


class EvalEvent(BaseModel):
    """Report-safe projection of one source-of-truth event."""

    type: str
    tool_name: str | None = None
    arguments: dict[str, object] | None = None
    result: str | None = None
    failed: bool | None = None


class EvalTurn(BaseModel):
    """Bounded output from one evaluated agent turn."""

    output: str
    events: list[EvalEvent]

    def __str__(self) -> str:
        """Expose response text to ``Contains(..., as_strings=True)``."""
        return self.output


__all__ = ["EvalEvent", "EvalInput", "EvalTurn"]
