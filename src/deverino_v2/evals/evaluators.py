"""Application-specific deterministic evaluators."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from .models import EvalInput, EvalTurn


@dataclass(repr=False)
class EventSequence(Evaluator[EvalInput, EvalTurn, None]):
    """Assert the ordered event types emitted by an evaluated turn."""

    expected_types: list[str]
    evaluation_name: str = "event_sequence"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        actual_types = [event.type for event in ctx.output.events]
        if actual_types == self.expected_types:
            return EvaluationReason(value=True)
        return EvaluationReason(
            value=False,
            reason=(
                f"expected event sequence {self.expected_types!r}, got {actual_types!r}"
            ),
        )


__all__ = ["EventSequence"]
