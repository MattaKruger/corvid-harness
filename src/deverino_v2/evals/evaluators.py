"""Application-specific deterministic evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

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
            reason=(f"expected event sequence {self.expected_types!r}, got {actual_types!r}"),
        )


@dataclass(repr=False)
class NormalizedArgumentCorrectness(Evaluator[EvalInput, EvalTurn, None]):
    """Check effective tool arguments while accepting omitted schema defaults."""

    _DEFAULTS: ClassVar[dict[str, dict[str, object]]] = {
        "read_file": {"offset": 0, "limit": 2000},
        "search_files": {"path": ".", "include_glob": "*"},
        "find_files": {"path": "."},
        "list_directory": {"path": "."},
    }

    tool_name: str
    expected_arguments: dict[str, object]
    evaluation_name: str = "normalized_argument_correctness"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        calls = [
            event
            for event in ctx.output.events
            if event.type == "ToolCalled" and event.tool_name == self.tool_name
        ]
        if len(calls) != 1:
            return EvaluationReason(
                value=False,
                reason=f"expected one {self.tool_name!r} call, got {len(calls)}",
            )
        actual = calls[0].arguments
        if actual is None:
            return EvaluationReason(value=False, reason="tool arguments were not valid JSON")

        defaults = self._DEFAULTS.get(self.tool_name, {})
        normalized = {**defaults, **actual}
        expected = {**defaults, **self.expected_arguments}
        if normalized != expected:
            return EvaluationReason(
                value=False,
                reason=f"normalized argument mismatch: expected {expected!r}, got {normalized!r}",
            )
        return EvaluationReason(value=True)


@dataclass(repr=False)
class ToolReturnMatchesCall(Evaluator[EvalInput, EvalTurn, None]):
    """Assert that every recorded tool call has a matching return by name."""

    evaluation_name: str = "tool_return_matches_call"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        pending: list[str] = []
        for event in ctx.output.events:
            if event.type == "ToolCalled":
                if event.tool_name is None:
                    return EvaluationReason(value=False, reason="ToolCalled event has no tool name")
                pending.append(event.tool_name)
            elif event.type == "ToolReturned":
                if event.tool_name is None:
                    return EvaluationReason(
                        value=False, reason="ToolReturned event has no tool name"
                    )
                if not pending:
                    return EvaluationReason(
                        value=False,
                        reason=f"unexpected ToolReturned for {event.tool_name!r}",
                    )
                expected = pending.pop(0)
                if event.tool_name != expected:
                    return EvaluationReason(
                        value=False,
                        reason=(
                            f"ToolReturned for {event.tool_name!r} matched "
                            f"ToolCalled for {expected!r}"
                        ),
                    )
        if pending:
            return EvaluationReason(value=False, reason=f"missing ToolReturned for {pending[0]!r}")
        return EvaluationReason(value=True)


__all__ = ["EventSequence", "ToolReturnMatchesCall"]
