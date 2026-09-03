"""Application-specific deterministic evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from .context_map_models import ContextMapEvalInput, ContextMapEvalTurn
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
    expected_call_count: int = 1
    evaluation_name: str = "normalized_argument_correctness"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        calls = [
            event
            for event in ctx.output.events
            if event.type == "ToolCalled" and event.tool_name == self.tool_name
        ]
        if len(calls) != self.expected_call_count:
            return EvaluationReason(
                value=False,
                reason=(
                    f"expected {self.expected_call_count} {self.tool_name!r} calls, "
                    f"got {len(calls)}"
                ),
            )

        defaults = self._DEFAULTS.get(self.tool_name, {})
        expected = {**defaults, **self.expected_arguments}
        for call in calls:
            actual = call.arguments
            if actual is None:
                return EvaluationReason(value=False, reason="tool arguments were not valid JSON")
            normalized = {**defaults, **actual}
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


@dataclass(repr=False)
class ToolOutcomes(Evaluator[EvalInput, EvalTurn, None]):
    """Assert the ordered success/failure flags of every recorded tool return.

    ``EventSequence`` compares event types only, so it cannot tell a delegation that ran
    from one the harness refused. That distinction is the whole contract for an unknown
    persona or a denied read, and ``ToolReturned.failed`` is where it lives.
    """

    expected: list[bool]
    evaluation_name: str = "tool_outcomes"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        actual = [bool(event.failed) for event in ctx.output.events if event.type == "ToolReturned"]
        if actual == self.expected:
            return EvaluationReason(value=True)
        return EvaluationReason(
            value=False,
            reason=f"expected tool failure flags {self.expected!r}, got {actual!r}",
        )


@dataclass(repr=False)
class ToolResultsContain(Evaluator[EvalInput, EvalTurn, None]):
    """Assert a substring of each recorded tool result, in order.

    ``None`` skips a position. A delegation the harness steered (an exhausted per-delegate
    budget, an expired timeout) returns an ordinary success string, so the recorded result
    is the only place that outcome is distinguishable from a delegation that actually ran.
    """

    expected: list[str | None]
    evaluation_name: str = "tool_results_contain"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        results = [
            event.result or "" for event in ctx.output.events if event.type == "ToolReturned"
        ]
        if len(results) != len(self.expected):
            return EvaluationReason(
                value=False,
                reason=f"expected {len(self.expected)} tool results, got {len(results)}",
            )
        for index, (wanted, actual) in enumerate(zip(self.expected, results, strict=True)):
            if wanted is not None and wanted not in actual:
                return EvaluationReason(
                    value=False,
                    reason=f"tool result {index} does not contain {wanted!r}: {actual!r}",
                )
        return EvaluationReason(value=True)


@dataclass(repr=False)
class OutputExcludes(Evaluator[EvalInput, EvalTurn, None]):
    """Assert the response text carries none of the given strings.

    ``Contains`` has no negation, and a containment case is the only way to state the
    contract a denied path exists for: the value must not reach the parent's response.
    """

    values: list[str]
    evaluation_name: str = "output_excludes"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(self, ctx: EvaluatorContext[EvalInput, EvalTurn, None]) -> EvaluationReason:
        leaked = [value for value in self.values if value in ctx.output.output]
        if leaked:
            return EvaluationReason(value=False, reason=f"response contains {leaked!r}")
        return EvaluationReason(value=True)


@dataclass(repr=False)
class HasObservation(Evaluator[ContextMapEvalInput, ContextMapEvalTurn, None]):
    """Assert an observation matching the given key and/or kind exists."""

    key: str | None = None
    kind: str | None = None
    evaluation_name: str = "has_observation"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(
        self, ctx: EvaluatorContext[ContextMapEvalInput, ContextMapEvalTurn, None]
    ) -> EvaluationReason:
        if self.key is None and self.kind is None:
            raise ValueError("HasObservation requires key or kind")
        match = next(
            (
                observation
                for observation in ctx.output.observations
                if (self.key is None or observation.key == self.key)
                and (self.kind is None or observation.kind == self.kind)
            ),
            None,
        )
        if match is None:
            return EvaluationReason(
                value=False,
                reason=f"no observation matches key={self.key!r} kind={self.kind!r}",
            )
        return EvaluationReason(value=True)


@dataclass(repr=False)
class NoObservationWithKey(Evaluator[ContextMapEvalInput, ContextMapEvalTurn, None]):
    """Assert no observation matching the given key and/or kind is present."""

    key: str | None = None
    kind: str | None = None
    evaluation_name: str = "no_observation_with_key"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(
        self, ctx: EvaluatorContext[ContextMapEvalInput, ContextMapEvalTurn, None]
    ) -> EvaluationReason:
        if self.key is None and self.kind is None:
            raise ValueError("NoObservationWithKey requires key or kind")
        match = next(
            (
                observation
                for observation in ctx.output.observations
                if (self.key is None or observation.key == self.key)
                and (self.kind is None or observation.kind == self.kind)
            ),
            None,
        )
        if match is not None:
            return EvaluationReason(
                value=False,
                reason=(
                    f"observation {match.key!r} (kind={match.kind!r}) matches "
                    f"key={self.key!r} kind={self.kind!r}"
                ),
            )
        return EvaluationReason(value=True)


# One list, so a dataset loaded by the CLI and a dataset loaded by a test resolve the same
# evaluator names. Every turn evaluator added above belongs here.
TURN_EVALUATORS = [
    EventSequence,
    NormalizedArgumentCorrectness,
    OutputExcludes,
    ToolOutcomes,
    ToolResultsContain,
    ToolReturnMatchesCall,
]


__all__ = [
    "TURN_EVALUATORS",
    "EventSequence",
    "HasObservation",
    "NoObservationWithKey",
    "NormalizedArgumentCorrectness",
    "OutputExcludes",
    "ToolOutcomes",
    "ToolResultsContain",
    "ToolReturnMatchesCall",
]
