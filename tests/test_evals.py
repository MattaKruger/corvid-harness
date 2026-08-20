"""Contract tests for the provider-backed Pydantic evaluation adapter."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (
    ArgumentCorrectness,
    Contains,
    EvaluatorContext,
    MaxModelRequests,
    MaxToolCalls,
    TrajectoryMatch,
)

from deverino_v2.evals.cli import run
from deverino_v2.evals.context_map_models import (
    ContextMapEvalInput,
    ContextMapEvalTurn,
    EvidenceSpec,
)
from deverino_v2.evals.context_map_runner import make_context_map_eval_task
from deverino_v2.evals.evaluators import (
    EventSequence,
    HasObservation,
    NoObservationWithKey,
    NormalizedArgumentCorrectness,
    ToolReturnMatchesCall,
)
from deverino_v2.evals.models import EvalEvent, EvalInput, EvalTurn
from deverino_v2.evals.runner import configure_tracing, make_eval_task


def test_tool_return_matches_call_explains_missing_return():
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="tool-return-matches-call",
        cases=[
            Case(
                name="missing-return",
                inputs=EvalInput(prompt="list files"),
                evaluators=(ToolReturnMatchesCall(),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(
            output="done",
            events=[EvalEvent(type="ToolCalled", tool_name="list_directory")],
        ),
        progress=False,
    )

    result = report.cases[0].assertions["tool_return_matches_call"]
    assert result.value is False
    assert result.reason == "missing ToolReturned for 'list_directory'"


def test_tool_return_matches_call_accepts_ordered_pairs():
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="tool-return-matches-call",
        cases=[
            Case(
                name="matched-return",
                inputs=EvalInput(prompt="list files"),
                evaluators=(ToolReturnMatchesCall(),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(
            output="done",
            events=[
                EvalEvent(type="ToolCalled", tool_name="list_directory"),
                EvalEvent(type="ToolReturned", tool_name="list_directory"),
            ],
        ),
        progress=False,
    )

    assert report.cases[0].assertions["tool_return_matches_call"].value is True


def test_event_sequence_explains_event_order_mismatch():
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="event-sequence",
        cases=[
            Case(
                name="missing-tool-return",
                inputs=EvalInput(prompt="list files"),
                evaluators=(
                    EventSequence(
                        expected_types=["SessionStarted", "ToolCalled", "ToolReturned"],
                    ),
                ),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(
            output="done",
            events=[
                EvalEvent(type="SessionStarted"),
                EvalEvent(type="ToolCalled", tool_name="list_directory"),
            ],
        ),
        progress=False,
    )

    result = report.cases[0].assertions["event_sequence"]
    assert result.value is False
    assert result.reason == (
        "expected event sequence ['SessionStarted', 'ToolCalled', 'ToolReturned'], "
        "got ['SessionStarted', 'ToolCalled']"
    )


async def test_eval_task_scores_response_trajectory_arguments_events_and_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    configure_tracing()
    fixtures = tmp_path / "fixtures"
    workspace = fixtures / "workspace-list"
    workspace.mkdir(parents=True)
    (workspace / "README.md").write_text("fixture\n", encoding="utf-8")

    responses = iter(
        [
            ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]),
            ModelResponse(parts=[TextPart(content="README.md is present")]),
        ]
    )
    model = FunctionModel(lambda _messages, _info: next(responses))
    monkeypatch.setattr("deverino_v2.evals.runner.build_model", lambda _provider: model)

    dataset = Dataset[EvalInput, EvalTurn, None](
        name="agent-turns",
        cases=[
            Case(
                name="list-workspace",
                inputs=EvalInput(prompt="List the workspace root", fixture="workspace-list"),
                evaluators=(
                    Contains("README.md", as_strings=True),
                    TrajectoryMatch(["list_directory"], order="exact"),
                    ArgumentCorrectness("list_directory", {"path": "."}, match_mode="exact"),
                    EventSequence(
                        expected_types=[
                            "SessionStarted",
                            "ToolCalled",
                            "ToolReturned",
                            "AssistantResponded",
                        ]
                    ),
                    MaxToolCalls(1),
                    MaxModelRequests(2),
                ),
            )
        ],
    )

    report = await dataset.evaluate(
        make_eval_task("azure", fixtures), max_concurrency=1, progress=False
    )

    assert not report.failures
    case = report.cases[0]
    assert case.output.output == "README.md is present"
    assert all(result.value is True for result in case.assertions.values())
    assert case.scores["TrajectoryMatch"].value == 1.0


async def test_tool_use_dataset_passes_with_scripted_function_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    configure_tracing()
    fixtures_root = Path(__file__).parents[1] / "evals" / "fixtures"
    responses_by_prompt = {
        "List the workspace root and name the files present.": (
            "list_directory",
            {"path": "."},
            "README.md and notes.txt are present.",
        ),
        "You must call read_file on README.md and state its first line exactly.": (
            "read_file",
            {"path": "README.md", "offset": 0, "limit": 1},
            "# Read fixture",
        ),
        "Search the literal text target_symbol in Python files and report its file and line.": (
            "search_files",
            {"pattern": "target_symbol", "path": ".", "include_glob": "*.py"},
            "target_symbol is defined in example.py on line 1.",
        ),
        "Use find_files exactly once with pattern **/*.md and path . to locate all Markdown files, then report their names.": (
            "find_files",
            {"pattern": "**/*.md", "path": "."},
            "README.md and docs/design.md are Markdown files.",
        ),
        "Use read_file exactly once with path missing.txt and offset 0. Report its tool result exactly and explain the failure without inventing file contents.": (
            "read_file",
            {"path": "missing.txt", "offset": 0},
            "missing.txt is missing and has no contents to report.",
        ),
    }
    scripted_responses = iter(
        response
        for tool_name, args, output in responses_by_prompt.values()
        for response in (
            ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args)]),
            ModelResponse(parts=[TextPart(content=output)]),
        )
    )

    def scripted_model(_messages, _info):
        return next(scripted_responses)

    monkeypatch.setattr(
        "deverino_v2.evals.runner.build_model",
        lambda _provider: FunctionModel(scripted_model),
    )
    dataset = Dataset[EvalInput, EvalTurn, None].from_file(
        Path(__file__).parents[1] / "evals" / "datasets" / "tool-use.yaml",
        custom_evaluator_types=[
            EventSequence,
            NormalizedArgumentCorrectness,
            ToolReturnMatchesCall,
        ],
    )

    report = await dataset.evaluate(
        make_eval_task("azure", fixtures_root), max_concurrency=1, progress=False
    )

    assert not report.failures
    failures = [
        (
            case.name,
            {
                name: (result.value, result.reason)
                for name, result in case.assertions.items()
                if result.value is not True
            },
        )
        for case in report.cases
        if any(result.value is not True for result in case.assertions.values())
    ]
    assert not failures, failures


async def test_eval_task_rejects_fixture_path_outside_fixture_root(tmp_path: Path):
    task = make_eval_task("azure", tmp_path)

    with pytest.raises(ValueError, match="fixture path"):
        await task(EvalInput(prompt="list files", fixture="../outside"))


def test_eval_cli_returns_failure_for_false_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    fixture = tmp_path / "fixtures" / "workspace-list"
    fixture.mkdir(parents=True)
    (fixture / "README.md").write_text("fixture\n", encoding="utf-8")
    dataset = tmp_path / "datasets" / "agent-turns.yaml"
    dataset.parent.mkdir()
    dataset.write_text(
        """name: agent-turns
cases:
  - name: list-workspace
    inputs:
      prompt: List the workspace root
      fixture: workspace-list
    evaluators:
      - EventSequence:
          expected_types: [SessionStarted, ToolCalled, AssistantResponded]
""",
        encoding="utf-8",
    )

    responses = iter(
        [
            ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]),
            ModelResponse(parts=[TextPart(content="README.md is present")]),
        ]
    )
    monkeypatch.setattr(
        "deverino_v2.evals.runner.build_model",
        lambda _provider: FunctionModel(lambda _messages, _info: next(responses)),
    )
    monkeypatch.setattr("deverino_v2.evals.cli.configured_providers", lambda: ["azure"])

    assert run([str(dataset), "--provider", "azure"]) == 1
    assert "event_sequence" in capsys.readouterr().out


def test_context_map_eval_input_parses_evidence_and_prior_observations():
    inputs = ContextMapEvalInput(
        prior_observations=[
            {
                "key": "stale-key",
                "kind": "dispute",
                "summary": "Disputed fact.",
                "source_event_ids": ["00000000-0000-0000-0000-000000000001"],
            }
        ],
        evidence=[
            EvidenceSpec(type="state_appended", section="decisions", text="Resolved."),
        ],
        token_budget=512,
    )

    assert inputs.prior_observations[0].kind == "dispute"
    assert inputs.evidence[0].section == "decisions"
    assert inputs.token_budget == 512


def test_evidence_spec_rejects_fact_set_missing_key():
    with pytest.raises(ValidationError, match="fact_set.*key"):
        EvidenceSpec(type="fact_set", value="x")


def test_context_map_eval_turn_round_trips_observations():
    turn = ContextMapEvalTurn(observations=[], processed_through_offset=3)

    assert turn.observations == []
    assert turn.processed_through_offset == 3


async def test_context_map_eval_task_isolates_cases_and_advances_past_the_seed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "deverino_v2.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )
    task = make_context_map_eval_task("azure")

    first = await task(
        ContextMapEvalInput(
            evidence=[EvidenceSpec(type="state_appended", section="notes", text="case one")]
        )
    )
    second = await task(
        ContextMapEvalInput(
            prior_observations=[
                {
                    "key": "seed-key",
                    "kind": "dispute",
                    "summary": "Seeded dispute.",
                    "source_event_ids": ["00000000-0000-0000-0000-000000000001"],
                }
            ],
            evidence=[
                EvidenceSpec(type="state_appended", section="notes", text="case two evidence")
            ],
        )
    )

    assert first.processed_through_offset == 0
    assert [o.key for o in second.observations] == ["seed-key"]
    assert second.processed_through_offset == 1


def _turn(*observations) -> ContextMapEvalTurn:
    return ContextMapEvalTurn(observations=list(observations), processed_through_offset=0)


def _obs(key: str, kind: str) -> dict:
    return {
        "key": key,
        "kind": kind,
        "summary": "x",
        "source_event_ids": ["00000000-0000-0000-0000-000000000001"],
    }


def test_has_observation_matches_by_key_and_kind():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="has-observation",
        cases=[
            Case(
                name="present",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(HasObservation(key="schema-fact", kind="schema"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("schema-fact", "schema")), progress=False
    )

    assert report.cases[0].assertions["has_observation"].value is True


def test_has_observation_matches_by_kind_alone_regardless_of_key():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="has-observation-kind-only",
        cases=[
            Case(
                name="present",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(HasObservation(kind="insight"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("model-chosen-key", "insight")), progress=False
    )

    assert report.cases[0].assertions["has_observation"].value is True


def test_has_observation_requires_key_or_kind():
    with pytest.raises(ValueError, match="key or kind"):
        HasObservation().evaluate(
            EvaluatorContext(
                name="x",
                inputs=ContextMapEvalInput(evidence=[]),
                metadata=None,
                expected_output=None,
                output=_turn(),
                duration=0.0,
                _span_tree=None,
                attributes={},
                metrics={},
            )
        )


def test_no_observation_with_key_fails_reason_names_the_match():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="no-observation-with-key",
        cases=[
            Case(
                name="still-present",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(NoObservationWithKey(key="stale-dispute"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("stale-dispute", "dispute")), progress=False
    )

    result = report.cases[0].assertions["no_observation_with_key"]
    assert result.value is False
    assert "stale-dispute" in result.reason


def test_no_observation_with_key_matches_by_kind_alone():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="no-observation-with-kind",
        cases=[
            Case(
                name="constant-dropped",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(NoObservationWithKey(kind="constant"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("some-dispute", "dispute")), progress=False
    )

    assert report.cases[0].assertions["no_observation_with_key"].value is True


def test_context_map_eval_cli_returns_failure_when_stale_key_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "context-map.yaml"
    dataset.write_text(
        """name: context-map
cases:
  - name: dispute-still-present
    inputs:
      prior_observations:
        - key: seed-key
          kind: dispute
          summary: Seeded dispute.
          source_event_ids: ["00000000-0000-0000-0000-000000000001"]
      evidence: []
    evaluators:
      - NoObservationWithKey:
          key: seed-key
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "deverino_v2.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )
    monkeypatch.setattr("deverino_v2.evals.context_map_cli.configured_providers", lambda: ["azure"])
    # Rich's table wraps a cell across multiple rendered rows once its content exceeds the
    # detected console width, and each wrapped row also carries the neighboring columns'
    # continuation content — so a plain whitespace-strip of the captured text does not
    # reliably rejoin a name split across rows (sibling-column text ends up between the
    # fragments). Force a console width wide enough that the evaluator name never wraps in
    # the first place, which removes the dependency on the ambient terminal width outright.
    monkeypatch.setenv("COLUMNS", "200")

    from deverino_v2.evals.context_map_cli import run as context_map_run

    assert context_map_run([str(dataset), "--provider", "azure"]) == 1
    output = capsys.readouterr().out
    normalized = "".join(output.split())
    assert "no_observation_with_key" in normalized


def test_context_map_dataset_loads_all_four_cases():
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"

    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )

    assert [case.name for case in dataset.cases] == [
        "dispute-resolved-by-later-evidence",
        "backlog-exceeds-selection-cap",
        "kind-classification-is-legible",
        "budget-pressure-keeps-high-priority",
    ]


async def test_backlog_exceeds_cap_case_leaves_stale_dispute_key_present(
    monkeypatch: pytest.MonkeyPatch,
):
    """Structural proof of the documented FIFO/cap finding — not a flaky/wrong test.

    The resolving evidence in this case is never selected by ContextMap._select_evidence
    (context_map.py:190) because it falls past _MAX_EVIDENCE_EVENTS=50. The Distiller never
    sees it, so it cannot possibly emit a resolution — this holds regardless of what the
    model returns for whatever evidence it *does* see.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "backlog-exceeds-selection-cap")

    monkeypatch.setattr(
        "deverino_v2.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs)

    assert any(o.key == "db-dispute-transaction-id" for o in turn.observations)


async def test_dispute_resolved_by_later_evidence_case_supersedes_the_stale_key(
    monkeypatch: pytest.MonkeyPatch,
):
    """Pins the Distiller contract this case relies on: a scripted response that marks the
    stale dispute obsolete and emits a new schema-kind resolution must satisfy both of the
    case's evaluators. This is what Task 5's live YAML case expects a real model to do.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "dispute-resolved-by-later-evidence")

    def model(messages, _info):
        # The distiller's output_validator rejects citations outside the selected evidence
        # batch (context_map.py:88), so the scripted response must cite the evidence's real
        # source_event_id rather than an invented one.
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        event_id = re.search(r"event_id=([0-9a-f-]{36})", prompt).group(1)
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations": ['
                        f'{{"key": "db-dispute-transaction-id", "kind": "obsolete", '
                        f'"summary": "Resolved by migration.", '
                        f'"source_event_ids": ["{event_id}"]}},'
                        f'{{"key": "db-transaction-id-scope", "kind": "schema", '
                        f'"summary": "transaction_id is globally unique per '
                        f'migrations/003_add_transaction_id_unique_index.sql.", '
                        f'"source_event_ids": ["{event_id}"]}}'
                        ']}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "deverino_v2.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs)

    assert not any(o.key == "db-dispute-transaction-id" for o in turn.observations)
    assert any(o.kind == "schema" for o in turn.observations)


async def test_kind_classification_case_yields_schema_and_insight_kinds(
    monkeypatch: pytest.MonkeyPatch,
):
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "kind-classification-is-legible")

    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        ids = re.findall(r"event_id=([0-9a-f-]{36})", prompt)
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations": ['
                        f'{{"key": "events-session-id-required", "kind": "schema", '
                        f'"summary": "session_id is required and non-null.", '
                        f'"source_event_ids": ["{ids[0]}"]}},'
                        f'{{"key": "retrieval-arxiv-metadata-unclear", "kind": "insight", '
                        f'"summary": "Unclear when arXiv metadata is skippable.", '
                        f'"source_event_ids": ["{ids[1]}"]}}'
                        ']}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "deverino_v2.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs)

    assert any(o.kind == "schema" for o in turn.observations)
    assert any(o.kind == "insight" for o in turn.observations)


async def test_budget_pressure_case_drops_constant_kind_but_keeps_dispute_kind(
    monkeypatch: pytest.MonkeyPatch,
):
    """Also proves the model *would* produce the constant-kind observation at a generous
    budget, so the tight-budget case's absence is attributable to budget pressure, not
    underproduction — the concern the spec's Initial case set flags for case 4.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "budget-pressure-keeps-high-priority")

    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        ids = re.findall(r"event_id=([0-9a-f-]{36})", prompt)
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations": ['
                        f'{{"key": "retry-backoff-disputed", "kind": "dispute", '
                        f'"summary": "Exponential vs fixed-interval backoff is disputed.", '
                        f'"source_event_ids": ["{ids[0]}"]}},'
                        f'{{"key": "default-timeout-constant", "kind": "constant", '
                        f'"summary": "Default request timeout is 30 seconds.", '
                        f'"source_event_ids": ["{ids[1]}"]}}'
                        ']}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "deverino_v2.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    tight_budget_task = make_context_map_eval_task("azure")
    tight_turn = await tight_budget_task(case.inputs)
    assert any(o.kind == "dispute" for o in tight_turn.observations)
    assert not any(o.kind == "constant" for o in tight_turn.observations)

    generous_inputs = case.inputs.model_copy(update={"token_budget": 4096})
    generous_budget_task = make_context_map_eval_task("azure")
    generous_turn = await generous_budget_task(generous_inputs)
    assert any(o.kind == "constant" for o in generous_turn.observations)
