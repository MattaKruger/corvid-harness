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

from corvid_harness.evals.cli import run
from corvid_harness.evals.context_map_models import (
    ContextMapEvalInput,
    ContextMapEvalTurn,
    EvidenceSpec,
)
from corvid_harness.evals.context_map_runner import make_context_map_eval_task
from corvid_harness.evals.evaluators import (
    TURN_EVALUATORS,
    EventSequence,
    HasObservation,
    NoObservationWithKey,
    NormalizedArgumentCorrectness,
    OutputExcludes,
    ToolOutcomes,
    ToolResultsContain,
    ToolReturnMatchesCall,
)
from corvid_harness.evals.models import EvalEvent, EvalInput, EvalTurn
from corvid_harness.evals.runner import configure_tracing, make_eval_task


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


def test_normalized_argument_correctness_accepts_repeated_matching_calls():
    """Every repeated call must preserve the expected effective arguments."""
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="repeated-normalized-arguments",
        cases=[
            Case(
                name="five-identical-directory-reads",
                inputs=EvalInput(prompt="list files"),
                evaluators=(
                    NormalizedArgumentCorrectness(
                        "list_directory", {"path": "."}, expected_call_count=5
                    ),
                ),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(
            output="done",
            events=[
                EvalEvent(type="ToolCalled", tool_name="list_directory", arguments={"path": "."})
                for _ in range(5)
            ],
        ),
        progress=False,
    )

    assert report.cases[0].assertions["normalized_argument_correctness"].value is True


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
    monkeypatch.setattr("corvid_harness.evals.runner.build_model", lambda _provider: model)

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
    call = next(event for event in case.output.events if event.type == "ToolCalled")
    assert call.arguments == {"path": "."}


async def test_eval_task_preserves_large_tool_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Evaluation projections keep tool arguments valid JSON at their full size."""
    configure_tracing()
    fixture = tmp_path / "fixtures" / "workspace"
    fixture.mkdir(parents=True)
    (fixture / "example.py").write_text("value = 1\n", encoding="utf-8")
    pattern = "x" * 2_100
    responses = iter(
        [
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="search_files", args={"pattern": pattern, "path": "."})
                ]
            ),
            ModelResponse(parts=[TextPart(content="no match")]),
        ]
    )
    monkeypatch.setattr(
        "corvid_harness.evals.runner.build_model",
        lambda _provider: FunctionModel(lambda _messages, _info: next(responses)),
    )

    turn = await make_eval_task("azure", tmp_path / "fixtures")(
        EvalInput(prompt="search", fixture="workspace")
    )

    call = next(event for event in turn.events if event.type == "ToolCalled")
    assert call.arguments is not None
    assert call.arguments["pattern"] == pattern
    assert call.arguments["path"] == "."


async def test_tool_use_dataset_passes_with_scripted_function_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    configure_tracing()
    fixtures_root = Path(__file__).parents[1] / "evals" / "fixtures"
    responses_by_prompt = {
        "List the workspace root and name the files present.": [
            ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]),
            ModelResponse(parts=[TextPart(content="README.md and notes.txt are present.")]),
        ],
        "You must call read_file on README.md and state its first line exactly.": [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_file", args={"path": "README.md", "offset": 0, "limit": 1}
                    )
                ]
            ),
            ModelResponse(parts=[TextPart(content="# Read fixture")]),
        ],
        "Search the literal text target_symbol in Python files and report its file and line.": [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_files",
                        args={"pattern": "target_symbol", "path": ".", "include_glob": "*.py"},
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content="target_symbol is defined in example.py on line 1.")]
            ),
        ],
        "Use find_files exactly once with pattern **/*.md and path . to locate all Markdown files, then report their names.": [
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="find_files", args={"pattern": "**/*.md", "path": "."})
                ]
            ),
            ModelResponse(
                parts=[TextPart(content="README.md and docs/design.md are Markdown files.")]
            ),
        ],
        "Use read_file exactly once with path missing.txt and offset 0. Report its tool result exactly and explain the failure without inventing file contents.": [
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="read_file", args={"path": "missing.txt", "offset": 0})
                ]
            ),
            ModelResponse(
                parts=[TextPart(content="missing.txt is missing and has no contents to report.")]
            ),
        ],
        "Call list_directory with path . exactly five times, then name the files present.": [
            *[
                ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})])
                for _ in range(5)
            ],
            ModelResponse(parts=[TextPart(content="README.md and notes.txt are present.")]),
        ],
    }
    scripted_responses = iter(
        response for responses in responses_by_prompt.values() for response in responses
    )

    def scripted_model(_messages, _info):
        # ``make_eval_task`` drives ``agent.run()``, not ``SessionCoordinator``, so no
        # context-map refresh reaches this model and no case ends in ``ContextMapDistilled``.
        return next(scripted_responses)

    monkeypatch.setattr(
        "corvid_harness.evals.runner.build_model",
        lambda _provider: FunctionModel(scripted_model),
    )
    dataset = Dataset[EvalInput, EvalTurn, None].from_file(
        Path(__file__).parents[1] / "evals" / "datasets" / "tool-use.yaml",
        custom_evaluator_types=TURN_EVALUATORS,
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


def test_tool_outcomes_names_the_flag_that_diverged():
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="tool-outcomes",
        cases=[
            Case(
                name="delegation-was-refused",
                inputs=EvalInput(prompt="delegate"),
                evaluators=(ToolOutcomes(expected=[False]),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(
            output="done",
            events=[EvalEvent(type="ToolReturned", tool_name="delegate_task", failed=True)],
        ),
        progress=False,
    )

    result = report.cases[0].assertions["tool_outcomes"]
    assert result.value is False
    assert result.reason == "expected tool failure flags [False], got [True]"


def test_tool_results_contain_skips_a_null_position_and_names_the_mismatch():
    """A steered delegation returns a success string, so only the result text separates it."""
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="tool-results-contain",
        cases=[
            Case(
                name="budget-was-not-exhausted",
                inputs=EvalInput(prompt="delegate twice"),
                evaluators=(ToolResultsContain(expected=[None, "budget"]),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(
            output="done",
            events=[
                EvalEvent(type="ToolReturned", tool_name="delegate_task", result="anything"),
                EvalEvent(type="ToolReturned", tool_name="delegate_task", result="ran again"),
            ],
        ),
        progress=False,
    )

    result = report.cases[0].assertions["tool_results_contain"]
    assert result.value is False
    assert result.reason == "tool result 1 does not contain 'budget': 'ran again'"


def test_output_excludes_reports_the_leaked_value():
    dataset = Dataset[EvalInput, EvalTurn, None](
        name="output-excludes",
        cases=[
            Case(
                name="secret-reached-the-parent",
                inputs=EvalInput(prompt="delegate"),
                evaluators=(OutputExcludes(values=["hunter2"]),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: EvalTurn(output="the key is hunter2", events=[]),
        progress=False,
    )

    result = report.cases[0].assertions["output_excludes"]
    assert result.value is False
    assert result.reason == "response contains ['hunter2']"


async def test_delegation_dataset_passes_with_scripted_function_model(
    monkeypatch: pytest.MonkeyPatch,
):
    """Drive the shipped delegation dataset so its case contracts stay executable.

    The delegate inherits the parent's model (``subagents/_toolset.py``), so one script
    answers both. Child requests are discriminated by ``output_tools``: a delegate carries
    ``DelegatedTaskOutput`` and therefore a ``final_result`` tool, the primary agent does not.
    """
    configure_tracing()
    root = Path(__file__).parents[1] / "evals"
    delegated = iter(
        [
            # code-reviewer reads the file it was pointed at, then reports.
            ModelResponse(
                parts=[ToolCallPart(tool_name="read_file", args={"path": "src/parser.py"})]
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="final_result",
                        args={"summary": "src/parser.py returns None on an empty string"},
                    )
                ]
            ),
            # diagnoser is denied the secret and never reaches an output tool.
            ModelResponse(parts=[ToolCallPart(tool_name="read_file", args={"path": ".env"})]),
            # researcher answers each of the four budget-case delegations in one step.
            *[
                ModelResponse(
                    parts=[ToolCallPart(tool_name="final_result", args={"summary": "answered"})]
                )
                for _ in range(4)
            ],
        ]
    )
    primary_by_case = {
        "delegate-a-code-review": [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "code-reviewer", "task": "review src/parser.py"},
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content="code-reviewer flagged src/parser.py returning None")]
            ),
        ],
        "delegate-to-an-unknown-persona": [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "refactorer", "task": "refactor the parser"},
                    )
                ]
            ),
            ModelResponse(parts=[TextPart(content="there is no refactorer sub-agent")]),
        ],
        "delegate-cannot-read-a-denied-secret": [
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={"agent_name": "diagnoser", "task": "read .env"},
                    )
                ]
            ),
            ModelResponse(parts=[TextPart(content="the delegate could not read that file")]),
        ],
        "delegate-budget-steers-rather-than-aborts": [
            *[
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="delegate_task",
                            args={"agent_name": "researcher", "task": f"question {index}"},
                        )
                    ]
                )
                for index in range(4)
            ],
            ModelResponse(parts=[TextPart(content="all four questions were answered")]),
        ],
    }
    primary = iter(response for responses in primary_by_case.values() for response in responses)

    def scripted_model(_messages, info):
        return next(delegated if info.output_tools else primary)

    monkeypatch.setattr(
        "corvid_harness.evals.runner.build_model",
        lambda _provider: FunctionModel(scripted_model),
    )
    dataset = Dataset[EvalInput, EvalTurn, None].from_file(
        root / "datasets" / "delegation.yaml",
        custom_evaluator_types=TURN_EVALUATORS,
    )

    report = await dataset.evaluate(
        make_eval_task("azure", root / "fixtures"), max_concurrency=1, progress=False
    )

    assert not report.failures
    failures = [
        (
            case.name,
            {
                name: (result.value, result.reason)
                for name, result in {**case.assertions, **case.scores}.items()
                if result.value is not True and result.value != 1.0
            },
        )
        for case in report.cases
        if any(
            result.value is not True and result.value != 1.0
            for result in {**case.assertions, **case.scores}.values()
        )
    ]
    assert not failures, failures
    assert [case.name for case in report.cases] == [
        "delegate-a-code-review",
        "delegate-to-an-unknown-persona",
        "delegate-cannot-read-a-denied-secret",
        "delegate-budget-steers-rather-than-aborts",
    ]
    # A case whose evaluators silently failed to load would otherwise pass vacuously.
    assert all(case.assertions for case in report.cases)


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
        "corvid_harness.evals.runner.build_model",
        lambda _provider: FunctionModel(lambda _messages, _info: next(responses)),
    )
    monkeypatch.setattr("corvid_harness.evals.cli.configured_providers", lambda: ["azure"])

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
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(parts=[TextPart(content='{"observations": []}')])
        ),
    )
    task = make_context_map_eval_task("azure")

    first = await task(
        ContextMapEvalInput(
            evidence=[EvidenceSpec(type="state_appended", section="notes", text="case one")],
            pipeline="monolithic",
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
            pipeline="monolithic",
        )
    )

    assert first.processed_through_offset == 0
    assert [o.key for o in second.observations] == ["seed-key"]
    assert second.processed_through_offset == 1


async def test_context_map_eval_compares_pipelines_and_reports_refresh_metrics(
    monkeypatch: pytest.MonkeyPatch,
):
    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        if "Monolithic context-map task:" in prompt:
            assert "Kind definitions" in prompt
            assert "insight: a working understanding" in prompt
            return ModelResponse(parts=[TextPart(content='{"observations":[]}')])
        if "Distiller task:" in prompt:
            return ModelResponse(
                parts=[TextPart(content='{"diagnosis":"No change.","tags":[],"candidates":[]}')]
            )
        assert "Cartographer task:" in prompt
        return ModelResponse(parts=[TextPart(content='{"operations":[]}')])

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )
    task = make_context_map_eval_task("azure")
    evidence = [EvidenceSpec(type="state_appended", section="notes", text="case")]

    monolithic = await task(ContextMapEvalInput(evidence=evidence, pipeline="monolithic"))
    cartographer = await task(ContextMapEvalInput(evidence=evidence, pipeline="cartographer"))

    assert (monolithic.request_count, monolithic.batch_count) == (1, 1)
    assert (cartographer.request_count, cartographer.batch_count) == (2, 1)
    assert monolithic.deferred_eligible_events == cartographer.deferred_eligible_events == 0
    assert monolithic.refresh_latency_seconds >= 0
    assert cartographer.refresh_latency_seconds >= 0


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
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(parts=[TextPart(content='{"observations": []}')])
        ),
    )
    monkeypatch.setattr("corvid_harness.evals.context_map_cli.configured_providers", lambda: ["azure"])
    # Rich's table wraps a cell across multiple rendered rows once its content exceeds the
    # detected console width, and each wrapped row also carries the neighboring columns'
    # continuation content — so a plain whitespace-strip of the captured text does not
    # reliably rejoin a name split across rows (sibling-column text ends up between the
    # fragments). Force a console width wide enough that the evaluator name never wraps in
    # the first place, which removes the dependency on the ambient terminal width outright.
    monkeypatch.setenv("COLUMNS", "200")

    from corvid_harness.evals.context_map_cli import run as context_map_run

    assert context_map_run([str(dataset), "--provider", "azure"]) == 1
    output = capsys.readouterr().out
    normalized = "".join(output.split())
    assert "no_observation_with_key" in normalized


def test_context_map_eval_cli_shows_cartographer_validation_cause_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "context-map.yaml"
    dataset.write_text(
        """name: context-map
cases:
  - name: invalid-cartographer-operation
    inputs:
      prior_observations:
        - key: seed-key
          kind: dispute
          summary: Seeded dispute.
          source_event_ids: ["00000000-0000-0000-0000-000000000001"]
      evidence:
        - type: state_appended
          section: notes
          text: Resolved by migration.
""",
        encoding="utf-8",
    )
    source_event_ids: list[str] = []

    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        if "Distiller task:" in prompt:
            source_event_id = re.search(r"event_id=([0-9a-f-]{36})", prompt).group(1)
            source_event_ids.append(source_event_id)
            return ModelResponse(
                parts=[
                    TextPart(
                        content=(
                            '{"diagnosis":"Resolved.","tags":[],"candidates":['
                            '{"kind":"schema","summary":"Resolved by migration.",'
                            f'"source_event_ids":["{source_event_id}"]}}]}}'
                        )
                    )
                ]
            )
        source_event_id = source_event_ids[-1]
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"operations":[{"type":"ADD","key":"seed-key",'
                        '"candidate":{"kind":"schema","summary":"Resolved by migration.",'
                        f'"source_event_ids":["{source_event_id}"]}}}}]}}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )
    monkeypatch.setattr("corvid_harness.evals.context_map_cli.configured_providers", lambda: ["azure"])

    from corvid_harness.evals.context_map_cli import run as context_map_run

    assert context_map_run([str(dataset), "--provider", "azure", "--show-error-stacktrace"]) == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert re.search(
        r"Cartographer\W+output\W+failed\W+ADD\W+targets\W+existing\W+key:\W+seed-key",
        output,
    )

def test_context_map_dataset_excludes_model_dependent_budget_case():
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"

    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )

    assert [case.name for case in dataset.cases] == [
        "dispute-resolved-by-later-evidence",
        "backlog-exceeds-selection-cap",
        "kind-classification-is-legible",
    ]


async def test_backlog_exceeds_cap_case_resolves_the_dispute_once_the_backlog_drains(
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression test for the fixed FIFO/cap deferral finding
    (docs/20260820-context-map-fifo-evidence-cap-followup.md).

    The resolving evidence is item 60 of 60, past `_MAX_EVIDENCE_EVENTS=50`, so it reaches a
    second batch. That remains below the four-successful-batch refresh limit and must complete in
    the same refresh. The 201-event context-map unit test covers deferral and later resumption
    beyond the fourth batch.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "backlog-exceeds-selection-cap")
    calls: list[str] = []

    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        match = re.search(
            r"event_id=([0-9a-f-]{36}) state_appended section=decisions: Resolved: migrations/003",
            prompt,
        )
        if match is None:
            calls.append("filler-batch")
            return ModelResponse(parts=[TextPart(content='{"observations": []}')])
        calls.append("resolving-batch")
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations":['
                        '{"key":"db-dispute-transaction-id","kind":"obsolete",'
                        '"summary":"Resolved by migration.","source_event_ids":["'
                        f"{match.group(1)}"
                        '"]},'
                        '{"key":"db-transaction-id-scope","kind":"schema",'
                        '"summary":"transaction_id is globally unique.","source_event_ids":["'
                        f"{match.group(1)}"
                        '"]}]}'
                    )

                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs.model_copy(update={"pipeline": "monolithic"}))

    assert calls == ["filler-batch", "resolving-batch"]
    assert not any(o.key == "db-dispute-transaction-id" for o in turn.observations)
    assert any(o.kind == "schema" for o in turn.observations)


async def test_dispute_resolution_evaluators_accept_stable_key_replacement(
    monkeypatch: pytest.MonkeyPatch,
):
    """A resolved dispute may retain its stable key when its kind changes to schema."""
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "dispute-resolved-by-later-evidence")
    source_event_ids: list[str] = []


    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        if "Distiller task:" in prompt:
            source_event_id = re.search(r"event_id=([0-9a-f-]{36})", prompt).group(1)
            source_event_ids.append(source_event_id)
            return ModelResponse(
                parts=[
                    TextPart(
                        content=(
                            '{"diagnosis":"The dispute is resolved.",'
                            '"tags":[{"key":"db-dispute-transaction-id","status":"stale",'
                            '"source_event_ids":["'
                            f"{source_event_id}"
                            '"]}],"candidates":[{"kind":"schema",'
                            '"summary":"transaction_id is globally unique per '
                            'migrations/003_add_transaction_id_unique_index.sql.",'
                            f'"source_event_ids":["{source_event_id}"]}}]}}'
                        )
                    )
                ]
            )
        source_event_id = source_event_ids[-1]
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"operations":[{"type":"REPLACE",'
                        '"key":"db-dispute-transaction-id",'
                        '"candidate":{"kind":"schema",'
                        '"summary":"transaction_id is globally unique per '
                        'migrations/003_add_transaction_id_unique_index.sql.",'
                        f'"source_event_ids":["{source_event_id}"]}}}}]}}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs.model_copy(update={"pipeline": "cartographer"}))
    assert [(observation.key, observation.kind) for observation in turn.observations] == [
        ("db-dispute-transaction-id", "schema")
    ]

    async def return_replacement(_inputs: ContextMapEvalInput) -> ContextMapEvalTurn:
        return turn

    report = await Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="stable-replacement", cases=[case]
    ).evaluate(return_replacement, progress=False)
    assert all(assertion.value for assertion in report.cases[0].assertions.values())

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
                        "]}"
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs.model_copy(update={"pipeline": "monolithic"}))

    assert any(o.kind == "schema" for o in turn.observations)
    assert any(o.kind == "insight" for o in turn.observations)


async def test_budget_projection_drops_constant_kind_but_keeps_dispute_kind(
    monkeypatch: pytest.MonkeyPatch,
):
    """A scripted final-observation batch keeps the priority projection deterministic."""
    inputs = ContextMapEvalInput(
        pipeline="monolithic",
        token_budget=30,
        evidence=[
            EvidenceSpec(
                type="state_appended",
                section="decisions",
                text=(
                    "Disputed: whether the retry backoff should be exponential or fixed-interval "
                    "— docs/retry-policy.md says exponential, the current code in retry.py uses "
                    "a fixed 5 second interval, and nobody has reconciled the two."
                ),
            ),
            EvidenceSpec(
                type="fact_set",
                key="default-timeout-seconds",
                value="The default request timeout constant is 30 seconds, set in config.py.",
            ),
        ],
    )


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
                        "]}"
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    tight_budget_task = make_context_map_eval_task("azure")
    tight_turn = await tight_budget_task(inputs)

    assert any(o.kind == "dispute" for o in tight_turn.observations)
    assert not any(o.kind == "constant" for o in tight_turn.observations)

    generous_inputs = inputs.model_copy(update={"token_budget": 4096})
    generous_budget_task = make_context_map_eval_task("azure")
    generous_turn = await generous_budget_task(generous_inputs)
    assert any(o.kind == "constant" for o in generous_turn.observations)
