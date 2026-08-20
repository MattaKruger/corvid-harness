"""Contract tests for the provider-backed Pydantic evaluation adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (
    ArgumentCorrectness,
    Contains,
    MaxModelRequests,
    MaxToolCalls,
    TrajectoryMatch,
)

from deverino_v2.evals.cli import run
from deverino_v2.evals.evaluators import (
    EventSequence,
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
