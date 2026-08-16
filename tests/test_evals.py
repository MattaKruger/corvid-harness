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
from deverino_v2.evals.evaluators import EventSequence
from deverino_v2.evals.models import EvalEvent, EvalInput, EvalTurn
from deverino_v2.evals.runner import configure_tracing, make_eval_task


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
                    ArgumentCorrectness(
                        "list_directory", {"path": "."}, match_mode="exact"
                    ),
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
