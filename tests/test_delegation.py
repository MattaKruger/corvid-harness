"""Delegation on the harness sub-agent capability.

The bespoke runtime this replaces owned a policy lattice, a repository sandbox, and a
delegated-run driver. All three are framework behaviour now, so what is tested here is only
what stayed ours: the bounded read-only profile, the persona roster, and the two properties
the swap is for — a delegate that cannot reach the parent's deps, and delegated spend that
counts against the session ceiling.

``FunctionModel`` throughout, never ``TestModel``: a delegate carries real ``FileSystem``
tools, and ``TestModel`` would call every one of them against the workspace.

See docs/20260822-delegation-on-harness-subagents.md.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai import ModelResponse, RunContext, TextPart
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.filesystem import FileSystem

from corvid_harness.agent import build_agent
from corvid_harness.delegation import (
    DelegatedTaskOutput,
    _bound_output,
    _personas,
    read_only_repo,
)
from corvid_harness.deps import make_deps
from corvid_harness.events import EventStore, ToolCalled, ToolReturned


def _run_context() -> RunContext[object]:
    """A minimal context; `FilteredToolset` only needs one to resolve tool definitions."""
    model = FunctionModel(lambda _m, _i: ModelResponse(parts=[]))
    return RunContext(deps=object(), model=model, usage=RunUsage())


# ---------------------------------------------------------------------------
# The bounded read-only profile
# ---------------------------------------------------------------------------


async def test_a_delegate_holds_only_the_read_half_of_the_filesystem():
    tools = await read_only_repo(Path.cwd()).get_tools(_run_context())

    assert set(tools) == {"read_file", "list_directory", "search_files", "find_files", "file_info"}


async def test_no_delegate_tool_can_reach_the_parent_deps():
    """``SubAgents`` forwards ``Deps``; a tool that cannot take a ``RunContext`` cannot read it."""
    toolset = FileSystem(root_dir=Path.cwd()).get_toolset()

    assert all(not tool.takes_ctx for tool in toolset.tools.values())


async def test_a_denied_secret_is_unreadable_but_a_merely_protected_one_is_not(tmp_path: Path):
    """``protected_patterns`` gates writes only, so the deny list is what hides a secret."""
    (tmp_path / ".env").write_text("AZURE_OPENAI_API_KEY=live\n", encoding="utf-8")

    denied = FileSystem(root_dir=tmp_path, denied_patterns=[".env"]).get_toolset()
    with pytest.raises(ModelRetry, match="denied by pattern"):
        await denied.read_file(".env")

    protected_only = FileSystem(root_dir=tmp_path).get_toolset()
    assert "AZURE_OPENAI_API_KEY" in await protected_only.read_file(".env")


# ---------------------------------------------------------------------------
# The persona roster
# ---------------------------------------------------------------------------


def test_every_bundled_persona_becomes_a_budgeted_delegate(tmp_path: Path):
    roster = _personas(tmp_path)

    assert {sub.agent.name for sub in roster} == {
        "code-reviewer",
        "diagnoser",
        "planner",
        "researcher",
        "summarizer",
    }
    assert all(sub.timeout_seconds == 120.0 and sub.max_calls == 3 for sub in roster)
    # No per-delegate ``usage_limits``: setting one isolates that child's accounting and
    # drops its spend out of the session ceiling (``subagents/_toolset.py:311``).
    assert all(sub.usage_limits is None for sub in roster)


def test_a_workspace_persona_shadows_a_bundled_one(tmp_path: Path):
    personas = tmp_path / "corvid-harness" / "personas"
    personas.mkdir(parents=True)
    (personas / "planner.md").write_text(
        "---\nname: planner\ndescription: local\n---\nLocal body.\n", encoding="utf-8"
    )

    planner = next(sub for sub in _personas(tmp_path) if sub.agent.name == "planner")

    assert planner.agent.description == "local"


@pytest.mark.parametrize(
    ("persona", "expected"),
    [("diagnoser", {"read_file", "list_directory", "search_files", "find_files", "file_info"}), ("planner", set())],
)
async def test_only_a_repo_read_persona_carries_repository_tools(tmp_path, persona, expected):
    """``tools: repo_read`` in the frontmatter is the whole grant table."""
    seen: set[str] = set()

    def record(_messages, info):
        seen.update(tool.name for tool in info.function_tools)
        return ModelResponse(parts=[ToolCallPart("final_result", {"summary": "done"})])

    child = next(sub.agent for sub in _personas(tmp_path) if sub.agent.name == persona)
    await child.run("go", deps=object(), model=FunctionModel(record))

    assert seen == expected


def test_an_oversized_delegated_output_is_refused():
    with pytest.raises(ModelRetry, match="serialized-output limit"):
        _bound_output(DelegatedTaskOutput(summary="x", artifacts={"blob": "y" * 21_000}))


# ---------------------------------------------------------------------------
# The delegate tool inside a real parent run
# ---------------------------------------------------------------------------


def _delegating_model(messages, info):
    """One script for both runs: the child is the one asked for a structured result."""
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart("final_result", {"summary": "delegated work"})])
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart(content="done")])
    return ModelResponse(
        parts=[ToolCallPart("delegate_task", {"agent_name": "researcher", "task": "investigate"})]
    )


async def test_a_delegation_reaches_the_event_log(tmp_path: Path):
    deps = make_deps(tmp_path, event_store=EventStore())
    agent = build_agent(deps, model=FunctionModel(_delegating_model), include_shell=False)

    await agent.run("delegate this", deps=deps)

    calls = [
        envelope.event.tool_name
        for envelope in await deps.bus.store.read()
        if isinstance(envelope.event, ToolCalled | ToolReturned)
    ]
    assert calls == ["delegate_task", "delegate_task"]


async def test_a_child_run_counts_against_the_parent_usage(tmp_path: Path):
    """Decision 3: shared accounting is what puts delegated spend under the session ceiling."""
    deps = make_deps(tmp_path, event_store=EventStore())
    agent = build_agent(deps, model=FunctionModel(_delegating_model), include_shell=False)

    result = await agent.run("delegate this", deps=deps)

    # Two parent requests (delegate, then answer) plus the child's one.
    assert result.usage.requests == 3
