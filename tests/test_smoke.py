"""Smoke test: the agent constructs on pydantic-ai-harness and the run loop works.

Deliberately minimal — proves the wiring (make_deps -> build_agent -> harness
capabilities + event hooks) without a real model or API key.

We use ``FunctionModel`` (not ``TestModel``) for the run test: ``TestModel`` auto-calls
every available tool with dummy args, which would make FileSystem/Shell mutate a real
workspace with nonsense. ``FunctionModel`` lets us return a plain text response with zero
tool calls, exercising the run loop + deps injection safely.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel

from deverino_v2 import run_repl
from deverino_v2.agent import build_agent
from deverino_v2.deps import make_deps
from deverino_v2.events import ToolCalled, ToolReturned


def _no_tool_calls_model(messages, info):
    return ModelResponse(parts=[TextPart(content="ok")])


def test_agent_constructs_with_harness_capabilities(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    # Walk the agent's toolsets and collect the capability objects wrapped inside
    # any CapabilityOwnedToolset instances.
    capabilities = []
    for ts in agent.toolsets:
        inner = getattr(ts, "toolsets", None) or []
        for sub in inner:
            cap = getattr(sub, "capability", None)
            if cap is not None:
                capabilities.append(type(cap).__name__)

    assert "FileSystem" in capabilities, capabilities
    assert "Shell" in capabilities, capabilities


def test_agent_run_loop_returns_deps_aware_output(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=FunctionModel(_no_tool_calls_model)):
        result = agent.run_sync("ping", deps=deps)

    assert result.output == "ok"


def test_run_publishes_session_and_response_events(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=FunctionModel(_no_tool_calls_model)):
        agent.run_sync("ping", deps=deps)

    events = [e.event for e in deps.bus.store._events]  # noqa: SLF001 - introspect the log
    types = [type(e).__name__ for e in events]
    assert types == ["SessionStarted", "AssistantResponded"], types


def test_run_with_tool_call_publishes_full_event_sequence(tmp_path):
    """End-to-end: a real (read-only) tool call flows through the whole event spine."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    state = {"step": 0}

    def model(messages, info):
        # Step 0: ask the agent to call a safe, read-only FileSystem tool.
        # Step 1: return the final text response.
        if state["step"] == 0:
            state["step"] = 1
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("list the workspace", deps=deps)

    events = [e.event for e in deps.bus.store._events]  # noqa: SLF001 - introspect the log
    types = [type(e).__name__ for e in events]
    assert types == [
        "SessionStarted",
        "ToolCalled",
        "ToolReturned",
        "AssistantResponded",
    ], types
    assert isinstance(events[1], ToolCalled)
    assert isinstance(events[2], ToolReturned)
    assert events[1].tool_name == "list_directory"
    assert events[2].tool_name == "list_directory"


def test_repl_threads_history_across_turns(tmp_path):
    """The REPL is conversational: the second turn sees the first's history."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    # Echo how many user messages the model has seen so far — proves history carried over.
    def model(messages, info):
        user_count = sum(
            1 for m in messages if getattr(m, "parts", None) and any(
                getattr(p, "part_kind", None) == "user-prompt" for p in m.parts
            )
        )
        return ModelResponse(parts=[TextPart(content=f"turn sees {user_count} user msg(s)")])

    captured = []
    out = type("_Out", (), {"write": staticmethod(captured.append)})()
    with agent.override(model=FunctionModel(model)):
        run_repl(
            agent,
            deps,
            inputs=["hello", "again"],
            out=out,
        )

    # Second turn's reply must reflect both user messages (history was threaded).
    assert any("turn sees 2 user msg(s)" in line for line in captured), captured
