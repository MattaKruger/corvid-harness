"""Tests for the control plane: RunPaused, the stop-signal hook, the circuit breaker,
the event-spine failure flag, build_agent(assembly=...), and REPL surfacing of pauses.

Design (see docs/20260809-control-plane.md):
- RunPaused is a custom exception raised from a hook; it propagates and aborts agent.run, and
  the REPL catches it. (NOT ToolFailed — that is model-visible "see and adapt", the opposite of
  "stop the run".)
- Most budgets are UsageLimits (framework); the custom breaker owns only consecutive tool
  failures. The stop-signal owns the human-in-loop pause.
- The failure count is derived from ToolReturned(failed=...) on the log (source of truth).
"""

from __future__ import annotations

import json

import pytest
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel

from deverino_v2 import run_repl
from deverino_v2.agent import build_agent
from deverino_v2.control import (
    PauseReason,
    RunControl,
    RunPaused,
    stop_signal_hooks,
)
from deverino_v2.deps import make_deps
from deverino_v2.events import EventBus, EventStore, ToolReturned
from deverino_v2.prompts import StaticBlock

# --- RunControl projection ----------------------------------------------------


async def test_run_control_counts_consecutive_failures_from_log():
    """Failures increment, a success resets; the log is the source of truth."""
    store = EventStore()
    control = RunControl(max_retries=3)
    for failed in (True, True, False, True, True, True):
        await store.append(
            ToolReturned(
                session_id="s", tool_name="t", failed=failed, workspace_key="workspace"
            )
        )
    bus = EventBus(store, "workspace")
    bus.subscribe(control.apply)
    await bus.replay()
    assert control.consecutive_failures == 3  # the trailing run of 3 failures


async def test_run_control_resets_on_success():
    control = RunControl(max_retries=3)
    bus = EventBus(EventStore(), "workspace")
    bus.subscribe(control.apply)
    await bus.publish(ToolReturned(session_id="s", tool_name="t", failed=True))
    await bus.publish(ToolReturned(session_id="s", tool_name="t", failed=True))
    assert control.consecutive_failures == 2
    await bus.publish(ToolReturned(session_id="s", tool_name="t", failed=False))
    assert control.consecutive_failures == 0


# --- Stop-signal hook (unit) ---------------------------------------------------


def _tool_execute_wrap(hooks):
    """Pull the single tool_execute wrap callable off a Hooks object (test helper)."""
    entries = hooks.on._r["wrap_tool_execute"]
    assert entries, "a tool_execute wrap is registered"
    return entries[0].func


async def test_stop_signal_hook_raises_run_paused_for_action_required():
    """A tool result carrying orchestrator_action_required trips RunPaused with content."""
    hooks = stop_signal_hooks()
    wrap = _tool_execute_wrap(hooks)

    payload = json.dumps(
        {"orchestrator_action_required": True, "content": "please approve this"}
    )

    class _Ctx:
        deps = None
        run_id = "r"

    async def handler(args):
        return payload

    call = ToolCallPart(tool_name="t", args={})
    with pytest.raises(RunPaused) as exc_info:
        await wrap(_Ctx(), call=call, tool_def=None, args={}, handler=handler)
    assert exc_info.value.reason == PauseReason.human_action_required
    assert exc_info.value.content == "please approve this"


async def test_stop_signal_hook_passes_through_non_flagged_results():
    hooks = stop_signal_hooks()
    wrap = _tool_execute_wrap(hooks)

    class _Ctx:
        deps = None
        run_id = "r"

    async def handler(args):
        return "just a normal result"

    call = ToolCallPart(tool_name="t", args={})
    out = await wrap(_Ctx(), call=call, tool_def=None, args={}, handler=handler)
    assert out == "just a normal result"


# --- Event-spine failure flag + enforcement -----------------------------------


def test_duplicate_tool_call_publishes_failed_tool_returned(tmp_path):
    """The enforcement hook records a refused call as ToolReturned(failed=True)."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    def model(messages, info):
        if step["i"] < 2:
            step["i"] += 1
            return ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("list twice", deps=deps)

    returns = [
        e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned)
    ]
    assert len(returns) == 2
    assert returns[0].failed is False  # the first call executed
    assert returns[1].failed is True  # the duplicate was refused by policy


# --- Circuit breaker (integration) --------------------------------------------


def test_circuit_breaker_trips_after_consecutive_failures(tmp_path):
    """max_retries consecutive tool failures trip RunPaused before the next call."""
    deps = make_deps(tmp_path)
    deps.run_control.max_retries = 3
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    def model(messages, info):
        # Repeatedly call the same tool with the same args. The first executes; every
        # subsequent one is refused by the dedup guard (failed=True), pushing the failure
        # count up until the circuit trips before a call.
        step["i"] += 1
        return ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})])

    with agent.override(model=FunctionModel(model)), pytest.raises(RunPaused) as exc_info:
        agent.run_sync("keep calling", deps=deps)

    assert exc_info.value.reason == PauseReason.consecutive_failures
    assert exc_info.value.threshold == "3"
    # The projection derived the count from the log.
    assert deps.run_control.consecutive_failures >= 3


def test_failed_read_attempts_reach_the_circuit_breaker(tmp_path):
    """Read errors exhaust the control-plane limit without a framework retry exception."""
    deps = make_deps(tmp_path)
    deps.run_control.max_retries = 3
    agent = build_agent(deps, model="test")

    attempt = 0

    def model(_messages, _info):
        nonlocal attempt
        attempt += 1
        return ModelResponse(
            parts=[ToolCallPart(tool_name="read_file", args={"path": f"missing-{attempt}.py"})]
        )

    with agent.override(model=FunctionModel(model)), pytest.raises(RunPaused) as exc_info:
        agent.run_sync("read unavailable files", deps=deps)

    assert exc_info.value.reason == PauseReason.consecutive_failures
    assert exc_info.value.threshold == "3"
    assert deps.run_control.consecutive_failures == 3


# --- REPL surfacing ------------------------------------------------------------


def test_repl_surfaces_human_action_required_content_unchanged(tmp_path):
    """A tool returning orchestrator_action_required JSON is surfaced verbatim by the REPL."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def needs_human() -> str:
        """A tool that requires a human in the loop."""
        return json.dumps(
            {"orchestrator_action_required": True, "content": "APPROVE: deploy to prod?"}
        )

    def model(messages, info):
        # One tool call, then the run aborts with RunPaused before a second model request.
        return ModelResponse(parts=[ToolCallPart(tool_name="needs_human", args={})])

    captured = []
    out = type("_Out", (), {"write": staticmethod(captured.append)})()
    with agent.override(model=FunctionModel(model)):
        run_repl(agent, deps, inputs=["do the thing"], out=out)

    joined = "\n".join(captured)
    assert "APPROVE: deploy to prod?" in joined  # surfaced verbatim


def test_repl_surfaces_usage_limit_exceeded(tmp_path):
    """When the request_limit is hit, the REPL surfaces a budget-exhausted message."""
    from pydantic_ai.usage import UsageLimits

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def noop() -> str:
        """A no-op tool to force a second model request."""
        return "ok"

    # A model that always asks for a tool call → needs a 2nd model request after the tool
    # returns, which trips request_limit=1.
    def model(messages, info):
        return ModelResponse(parts=[ToolCallPart(tool_name="noop", args={})])

    captured = []
    out = type("_Out", (), {"write": staticmethod(captured.append)})()
    import deverino_v2 as d2

    orig = d2.usage_limits
    d2.usage_limits = lambda: UsageLimits(request_limit=1)  # type: ignore
    try:
        with agent.override(model=FunctionModel(model)):
            run_repl(agent, deps, inputs=["go"], out=out)
    finally:
        d2.usage_limits = orig

    joined = "\n".join(captured)
    assert "budget exhausted" in joined


# --- build_agent(assembly=...) -------------------------------------------------


def test_build_agent_accepts_custom_assembly(tmp_path):
    """A caller-supplied assembly replaces the default system prompt."""
    deps = make_deps(tmp_path)
    custom = [StaticBlock("only", "## Custom Identity\nI am a test agent.")]
    agent = build_agent(deps, model="test", assembly=custom)

    def model(messages, info):
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("ping", deps=deps)

    parts = []
    for m in result.all_messages():
        for p in getattr(m, "parts", []):
            from pydantic_ai.messages import SystemPromptPart

            if isinstance(p, SystemPromptPart):
                parts.append(p.content)
    full = "\n\n".join(parts)
    assert "## Custom Identity" in full
    assert "SOUL: Deverino Primary" not in full  # default soul was not registered
