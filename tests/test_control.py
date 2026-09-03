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
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from corvid_harness import run_repl
from corvid_harness.agent import build_agent
from corvid_harness.control import (
    PauseReason,
    RunControl,
    RunPaused,
    stop_signal_hooks,
)
from corvid_harness.deps import make_deps
from corvid_harness.events import EventBus, EventStore, SessionStarted, ToolReturned
from corvid_harness.prompts import StaticBlock

# --- RunControl projection ----------------------------------------------------


async def test_run_control_counts_consecutive_failures_from_log():
    """Failures increment, a success resets; the log is the source of truth."""
    store = EventStore()
    control = RunControl(max_retries=3)
    for failed in (True, True, False, True, True, True):
        await store.append(
            ToolReturned(session_id="s", tool_name="t", failed=failed, workspace_key="workspace")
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


async def test_run_control_resets_on_session_started():
    """A new agent run discards failures replayed from earlier runs."""
    control = RunControl(max_retries=3)
    bus = EventBus(EventStore(), "workspace")
    bus.subscribe(control.apply)
    await bus.publish(ToolReturned(session_id="prior", tool_name="t", failed=True))
    assert control.consecutive_failures == 1

    await bus.publish(SessionStarted(session_id="current"))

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

    payload = json.dumps({"orchestrator_action_required": True, "content": "please approve this"})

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


def test_repeated_tool_call_executes_twice(tmp_path):
    """Same arguments may be executed again when no per-tool limit is configured."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    def model(messages, info):
        if step["i"] < 2:
            step["i"] += 1
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("list twice", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned)]
    assert len(returns) == 2
    assert all(not returned.failed for returned in returns)
    assert deps.tool_policy._calls == {"list_directory": 2}


# --- Circuit breaker (integration) --------------------------------------------


def test_repeated_successful_calls_do_not_trip_circuit_breaker(tmp_path):
    """The breaker only reacts to handler failures, not repeated successful calls."""
    deps = make_deps(tmp_path)
    deps.run_control.max_retries = 3
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    def model(messages, info):
        step["i"] += 1
        if step["i"] <= 5:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("keep calling", deps=deps)

    assert deps.run_control.consecutive_failures == 0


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


def _streaming(function) -> FunctionModel:
    """Serve one request handler over both transports.

    The REPL runs every turn through ``SessionCoordinator``, which drives ``agent.iter()``
    and therefore needs a ``stream_function``. Replaying the handler's parts as stream steps
    keeps one script answering both.
    """

    async def stream_fn(messages, info):
        for index, part in enumerate(function(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args if isinstance(part.args, str) else json.dumps(part.args),
                        tool_call_id=part.tool_call_id,
                    )
                }

    return FunctionModel(function, stream_function=stream_fn)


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
    with agent.override(model=_streaming(model)):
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
    import corvid_harness as d2

    orig = d2.usage_limits
    d2.usage_limits = lambda: UsageLimits(request_limit=1)  # type: ignore
    try:
        with agent.override(model=_streaming(model)):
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
    assert "SOUL: Corvid Harness Primary" not in full  # default soul was not registered
