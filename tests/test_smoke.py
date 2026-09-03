"""Smoke test: the agent constructs on pydantic-ai-harness and the run loop works.

Deliberately minimal — proves the wiring (make_deps -> build_agent -> harness
capabilities + event hooks) without a real model or API key.

We use ``FunctionModel`` (not ``TestModel``) for the run test: ``TestModel`` auto-calls
every available tool with dummy args, which would make FileSystem/Shell mutate a real
workspace with nonsense. ``FunctionModel`` lets us return a plain text response with zero
tool calls, exercising the run loop + deps injection safely.
"""

from __future__ import annotations

import asyncio
import sys

from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

from corvid_harness import _session_arg, run_repl
from corvid_harness.agent import build_agent
from corvid_harness.blackboard import Blackboard
from corvid_harness.config import settings
from corvid_harness.deps import make_deps
from corvid_harness.events import EventStore, SessionStarted, ToolCalled, ToolReturned
from corvid_harness.session import SessionCoordinator
from corvid_harness.storage import SqlEventStore


def _no_tool_calls_model(messages, info):
    return ModelResponse(parts=[TextPart(content="ok")])


def _streaming(function=_no_tool_calls_model) -> FunctionModel:
    """Serve one request handler over both transports.

    The REPL runs every turn through ``SessionCoordinator``, which drives ``agent.iter()``
    and therefore needs a ``stream_function``; harness compaction still calls the plain
    ``function``. Replaying the handler's text parts as stream steps keeps one script
    answering both.
    """

    async def stream_fn(messages, info):
        for part in function(messages, info).parts:
            if isinstance(part, TextPart):
                yield part.content

    return FunctionModel(function, stream_function=stream_fn)


def _streaming_model(text: str = "ok") -> FunctionModel:
    """A model the coordinator can stream, since it drives every turn through ``iter()``."""

    async def stream_fn(messages, info):
        yield text

    return FunctionModel(_no_tool_calls_model, stream_function=stream_fn)


async def _drain(stream) -> None:
    async for _event in stream:
        pass


def test_make_deps_uses_one_in_memory_store_when_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", "")

    deps = make_deps(tmp_path)

    assert isinstance(deps.bus.store, EventStore)
    assert isinstance(deps.blackboard, Blackboard)
    assert deps.blackboard.bus is deps.bus


def test_make_deps_selects_sql_store_before_bus_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", "sqlite+aiosqlite:///:memory:")

    deps = make_deps(tmp_path)

    assert isinstance(deps.bus.store, SqlEventStore)
    assert deps.blackboard.bus is deps.bus


def test_make_deps_uses_supplied_store_before_configured_database(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", "sqlite+aiosqlite:///:memory:")
    store = EventStore()

    deps = make_deps(tmp_path, event_store=store)

    assert deps.bus.store is store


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
    assert "TieredCompaction" in [
        type(capability).__name__ for capability in agent.root_capability.capabilities
    ]


def test_agent_evaluation_profile_omits_shell_and_adds_instrumentation(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(
        deps,
        model="test",
        include_shell=False,
        instrumentation=InstrumentationSettings(include_content=True),
    )

    capabilities = [type(capability).__name__ for capability in agent.root_capability.capabilities]

    assert "FileSystem" in capabilities, capabilities
    assert "Shell" not in capabilities, capabilities
    assert "Instrumentation" in capabilities, capabilities


def test_agent_run_loop_returns_deps_aware_output(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=FunctionModel(_no_tool_calls_model)):
        result = agent.run_sync("ping", deps=deps)

    assert result.output == "ok"


def test_coordinator_replays_before_publishing_current_run(tmp_path):
    """Replay is a session concern: the coordinator owns it, ``build_agent`` no longer does."""
    deps = make_deps(tmp_path)
    asyncio.run(
        deps.bus.store.append(
            SessionStarted(
                session_id="prior",
                prompt="remember me",
                workspace_key=str(tmp_path.resolve()),
            )
        )
    )
    seen = []
    deps.bus.subscribe(lambda envelope: seen.append(envelope.event.session_id))
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")

    with agent.override(model=_streaming_model()):
        asyncio.run(_drain(coordinator.run_turn("ping")))

    assert seen[0] == "prior"


def test_primary_agent_alone_does_not_replay_the_log(tmp_path):
    """A bare ``agent.run_sync()`` sees only what it publishes; nothing rebuilds projections."""
    deps = make_deps(tmp_path)
    asyncio.run(
        deps.bus.store.append(
            SessionStarted(
                session_id="prior",
                prompt="remember me",
                workspace_key=str(tmp_path.resolve()),
            )
        )
    )
    seen = []
    deps.bus.subscribe(lambda envelope: seen.append(envelope.event.session_id))
    agent = build_agent(deps, model="test")

    with agent.override(model=FunctionModel(_no_tool_calls_model)):
        agent.run_sync("ping", deps=deps)

    assert "prior" not in seen


def test_run_publishes_session_and_response_events(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=FunctionModel(_no_tool_calls_model)):
        agent.run_sync("ping", deps=deps)

    events = [e.event for e in deps.bus.store._events]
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

    events = [e.event for e in deps.bus.store._events]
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


def test_repl_uses_one_coordinator_history_across_turns(tmp_path):
    """The REPL is conversational, and it no longer owns the thread: the coordinator does."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    seen_user_counts: list[int] = []

    def model(messages, info):
        seen_user_counts.append(
            sum(
                1
                for message in messages
                if any(getattr(part, "part_kind", None) == "user-prompt" for part in message.parts)
            )
        )
        return ModelResponse(parts=[TextPart(content="ok")])

    out = type("_Out", (), {"write": staticmethod(lambda _line: None)})()
    with agent.override(model=_streaming(model)):
        history = run_repl(agent, deps, inputs=["first", "second"], out=out)

    assert seen_user_counts == [1, 2]
    assert history


def test_repl_runs_every_turn_on_one_event_loop(tmp_path):
    """A SqlEventStore's pool is bound to the loop that opened it, so the loop must persist."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    loops: list[object] = []

    def model(messages, info):
        loops.append(asyncio.get_running_loop())
        return ModelResponse(parts=[TextPart(content="ok")])

    out = type("_Out", (), {"write": staticmethod(lambda _line: None)})()
    with agent.override(model=_streaming(model)):
        run_repl(agent, deps, inputs=["first", "/compact", "second"], out=out)

    assert len(loops) == 2
    assert loops[0] is loops[1]


def test_repl_compacts_history_without_sending_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 2)
    summary_prompts: list[str] = []
    primary_prompts: list[str] = []

    def message_text(messages) -> str:
        return "\n".join(
            str(getattr(part, "content", "")) for message in messages for part in message.parts
        )

    def model(messages, _info):
        prompt = message_text(messages)
        if "You are a context summarization assistant." in prompt:
            summary_prompts.append(prompt)
            return ModelResponse(parts=[TextPart(content="summary of the first turns")])
        primary_prompts.append(prompt)
        return ModelResponse(parts=[TextPart(content="primary response")])

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model=_streaming(model))
    captured = []
    out = type("_Out", (), {"write": staticmethod(captured.append)})()

    history = run_repl(
        agent,
        deps,
        inputs=["first", "second", "/compact preserve open questions", "after"],
        out=out,
    )

    assert len(summary_prompts) == 1
    assert "Give particular weight to: preserve open questions" in summary_prompts[0]
    assert all("/compact" not in prompt for prompt in primary_prompts)
    assert "Summary of previous conversation:\n\nsummary of the first turns" in message_text(
        history
    )
    assert any("[history compacted:" in line for line in captured), captured


# --- session identity ---------------------------------------------------------


def _run_one_turn(deps, session: str | None):
    agent = build_agent(deps, model="test")
    out = type("_Out", (), {"write": staticmethod(lambda _line: None)})()
    with agent.override(model=_streaming()):
        run_repl(agent, deps, inputs=["hi"], session=session, out=out)


def test_repl_names_the_conversation_when_a_session_is_given(tmp_path):
    """``--session`` is what makes a session-scoped record reachable after a restart."""
    deps = make_deps(tmp_path)

    _run_one_turn(deps, "conv-a")

    assert deps.blackboard.agent_memory.session_id == "conv-a"
    assert deps.blackboard.memory.session_id == "conv-a"


def test_repl_mints_a_fresh_conversation_id_without_a_session(tmp_path):
    first, second = make_deps(tmp_path), make_deps(tmp_path)

    _run_one_turn(first, None)
    _run_one_turn(second, None)

    ids = (first.blackboard.agent_memory.session_id, second.blackboard.agent_memory.session_id)
    assert all(ids)
    assert ids[0] != ids[1]


def test_session_arg_defaults_to_none(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["corvid-harness"])
    assert _session_arg("corvid-harness") is None

    monkeypatch.setattr(sys, "argv", ["corvid-harness", "--session", "conv-a"])
    assert _session_arg("corvid-harness") == "conv-a"
