"""Public contract of :class:`corvid_harness.session.SessionCoordinator`.

Two responsibilities are under test here. The turn stream — the node traversal this module
took over from ``tui_turn.TurnRunner`` — and the session lifecycle the coordinator now owns:
log replay, committed history, and the context-map refresh that must finish before a turn
reports completion.

Every run is driven by ``FunctionModel``. ``TestModel`` would auto-call the FileSystem and
Shell tools with dummy arguments against the real workspace (CLAUDE.md testing policy);
``build_agent(deps, model="test")`` only supplies a placeholder that ``override`` replaces.
The coordinator always streams, so a model that reaches a primary request needs a
``stream_function``; the refresh stages call ``Agent.run()``, so a model that reaches them
needs a plain ``function`` too.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import CancellationToken, ModelResponse, TextPart
from pydantic_ai.messages import NativeToolCallPart, NativeToolReturnPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from pydantic_ai.usage import RunUsage, UsageLimits

from corvid_harness.agent import build_agent
from corvid_harness.deps import make_deps
from corvid_harness.events import SessionStarted, StateAppended
from corvid_harness.session import (
    DerivedRefreshFailed,
    DerivedRefreshFinished,
    DerivedRefreshStarted,
    ProseStarted,
    SessionCoordinator,
    ThinkingChanged,
    ToolCallStarted,
    ToolResultReceived,
    TurnCancelled,
    TurnCompleted,
    TurnExhausted,
    TurnModelFailed,
)

pytestmark = pytest.mark.asyncio


def _prompt_text(messages) -> str:
    return "\n".join(
        str(part.content)
        for message in messages
        for part in getattr(message, "parts", [])
        if hasattr(part, "content")
    )


async def _collect(stream) -> list[object]:
    return [event async for event in stream]


# --- turn stream ---------------------------------------------------------------

_StreamStep = (
    str
    | dict[int, DeltaToolCall]
    | dict[int, DeltaThinkingPart]
    | dict[int, NativeToolCallPart | NativeToolReturnPart]
)


async def _stream_from(steps: list[_StreamStep]) -> AsyncIterator[_StreamStep]:
    for step in steps:
        yield step


async def _events(tmp_path: Path, steps, *, limits=None):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s", limits=limits)
    with agent.override(
        model=FunctionModel(stream_function=lambda messages, info: _stream_from(steps))
    ):
        return await _collect(coordinator.run_turn("hi"))


async def test_turn_emits_text_and_completed_history(tmp_path: Path) -> None:
    events = await _events(tmp_path, ["hello"])
    assert events[0] == ProseStarted("hello")
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.output == "hello"
    assert completed.history
    assert isinstance(completed.usage, RunUsage)
    assert completed.usage.requests == 1
    assert completed.usage.total_tokens > 0


async def test_turn_emits_thinking_before_text(tmp_path: Path) -> None:
    events = await _events(tmp_path, [{0: DeltaThinkingPart(content="thinking")}, "answer"])
    assert events.index(ThinkingChanged("thinking")) < events.index(ProseStarted("answer"))
    assert isinstance(events[-1], TurnCompleted)


async def test_turn_flushes_prose_before_tool_call(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def ping() -> str:
        """Return pong."""
        return "pong"

    called = False

    async def stream_fn(messages, info):
        nonlocal called
        if not called:
            called = True
            yield "before tool"
            yield {1: DeltaToolCall(name="ping", json_args="{}", tool_call_id="0")}
        else:
            yield "after tool"

    coordinator = SessionCoordinator(agent, deps, session_id="s")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = await _collect(coordinator.run_turn("hi"))

    assert any(isinstance(event, ToolCallStarted) and event.name == "ping" for event in events)
    assert events.index(ProseStarted("before tool")) < next(
        i for i, event in enumerate(events) if isinstance(event, ToolCallStarted)
    )
    result_index = next(i for i, event in enumerate(events) if isinstance(event, ToolResultReceived))
    assert result_index < len(events) - 1
    assert isinstance(events[-1], TurnCompleted)


async def test_turn_maps_usage_limit_to_terminal_event(tmp_path: Path) -> None:
    events = await _events(tmp_path, ["never"], limits=UsageLimits(request_limit=0))
    assert isinstance(events[-1], TurnExhausted)
    assert not any(isinstance(event, TurnCompleted) for event in events)


async def test_turn_maps_token_cancellation_to_terminal_event(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def stream_fn(messages, info):
        entered.set()
        await release.wait()
        yield "not completed"

    token = CancellationToken()
    coordinator = SessionCoordinator(agent, deps, session_id="s")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        task = asyncio.create_task(
            _collect(coordinator.run_turn("hi", cancellation_token=token))
        )
        await entered.wait()
        token.cancel()
        release.set()
        events = await task

    assert isinstance(events[-1], TurnCancelled)
    assert not any(isinstance(event, TurnCompleted) for event in events)


async def test_turn_recovers_after_raw_empty_tool_args(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    seen: list[str] = []

    @agent.tool_plain
    def remember(payload: str) -> str:
        """Store a payload."""
        seen.append(payload)
        return f"stored:{payload}"

    calls = 0

    async def stream_fn(messages, info):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Raw empty-string arguments fail schema validation before the tool runs.
            yield {0: DeltaToolCall(name="remember", json_args="", tool_call_id="a")}
        elif calls == 2:
            yield {0: DeltaToolCall(name="remember", json_args='{"payload": "fixed"}', tool_call_id="b")}
        else:
            yield "recovered"

    coordinator = SessionCoordinator(agent, deps, session_id="s")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = await _collect(coordinator.run_turn("hi"))

    assert seen == ["fixed"]
    assert isinstance(events[-1], TurnCompleted)
    assert not any(isinstance(event, TurnModelFailed) for event in events)


async def test_turn_maps_tool_retry_exhaustion_to_model_failure(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    deps.run_control.max_retries = 0
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def remember(payload: str) -> str:
        """Store a payload."""
        return f"stored:{payload}"

    async def stream_fn(messages, info):
        yield {0: DeltaToolCall(name="remember", json_args="", tool_call_id="x")}

    coordinator = SessionCoordinator(agent, deps, session_id="s")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = await _collect(coordinator.run_turn("hi"))

    assert isinstance(events[-1], TurnModelFailed)
    assert "exceeded max retries" in events[-1].message
    assert not any(isinstance(event, TurnCompleted) for event in events)


# --- session lifecycle ----------------------------------------------------------


def _staged_model(calls: list[str], output: str = "done") -> FunctionModel:
    """A model that answers the primary turn and both refresh stages, recording the order."""

    def content(messages) -> str:
        prompt = _prompt_text(messages)
        if "Distiller task:" in prompt:
            calls.append("distiller")
            return '{"diagnosis":"No change.","tags":[],"candidates":[]}'
        if "Cartographer task:" in prompt:
            calls.append("cartographer")
            return '{"operations":[]}'
        calls.append("primary")
        return output

    def function(messages, _info) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=content(messages))])

    async def stream_fn(messages, _info) -> AsyncIterator[str]:
        yield content(messages)

    return FunctionModel(function, stream_function=stream_fn)


async def test_successful_turn_replays_log_refreshes_map_then_commits_history(tmp_path):
    deps = make_deps(tmp_path)
    workspace_key = str(tmp_path.resolve())
    # Appended straight to the store, so only a replay can surface them.
    await deps.bus.store.append(
        SessionStarted(session_id="prior", prompt="replayed", workspace_key=workspace_key)
    )
    await deps.bus.store.append(
        StateAppended(
            session_id="prior", section="notes", text="keep this", workspace_key=workspace_key
        )
    )
    seen: list[str] = []
    deps.bus.subscribe(lambda envelope: seen.append(envelope.event.session_id))
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")
    calls: list[str] = []

    with agent.override(model=_staged_model(calls)):
        events = await _collect(coordinator.run_turn("go"))

    assert seen[:2] == ["prior", "prior"]
    assert calls == ["primary", "distiller", "cartographer"]
    kinds = [type(event).__name__ for event in events]
    # Both derived stages run after the primary result: the context map, then dreaming.
    assert kinds[-5:] == [
        "DerivedRefreshStarted",
        "DerivedRefreshFinished",
        "DerivedRefreshStarted",
        "DerivedRefreshFinished",
        "TurnCompleted",
    ]
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.output == "done"
    assert coordinator.history == completed.history
    # Provenance: the derived event follows the primary response it was distilled from.
    logged = [type(envelope.event).__name__ for envelope in await deps.bus.store.read()]
    assert logged.index("AssistantResponded") < logged.index("ContextMapDistilled")


async def test_cancelled_turn_keeps_committed_history_and_skips_refresh(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")
    entered = asyncio.Event()
    release = asyncio.Event()
    turns = 0

    async def stream_fn(messages, _info) -> AsyncIterator[str]:
        nonlocal turns
        turns += 1
        if turns == 1:
            yield "first complete"
            return
        yield "partial"
        entered.set()
        await release.wait()

    token = CancellationToken()
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        first = await _collect(coordinator.run_turn("first"))
        committed = coordinator.history
        task = asyncio.create_task(
            _collect(coordinator.run_turn("second", cancellation_token=token))
        )
        await entered.wait()
        token.cancel()
        release.set()
        second = await task

    assert isinstance(first[-1], TurnCompleted)
    assert committed
    assert isinstance(second[-1], TurnCancelled)
    assert not any(isinstance(event, DerivedRefreshStarted) for event in second)
    assert coordinator.history == committed


async def test_refresh_failure_keeps_primary_result(tmp_path, monkeypatch):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")

    async def fail(*_args, **_kwargs):
        raise RuntimeError("map unavailable")

    monkeypatch.setattr(deps.context_map, "refresh", fail)

    async def stream_fn(messages, _info) -> AsyncIterator[str]:
        yield "done"

    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = await _collect(coordinator.run_turn("go"))

    assert DerivedRefreshFailed("context_map", "RuntimeError") in events
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.output == "done"
    assert coordinator.history == completed.history


async def test_dreaming_failure_keeps_primary_result(tmp_path, monkeypatch):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")

    async def fail(*_args, **_kwargs):
        raise RuntimeError("consolidation unavailable")

    monkeypatch.setattr(deps.consolidator, "consolidate", fail)

    async def stream_fn(messages, _info) -> AsyncIterator[str]:
        yield "done"

    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = await _collect(coordinator.run_turn("go"))

    assert DerivedRefreshFailed("dreaming", "RuntimeError") in events
    assert DerivedRefreshFinished("context_map") in events
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.output == "done"


async def test_compaction_replaces_history_and_reports_the_change(tmp_path, monkeypatch):
    from corvid_harness.config import settings

    monkeypatch.setattr(settings, "history_compaction_keep_messages", 2)
    summaries: list[str] = []

    def function(messages, _info) -> ModelResponse:
        summaries.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content="summary of earlier work")])

    async def stream_fn(messages, _info) -> AsyncIterator[str]:
        yield "ok"

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model=FunctionModel(function, stream_function=stream_fn))
    coordinator = SessionCoordinator(agent, deps, session_id="s")
    await _collect(coordinator.run_turn("first"))
    await _collect(coordinator.run_turn("second"))

    result = await coordinator.compact("preserve decisions")

    assert result.changed
    assert "Give particular weight to: preserve decisions" in summaries[-1]
    assert coordinator.history == result.history
    assert "Summary of previous conversation:\n\nsummary of earlier work" in _prompt_text(
        result.history
    )


async def test_compaction_without_a_model_names_the_reason(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")
    object.__setattr__(agent, "_model", None)

    with pytest.raises(RuntimeError, match="no active model"):
        await coordinator.compact(None)


async def test_named_session_reaches_the_blackboard(tmp_path):
    deps = make_deps(tmp_path)
    SessionCoordinator(build_agent(deps, model="test"), deps, session_id="conv-a")

    assert deps.blackboard.agent_memory.session_id == "conv-a"
