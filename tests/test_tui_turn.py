from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import CancellationToken
from pydantic_ai.messages import NativeToolCallPart, NativeToolReturnPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from pydantic_ai.usage import RunUsage, UsageLimits

from deverino_v2.agent import build_agent
from deverino_v2.config import usage_limits
from deverino_v2.deps import make_deps
from deverino_v2.tui_turn import (
    ProseStarted,
    ThinkingChanged,
    ToolCallStarted,
    ToolResultReceived,
    TurnCancelled,
    TurnCompleted,
    TurnExhausted,
    TurnModelFailed,
    TurnRunner,
)

pytestmark = pytest.mark.asyncio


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
    runner = TurnRunner(agent, deps, limits or usage_limits())
    with agent.override(
        model=FunctionModel(stream_function=lambda messages, info: _stream_from(steps))
    ):
        return [
            event
            async for event in runner.run(
                prompt="hi",
                history=[],
                model=None,
                cancellation_token=CancellationToken(),
            )
        ]


async def test_runner_emits_text_and_completed_history(tmp_path: Path) -> None:
    events = await _events(tmp_path, ["hello"])
    assert events[0] == ProseStarted("hello")
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.output == "hello"
    assert completed.history
    assert isinstance(completed.usage, RunUsage)
    assert completed.usage.requests == 1
    assert completed.usage.total_tokens > 0


async def test_runner_emits_thinking_before_text(tmp_path: Path) -> None:
    events = await _events(tmp_path, [{0: DeltaThinkingPart(content="thinking")}, "answer"])
    assert events.index(ThinkingChanged("thinking")) < events.index(ProseStarted("answer"))
    assert isinstance(events[-1], TurnCompleted)


async def test_runner_flushes_prose_before_tool_call(tmp_path: Path) -> None:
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

    runner = TurnRunner(agent, deps, usage_limits())
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = [
            event
            async for event in runner.run(
                prompt="hi", history=[], model=None, cancellation_token=CancellationToken()
            )
        ]
    assert any(isinstance(event, ToolCallStarted) and event.name == "ping" for event in events)
    assert events.index(ProseStarted("before tool")) < next(
        i for i, event in enumerate(events) if isinstance(event, ToolCallStarted)
    )
    result_index = next(
        i for i, event in enumerate(events) if isinstance(event, ToolResultReceived)
    )
    assert result_index < len(events) - 1
    assert isinstance(events[-1], TurnCompleted)


async def test_runner_maps_usage_limit_to_terminal_event(tmp_path: Path) -> None:
    events = await _events(tmp_path, ["never"], limits=UsageLimits(request_limit=0))
    assert isinstance(events[-1], TurnExhausted)
    assert not any(isinstance(event, TurnCompleted) for event in events)


async def test_runner_maps_token_cancellation_to_terminal_event(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def stream_fn(messages, info):
        entered.set()
        await release.wait()
        yield "not completed"

    token = CancellationToken()
    runner = TurnRunner(agent, deps, usage_limits())
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        task = asyncio.create_task(
            _collect(runner.run(prompt="hi", history=[], model=None, cancellation_token=token))
        )
        await entered.wait()
        token.cancel()
        release.set()
        events = await task
    assert isinstance(events[-1], TurnCancelled)
    assert not any(isinstance(event, TurnCompleted) for event in events)


async def test_runner_recovers_after_raw_empty_tool_args(tmp_path: Path) -> None:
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
            yield {
                0: DeltaToolCall(
                    name="remember", json_args='{"payload": "fixed"}', tool_call_id="b"
                )
            }
        else:
            yield "recovered"

    runner = TurnRunner(agent, deps, usage_limits())
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = [
            event
            async for event in runner.run(
                prompt="hi", history=[], model=None, cancellation_token=CancellationToken()
            )
        ]
    assert seen == ["fixed"]
    assert isinstance(events[-1], TurnCompleted)
    assert not any(isinstance(event, TurnModelFailed) for event in events)


async def test_runner_maps_tool_retry_exhaustion_to_model_failure(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    deps.run_control.max_retries = 0
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def remember(payload: str) -> str:
        """Store a payload."""
        return f"stored:{payload}"

    async def stream_fn(messages, info):
        yield {0: DeltaToolCall(name="remember", json_args="", tool_call_id="x")}

    runner = TurnRunner(agent, deps, usage_limits())
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        events = [
            event
            async for event in runner.run(
                prompt="hi", history=[], model=None, cancellation_token=CancellationToken()
            )
        ]
    assert isinstance(events[-1], TurnModelFailed)
    assert "exceeded max retries" in events[-1].message
    assert not any(isinstance(event, TurnCompleted) for event in events)


async def _collect(stream) -> list[object]:
    return [event async for event in stream]
