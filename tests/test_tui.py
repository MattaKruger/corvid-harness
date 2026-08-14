"""Headless smoke tests for the Textual TUI over ``agent.iter()``.

Drives :class:`DeverinoTUI` with a :class:`FunctionModel` (no real provider call)
via Textual's ``run_test()`` pilot and calls :meth:`_execute` directly — that
exercises the native ``agent.iter()`` event-stream rendering (text deltas, tool
call/result events, final output) without flaky keypress input.

``agent.iter()`` + ``node.stream(ctx)`` require the model to support *streamed*
requests, so we give :class:`FunctionModel` a ``stream_function`` (not the
non-streaming ``function``). Real providers (Azure/Anthropic) stream natively.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
from pydantic_ai import ModelResponse, TextContent, TextPart
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from textual.widgets import RichLog, Static

from deverino_v2 import tui
from deverino_v2.agent import build_agent
from deverino_v2.deps import make_deps
from deverino_v2.events import StateAppended
from deverino_v2.tui import DeverinoTUI

pytestmark = pytest.mark.asyncio

# The exact union pydantic-ai's stream_function expects (per FunctionModel's
# overload). We only emit ``str`` and tool-call dicts in these tests, but the
# annotation must match the overload for pyrefly.
StreamItem = str | dict[int, DeltaToolCall] | dict[int, DeltaThinkingPart]


# --- a tiny "model" DSL -> stream_function -----------------------------------

def _stream_from(
    steps: list[StreamItem],
) -> FunctionModel:
    """Build a FunctionModel whose stream_function replays ``steps`` per call.

    Each step is either a ``str`` (final text) or a ``dict[int, DeltaToolCall]``
    (a tool request). The list is replayed on every model request; for
    multi-request flows use a stateful inline ``stream_fn`` instead.
    """

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        for step in steps:
            yield step

    return FunctionModel(stream_function=stream_fn)


async def _drive(agent, deps, prompt: str) -> str:
    """Run one turn headless and return the transcript text.

    The transcript must be captured *inside* the ``run_test()`` block — once it
    exits the app is unmounted and the widgets are gone.
    """
    app = DeverinoTUI(agent, deps, label="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()  # let compose() mount the widgets
        await app._execute(prompt)
        await pilot.pause()
        log = app.query_one("#transcript", RichLog)
        return "\n".join(strip.text for strip in log.lines)


# --- tests -------------------------------------------------------------------


async def test_tui_renders_final_output(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=_stream_from(["hello from the agent"])):
        text = await _drive(agent, deps, "hi")

    assert "hello from the agent" in text
    assert "> hi" in text


async def test_tui_shows_working_status_while_waiting_for_model(tmp_path):
    deps = make_deps(tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        entered.set()
        await release.wait()
        yield "done"

    agent = build_agent(deps, model="test")
    app = DeverinoTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app._execute("hi"))
            await entered.wait()

            status = app.query_one("#status", Static)
            try:
                assert "working" in str(status.content)
                assert "refreshing context" in str(status.content)
            finally:
                release.set()
                await task
            assert "working" not in str(status.content)


async def test_tui_main_handles_keyboard_interrupt(monkeypatch):
    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(tui, "run_tui", interrupted)

    tui.main()


async def test_tui_history_preserves_one_marked_context_map_per_turn(tmp_path):
    deps = make_deps(tmp_path)
    evidence = await deps.bus.publish(
        StateAppended(session_id="prior", section="notes", text="keep this")
    )
    calls: list[str] = []

    def response_content(messages) -> str:
        is_distiller = any(
            "Selected evidence:" in str(getattr(part, "content", ""))
            for message in messages
            for part in getattr(message, "parts", [])
        )
        calls.append("distiller" if is_distiller else "primary")
        if is_distiller:
            return (
                '{"observations":[{"key":"architecture","kind":"architecture",'
                '"summary":"The event spine is authoritative.","source_event_ids":["'
                f"{evidence.event.event_id}"
                '"]}]}'
            )
        return "ok"

    def function(messages, info):
        return ModelResponse(parts=[TextPart(content=response_content(messages))])

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        yield response_content(messages)

    agent = build_agent(deps, model="test")
    app = DeverinoTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(function, stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await app._execute("first")
            first_history = list(app.history)
            await app._execute("second")
            second_history = list(app.history)
            await pilot.pause()

    def marked_history(history) -> list[TextContent]:
        return [
            content
            for message in history
            for part in getattr(message, "parts", [])
            if isinstance(part, UserPromptPart)
            for content in ([part.content] if isinstance(part.content, str) else part.content)
            if isinstance(content, TextContent)
            and content.metadata == "deverino_v2.context_map"
        ]

    assert calls[:2] == ["distiller", "primary"]
    events = [envelope.event for envelope in deps.bus.store._events]
    event_types = [type(event).__name__ for event in events]
    assert event_types.index("ContextMapDistilled") < event_types.index("SessionStarted")

    first_marked = marked_history(first_history)
    second_marked = marked_history(second_history)
    assert len(first_marked) == len(second_marked) == 1
    assert [item.metadata for item in first_marked + second_marked] == [
        "deverino_v2.context_map",
        "deverino_v2.context_map",
    ]
    assert [item.content for item in first_marked + second_marked] == [
        deps.context_map.render(),
        deps.context_map.render(),
    ]


async def test_tui_renders_tool_call_and_result(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def ping() -> str:
        """Return pong."""
        return "pong"

    call = {"made": False}

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        if not call["made"]:
            call["made"] = True
            yield {0: DeltaToolCall(name="ping", json_args="{}", tool_call_id="0")}
        else:
            yield "got pong"

    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        text = await _drive(agent, deps, "ping please")

    assert "ping" in text  # tool-call line
    assert "pong" in text  # tool-result line
    assert "got pong" in text  # final output


async def test_tui_surfaces_run_paused(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def needs_human() -> str:
        """A tool that requires a human in the loop."""
        return json.dumps(
            {"orchestrator_action_required": True, "content": "APPROVE: deploy to prod?"}
        )

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        yield {0: DeltaToolCall(name="needs_human", json_args="{}", tool_call_id="0")}

    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        text = await _drive(agent, deps, "do the thing")

    assert "APPROVE: deploy to prod?" in text  # surfaced verbatim
