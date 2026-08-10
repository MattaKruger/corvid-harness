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

import json
import uuid
from collections.abc import AsyncIterator
from typing import Union

import pytest
from pydantic_ai import TextContent
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from textual.widgets import RichLog

from deverino_v2.agent import build_agent
from deverino_v2.deps import make_deps
from deverino_v2.events import ContextMapDistilled, ContextObservation
from deverino_v2.tui import DeverinoTUI

pytestmark = pytest.mark.asyncio

# The exact union pydantic-ai's stream_function expects (per FunctionModel's
# overload). We only emit ``str`` and tool-call dicts in these tests, but the
# annotation must match the overload for pyrefly.
StreamItem = Union[str, dict[int, DeltaToolCall], dict[int, DeltaThinkingPart]]


# --- a tiny "model" DSL -> stream_function -----------------------------------

def _stream_from(
    steps: list[StreamItem],
) -> "FunctionModel":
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


async def test_tui_history_preserves_one_marked_context_map_per_turn(tmp_path):
    deps = make_deps(tmp_path)
    await deps.bus.publish(
        ContextMapDistilled(
            session_id="prior",
            observations=[
                ContextObservation(
                    key="architecture",
                    kind="architecture",
                    summary="The event spine is authoritative.",
                    source_event_ids=[uuid.uuid4()],
                )
            ],
            processed_through_offset=0,
        )
    )
    captured: list[list[TextContent]] = []

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        captured.append(
            [
                content
                for message in messages
                for part in getattr(message, "parts", [])
                if isinstance(part, UserPromptPart)
                for content in ([part.content] if isinstance(part.content, str) else part.content)
                if isinstance(content, TextContent)
                and content.metadata == "deverino_v2.context_map"
            ]
        )
        yield "ok"

    agent = build_agent(deps, model="test")
    app = DeverinoTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await app._execute("first")
            await app._execute("second")
            await pilot.pause()

    assert [len(marked) for marked in captured] == [1, 1]
    assert [marked[0].metadata for marked in captured] == [
        "deverino_v2.context_map",
        "deverino_v2.context_map",
    ]
    assert [marked[0].content for marked in captured] == [deps.context_map.render()] * 2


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
