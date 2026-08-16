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
import sys
from collections.abc import AsyncIterator

import pytest
from pydantic_ai import ModelResponse, TextContent, TextPart
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from textual import events
from textual.geometry import Region
from textual.widgets import Markdown, RichLog, Select, Static, TextArea
from textual.widgets.markdown import MarkdownBlock

from deverino_v2 import tui
from deverino_v2.agent import build_agent
from deverino_v2.config import settings
from deverino_v2.deps import make_deps
from deverino_v2.events import StateAppended
from deverino_v2.tui import DeverinoTUI

pytestmark = pytest.mark.asyncio

# The exact union pydantic-ai's stream_function expects (per FunctionModel's
# overload). We only emit ``str`` and tool-call dicts in these tests, but the
# annotation must match the overload for ty.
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


async def test_textarea_enter_inserts_newline(tmp_path):
    deps = make_deps(tmp_path)
    app = DeverinoTUI(build_agent(deps, model="test"), deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        editor = app.query_one("#prompt", TextArea)
        editor.focus()
        await pilot.press("a", "enter", "b")
        assert editor.text == "a\nb"
        assert editor.selection.end == (1, 1)


async def test_textarea_ctrl_enter_submits_exact_multiline_prompt(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    prompts: list[str] = []
    app = DeverinoTUI(agent, deps, label="test")

    async def execute(prompt: str) -> None:
        prompts.append(prompt)

    app._execute = execute
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        editor = app.query_one("#prompt", TextArea)
        editor.focus()
        editor.text = "first line\n\n  second line  "
        await pilot.press("ctrl+enter")
        await pilot.pause()

    assert prompts == ["first line\n\n  second line  "]


async def test_tui_renders_markdown_live_and_in_the_transcript(tmp_path):
    """Assistant prose is markdown: rendered while it streams and once it lands."""
    deps = make_deps(tmp_path)
    streamed = asyncio.Event()
    release = asyncio.Event()
    source = "# Heading\n\n- one\n- two"

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        yield source
        streamed.set()
        await release.wait()

    agent = build_agent(deps, model="test")
    app = DeverinoTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app._execute("hi"))
            await streamed.wait()
            await pilot.pause()

            live = app.query_one("#stream", Markdown)
            try:
                assert live.source == source
                assert live.display
            finally:
                release.set()
                await task

            log = app.query_one("#transcript", RichLog)
            text = "\n".join(strip.text for strip in log.lines)
            # The live pane is reset once the turn ends; the transcript keeps the record.
            assert not live.display

    assert "Heading" in text
    assert "# Heading" not in text  # rendered as a heading, not literal markdown
    assert "• one" in text  # rendered as a bullet, not "- one"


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
    def interrupted(session: str | None = None) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["deverino-tui"])
    monkeypatch.setattr(tui, "run_tui", interrupted)

    tui.main()


async def test_tui_names_the_conversation_when_a_session_is_given(tmp_path):
    """Without ``--session`` the TUI's conversation ends with the process."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    app = DeverinoTUI(agent, deps, label="test", session="conv-a")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert deps.blackboard.agent_memory.session_id == "conv-a"
        log = app.query_one("#transcript", RichLog)
        assert any("session: conv-a" in strip.text for strip in log.lines)

    unnamed = make_deps(tmp_path)
    app = DeverinoTUI(build_agent(unnamed, model="test"), unnamed, label="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert unnamed.blackboard.agent_memory.session_id not in ("", "conv-a")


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


async def test_model_selector_offers_only_configured_providers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "azure_openai_base_url", "https://example.openai.azure.com")
    monkeypatch.setattr(settings, "azure_openai_api_key", "azure-key")
    monkeypatch.setattr(settings, "azure_openai_deployment", "gpt-5.1")
    monkeypatch.setattr(settings, "anthropic_api_key", "anthropic-key")
    monkeypatch.setattr(settings, "anthropic_model", "claude-opus-4-5")

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model=_stream_from(["unused"]))

    async def labels() -> list[str]:
        app = DeverinoTUI(agent, deps, label="test")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            # ``_options`` carries a leading blank entry because ``allow_blank`` is on.
            return [
                str(label)
                for label, value in app.query_one("#model", Select)._options
                if isinstance(value, str)
            ]

    assert await labels() == ["azure:gpt-5.1", "claude-opus-4-5"]

    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert await labels() == ["azure:gpt-5.1"]


async def test_selecting_a_model_routes_the_next_turn_to_it(tmp_path, monkeypatch):
    """A selection must reach ``agent.iter(model=...)``, not just the status label.

    The agent is built with one model and the selector hands back another; only the selected
    one may answer. ``agent.override`` is deliberately not used — it wins over the run-level
    model and would hide the very wiring under test.
    """
    monkeypatch.setattr(settings, "anthropic_api_key", "anthropic-key")
    monkeypatch.setattr(settings, "anthropic_model", "claude-opus-4-5")
    monkeypatch.setattr(tui, "build_model", lambda provider: _stream_from(["from the selection"]))

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model=_stream_from(["from the built-in model"]))

    app = DeverinoTUI(agent, deps, label="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#model", Select).value = "anthropic"
        await pilot.pause()
        await app._execute("hi")
        await pilot.pause()
        log = app.query_one("#transcript", RichLog)
        text = "\n".join(strip.text for strip in log.lines)

    assert "from the selection" in text
    assert "from the built-in model" not in text
    assert "[model: claude-opus-4-5]" in text
    assert app.label == "claude-opus-4-5"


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


# --- selection safety --------------------------------------------------------


def _mouse_down(region: Region) -> events.MouseDown:
    """A click one cell into ``region``.

    Built fresh per call: ``Screen._forward_event`` returns early on ``event.is_forwarded``,
    so a reused instance is silently a no-op the second time.
    """
    return events.MouseDown(
        None,
        x=region.x + 1,
        y=region.y,
        delta_x=0,
        delta_y=0,
        button=1,
        shift=False,
        meta=False,
        ctrl=False,
    )


async def test_a_click_on_a_block_that_left_the_live_pane_does_not_crash(tmp_path):
    """Textual 8.2.8 dereferences a detached widget's parent on mouse-down.

    The live markdown pane removes and mounts block widgets on every delta, and the
    compositor map outlives the DOM by a frame, so the widget under the cursor can already
    be detached. Without :class:`~deverino_v2.tui._SelectionSafeScreen` this raises
    ``AttributeError: 'NoneType' object has no attribute 'region'`` out of
    ``textual/screen.py`` and takes the whole app down.
    """
    deps = make_deps(tmp_path)
    app = DeverinoTUI(build_agent(deps, model="test"), deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app._write_markdown("a paragraph of live assistant prose")
        await pilot.pause()

        block = app.query(MarkdownBlock).first()
        region = app.screen.find_widget(block).region

        # Attached, the click still starts a selection — the guard drops detached widgets,
        # not selection itself.
        app.screen._forward_event(_mouse_down(region))
        assert app.screen._select_state is not None
        app.screen.clear_selection()

        block._detach()  # exactly what App._unregister does when a block is removed
        try:
            app.screen._forward_event(_mouse_down(region))
        finally:
            block._attach(app.query_one("#stream", Markdown))  # keep teardown clean
        assert app.screen._select_state is None

        await app._live_clear()  # stop the MarkdownStream task before the app closes
