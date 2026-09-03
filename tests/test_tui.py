"""Headless smoke tests for the Textual TUI over ``agent.iter()``.

Drives :class:`CorvidHarnessTUI` with a :class:`FunctionModel` (no real provider call)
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
import threading
import time
import types
import uuid
from collections.abc import AsyncIterator
from math import ceil

import pytest
from pydantic_ai import ModelResponse, ModelRetry, TextContent, TextPart
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.function import DeltaThinkingPart, DeltaToolCall, FunctionModel
from pydantic_ai.usage import RunUsage, UsageLimits
from textual import events
from textual.color import Color
from textual.containers import VerticalScroll
from textual.geometry import Region
from textual.selection import SELECT_ALL
from textual.widget import Widget
from textual.widgets import Collapsible, Markdown, Select, Static, TextArea
from textual.widgets.markdown import MarkdownBlock, MarkdownStream

from corvid_harness import session, tui
from corvid_harness.agent import build_agent
from corvid_harness.config import settings
from corvid_harness.deps import make_deps
from corvid_harness.events import ContextMapDistilled, ContextObservation, StateAppended
from corvid_harness.session import SessionCoordinator
from corvid_harness.tui import CORVID_HARNESS_DARK, CorvidHarnessTUI, TurnState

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


def _transcript_text(app: CorvidHarnessTUI) -> str:
    """Everything the conversation column shows, in order.

    ``get_selection(SELECT_ALL)`` is Textual's own text extraction (``widget.py:4213``), so
    this reads the *rendered* text — markdown as the user sees it, not its source — and it
    reaches the blocks nested inside a ``Markdown``, which ``children`` does not.
    """
    column = app.query_one("#transcript", VerticalScroll)
    return "\n".join(
        extracted[0]
        for widget in column.query("*")
        if (extracted := widget.get_selection(SELECT_ALL)) is not None
    )


async def _paced_out(pilot, block: Markdown, source: str, *, limit: float = 2.0) -> None:
    """Wait for the pacer to release everything buffered into ``block``.

    Prose reaches the widget a frame at a time (``tui._drain``), so a test that samples
    mid-turn has to let the buffer empty first. Bounded so a stalled pacer fails the
    assertion that follows rather than hanging the suite.
    """
    deadline = time.monotonic() + limit
    while block.source != source and time.monotonic() < deadline:
        await pilot.pause(tui._TICK)


async def _submit(app: CorvidHarnessTUI, pilot, prompt: str) -> None:
    app.query_one("#prompt", TextArea).text = prompt
    app.post_message(events.Key("ctrl+enter", None))
    await pilot.pause()
    deadline = time.monotonic() + 5
    while app._turn_state is not TurnState.IDLE and time.monotonic() < deadline:
        await pilot.pause()
    assert app._turn_state is TurnState.IDLE


async def _drive(agent, deps, prompt: str) -> str:
    app = CorvidHarnessTUI(agent, deps, label="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _submit(app, pilot, prompt)
        return _transcript_text(app)


def _app_with_held_stream(tmp_path, entered: asyncio.Event, release: asyncio.Event):
    deps = make_deps(tmp_path)

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        yield "partial"
        entered.set()
        await release.wait()
        yield "finished"

    agent = build_agent(deps, model="test")
    return CorvidHarnessTUI(agent, deps, label="test"), agent, FunctionModel(stream_function=stream_fn)


async def _settle_cancelled(app: CorvidHarnessTUI, pilot) -> None:
    deadline = time.monotonic() + 5
    while app._turn_state is not TurnState.IDLE and time.monotonic() < deadline:
        await pilot.pause()
    assert app._turn_state is TurnState.IDLE


# --- tests -------------------------------------------------------------------


async def test_transcript_scrolls_while_model_stream_is_active(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    app, agent, model = _app_with_held_stream(tmp_path, entered, release)

    with agent.override(model=model):
        async with app.run_test(size=(80, 24)) as pilot:
            column = app.query_one("#transcript", VerticalScroll)
            for line in range(80):
                await column.mount(Static(f"history {line}"))
            column.scroll_end(animate=False)
            app.query_one("#prompt", TextArea).text = "go"
            app.post_message(events.Key("ctrl+enter", None))
            await entered.wait()
            baseline = column.scroll_y
            region = app.screen.find_widget(column).region
            app.post_message(
                events.MouseScrollUp(
                    None, region.x + 1, region.y + 1, 0, -1, 0, False, False, False
                )
            )
            await pilot.pause()
            assert column.scroll_y < baseline
            release.set()
            await _settle_cancelled(app, pilot)


async def test_transcript_scrolls_while_sync_skill_tool_is_running(tmp_path, monkeypatch):
    """Wheel events reach ``#transcript`` while a synchronous skill entrypoint runs.

    Prose streaming already keeps the loop free; a synchronous skill ``execute`` must
    not. The skill is discovered through the normal project root, its entrypoint is
    stubbed to a blocking sync callable, and the callable schedules a burst of wheel
    events plus a release. Before the registry offloads sync entrypoints the Textual
    event loop is pinned until release, so the wheel handler cannot run within 100 ms
    of the tool starting.
    """
    skill_dir = tmp_path / "corvid-harness" / "skills" / "blocking"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\n"
        "name: 'blocking'\n"
        "description: 'Blocks until released.'\n"
        "type: 'tool'\n"
        'parameters: {"type": "object", "properties": {}}\n'
        "---\n"
        "body for blocking\n"
    )

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    app = CorvidHarnessTUI(agent, deps, label="test")

    started: dict[str, float] = {}
    handled: dict[str, float] = {}
    geom: dict[str, Region] = {}
    release = threading.Event()

    original_scroll_up = Widget._on_mouse_scroll_up

    def spy_scroll_up(self, event):
        result = original_scroll_up(self, event)
        if self.id == "transcript":
            handled.setdefault("at", time.monotonic())
        return result

    monkeypatch.setattr(Widget, "_on_mouse_scroll_up", spy_scroll_up)

    def blocking_execute(ctx, arguments):
        started["at"] = time.monotonic()
        region = geom["region"]

        def burst() -> None:
            for _ in range(6):
                app.post_message(
                    events.MouseScrollUp(
                        None, region.x + 1, region.y + 1, 0, -1, 0, False, False, False
                    )
                )

        threading.Timer(0.025, burst).start()
        threading.Timer(0.25, release.set).start()
        release.wait()
        return "blocking-tool-finished"

    fake_module = types.ModuleType("corvid_harness_fake_blocking_skill")
    # setattr, not assignment: ModuleType has no static `execute` attribute for ty to check.
    setattr(fake_module, "execute", blocking_execute)  # noqa: B010
    monkeypatch.setattr(
        "corvid_harness.skills.registry._import_skill_module",
        lambda module_name, skill_dir: fake_module,
    )

    state = {"i": 0}

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        state["i"] += 1
        if state["i"] == 1:
            yield {
                0: DeltaToolCall(
                    name="load_capability", json_args='{"id": "skills"}', tool_call_id="0"
                )
            }
        elif state["i"] == 2:
            yield {0: DeltaToolCall(name="blocking", json_args="{}", tool_call_id="1")}
        else:
            yield "done"

    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            column = app.query_one("#transcript", VerticalScroll)
            for line in range(80):
                await column.mount(Static(f"history {line}"))
            column.scroll_end(animate=False)
            await pilot.pause()
            baseline = column.scroll_y
            geom["region"] = app.screen.find_widget(column).region
            app.query_one("#prompt", TextArea).text = "run blocking"
            app.post_message(events.Key("ctrl+enter", None))
            await pilot.pause()
            deadline = time.monotonic() + 5
            while app._turn_state is not TurnState.IDLE and time.monotonic() < deadline:
                await pilot.pause()
            assert app._turn_state is TurnState.IDLE

            assert "at" in started, "the blocking skill entrypoint never ran"
            assert "at" in handled, "the wheel event was never handled"
            assert handled["at"] - started["at"] < 0.1
            assert column.scroll_y < baseline
            text = _transcript_text(app)
            assert "blocking" in text
            assert "done" in text


async def test_escape_cancels_active_turn_and_preserves_partial_prose(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    app, agent, model = _app_with_held_stream(tmp_path, entered, release)

    with agent.override(model=model):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.query_one("#prompt", TextArea).text = "go"
            app.post_message(events.Key("ctrl+enter", None))
            await entered.wait()
            await pilot.press("escape")
            release.set()
            await _settle_cancelled(app, pilot)
            assert "partial" in _transcript_text(app)
            assert "· run cancelled" in _transcript_text(app)
            assert app.query_one("#prompt", TextArea).has_focus


async def test_cancel_button_cancels_active_turn(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    app, agent, model = _app_with_held_stream(tmp_path, entered, release)

    with agent.override(model=model):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.query_one("#prompt", TextArea).text = "go"
            app.post_message(events.Key("ctrl+enter", None))
            await entered.wait()
            await pilot.click("#cancel")
            release.set()
            await _settle_cancelled(app, pilot)
            assert "· run cancelled" in _transcript_text(app)
            assert app._turn_state is TurnState.IDLE


async def test_cancelled_turn_does_not_replace_completed_history(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    app, agent, model = _app_with_held_stream(tmp_path, entered, release)

    calls = 0

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield "first complete"
        else:
            yield "partial"
            entered.set()
            await release.wait()

    model = FunctionModel(stream_function=stream_fn)
    with agent.override(model=model):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, "first")
            completed_history = app._coordinator.history
            app.query_one("#prompt", TextArea).text = "second"
            app.post_message(events.Key("ctrl+enter", None))
            await entered.wait()
            await pilot.press("escape")
            release.set()
            await _settle_cancelled(app, pilot)
            assert app._coordinator.history == completed_history
            assert "partial" in _transcript_text(app)
            assert "· run cancelled" in _transcript_text(app)


async def test_tool_retry_exhaustion_renders_recoverable_model_error(tmp_path):
    deps = make_deps(tmp_path)
    deps.run_control.max_retries = 0
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def remember(payload: str) -> str:
        """Store a payload."""
        return f"stored:{payload}"

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        # Raw empty-string arguments never satisfy the schema, so retries exhaust.
        yield {0: DeltaToolCall(name="remember", json_args="", tool_call_id="x")}

    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, "go")
            assert "⚠ model error: Tool '" in _transcript_text(app)
            assert app._turn_state is TurnState.IDLE
            assert app.query_one("#prompt", TextArea).text == ""


async def test_second_submission_is_ignored_while_turn_is_active(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    app, agent, model = _app_with_held_stream(tmp_path, entered, release)
    prompts: list[str] = []

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        prompts.extend(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(getattr(part, "content", None), str)
            and str(part.content) in {"first", "second"}
        )
        entered.set()
        await release.wait()
        yield "done"

    model = FunctionModel(stream_function=stream_fn)
    with agent.override(model=model):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.query_one("#prompt", TextArea).text = "first"
            app.post_message(events.Key("ctrl+enter", None))
            await entered.wait()
            app.query_one("#prompt", TextArea).text = "second"
            app.post_message(events.Key("ctrl+enter", None))
            await pilot.pause()
            assert prompts == ["first"]
            release.set()
            await _settle_cancelled(app, pilot)


async def test_tui_renders_final_output(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=_stream_from(["hello from the agent"])):
        text = await _drive(agent, deps, "hi")

    assert "hello from the agent" in text
    assert "› hi" in text


async def test_textarea_enter_inserts_newline(tmp_path):
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")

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
    app = CorvidHarnessTUI(agent, deps, label="test")

    class FakeCoordinator(SessionCoordinator):
        async def run_turn(self, prompt, *, model=None, cancellation_token=None):
            prompts.append(prompt)
            yield tui.TurnCompleted([], "", RunUsage())

    app._coordinator = FakeCoordinator(agent, deps, session_id="s")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        editor = app.query_one("#prompt", TextArea)
        editor.focus()
        editor.text = "first line\n\n  second line  "
        await pilot.press("ctrl+enter")
        await pilot.pause()

    assert prompts == ["first line\n\n  second line  "]


async def test_streamed_prose_stays_where_it_rendered(tmp_path):
    """The live render and the durable record are one widget, so the turn end moves nothing.

    The layout this replaced streamed into a pane *below* the transcript and wrote the final
    output into the log a second time, so the answer jumped into the box when the turn ended
    and the box resized twice per turn. Against that code the region assertions fail (the
    block sat a row past the transcript's bottom) and the text lands twice.
    """
    deps = make_deps(tmp_path)
    streamed = asyncio.Event()
    release = asyncio.Event()
    source = "# Heading\n\n- one\n- two"

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        yield source
        streamed.set()
        await release.wait()

    agent = build_agent(deps, model="test")
    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.query_one("#prompt", TextArea).text = "hi"
            app.post_message(events.Key("ctrl+enter", None))
            await streamed.wait()
            await pilot.pause()

            column = app.query_one("#transcript", VerticalScroll)
            block = column.query(Markdown).first()
            try:
                await _paced_out(pilot, block, source)
                assert block.source == source
                mid_block = app.screen.find_widget(block).region
                mid_column = app.screen.find_widget(column).region
                assert mid_block in mid_column  # inside the bordered box, not under it
            finally:
                release.set()
                while app._turn_state is not TurnState.IDLE:
                    await pilot.pause()
            await pilot.pause()

            assert block.is_attached
            assert app.screen.find_widget(block).region == mid_block  # no jump
            assert app.screen.find_widget(column).region == mid_column  # no resize
            text = _transcript_text(app)

    assert text.count("Heading") == 1  # rendered once, not re-rendered at the end
    assert "# Heading" not in text  # rendered as a heading, not literal markdown
    assert "one" in text and "- one" not in text  # rendered as a bullet


_ANSWER = (
    "## Append-only event logs\n\nAn append-only log records every change as an immutable "
    "fact, in the order it happened, so the log is the source of truth and every read model "
    "is derived from it.\n\n- one write path assigns the offset\n- projections derive, they "
    "never own\n"
)


async def test_prose_reaches_the_widget_a_frame_at_a_time(tmp_path, monkeypatch):
    """A burst of deltas is released across frames, not written the moment it lands.

    Token-sized deltas arrive in micro-bursts (measured 0.24ms apart at the median) while
    Textual repaints at most every 16.7ms, so writing on arrival put a whole burst on screen
    in one update — the half sentence at a time this fixes. Against that code every delta
    reaches the widget immediately, so the flood lands in one or two frames and the
    chars-per-frame assertion fails by an order of magnitude.
    """
    writes: list[tuple[float, int]] = []
    original = MarkdownStream.write

    async def spy(self, fragment: str) -> None:
        writes.append((time.perf_counter(), len(fragment)))
        await original(self, fragment)

    monkeypatch.setattr(MarkdownStream, "write", spy)

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    # Token-sized deltas yielded with no awaits between them: the flood case, and the worst
    # arrival actually measured (a whole answer inside five frames).
    steps: list[StreamItem] = [_ANSWER[i : i + 5] for i in range(0, len(_ANSWER), 5)]

    with agent.override(model=_stream_from(steps)):
        text = await _drive(agent, deps, "explain the log")

    start = writes[0][0]
    per_frame: dict[int, int] = {}
    for at, size in writes:
        frame = int((at - start) / tui._TICK)
        per_frame[frame] = per_frame.get(frame, 0) + size

    # Doubled to absorb timer jitter — one drain landing in a neighbour's frame must not
    # fail the test. Still far below the ~230 characters the unpaced code puts in one frame.
    ceiling = 2 * (max(tui._MIN_CHARS, ceil(len(_ANSWER) * tui._TICK / tui._MAX_LAG)))
    assert max(per_frame.values()) <= ceiling
    assert len(per_frame) > 20  # spread across frames, not dumped
    assert sum(size for _, size in writes) == len(_ANSWER)  # nothing lost in the buffer
    assert "append-only log records" in text


async def test_prose_finishes_before_a_tool_call_is_logged(tmp_path, monkeypatch):
    """Chrome waits for the prose to drain, or the rest of the answer grows above it.

    Buffering introduced this: the tool line mounts *below* the prose block, so text released
    after it appears higher up the column than a line logged earlier. Without the
    ``_close_prose`` that precedes ``CallToolsNode`` the block is still partial here.
    """
    at_tool_call: list[str] = []
    original_say = CorvidHarnessTUI._say

    def spy(self, line, **kwargs) -> Widget:
        if str(line).startswith("⟡"):
            block = self.query_one("#transcript", VerticalScroll).query(Markdown).first()
            at_tool_call.append(block.source)
        return original_say(self, line, **kwargs)

    monkeypatch.setattr(CorvidHarnessTUI, "_say", spy)

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def ping() -> str:
        """Return pong."""
        return "pong"

    called = {"made": False}

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        if not called["made"]:
            called["made"] = True
            yield _ANSWER
            yield {1: DeltaToolCall(name="ping", json_args="{}", tool_call_id="0")}
        else:
            yield "got pong"

    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        text = await _drive(agent, deps, "ping please")

    assert at_tool_call == [_ANSWER]
    assert "pong" in text


async def test_tui_status_shows_last_completed_turn_token_breakdown(tmp_path):
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app._render_turn_event(
            tui.TurnCompleted([], "", RunUsage(input_tokens=1_234, output_tokens=5_678))
        )

        status = app.query_one("#status", Static)
        assert "last: input=1,234 · output=5,678 · total=6,912" in str(status.content)
        await pilot.pause()
        assert "last: input=1,234 · output=5,678 · total=6,912" in app.export_screenshot().replace(
            "&#160;", " "
        )


async def test_tui_status_shows_configured_total_token_limit(tmp_path):
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")
    app._coordinator = SessionCoordinator(
        app.agent, deps, session_id="s", limits=UsageLimits(total_tokens_limit=10_000)
    )

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app._render_turn_event(
            tui.TurnCompleted([], "", RunUsage(input_tokens=1_234, output_tokens=5_678))
        )

        status = app.query_one("#status", Static)
        assert "last: input=1,234 · output=5,678 · total=6,912/10,000" in str(status.content)


async def test_tui_shows_working_status_while_waiting_for_model(tmp_path):
    deps = make_deps(tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        entered.set()
        await release.wait()
        yield "done"

    agent = build_agent(deps, model="test")
    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.query_one("#prompt", TextArea).text = "hi"
            app.post_message(events.Key("ctrl+enter", None))
            await entered.wait()

            status = app.query_one("#status", Static)
            try:
                assert "working" in str(status.content)
                assert "waiting for model" in str(status.content)
            finally:
                release.set()
                while app._turn_state is not TurnState.IDLE:
                    await pilot.pause()
            assert "working" not in str(status.content)


async def test_tui_surfaces_a_failed_derived_refresh(tmp_path, monkeypatch):
    """A refresh the coordinator could not complete is visible, not silently logged."""
    deps = make_deps(tmp_path)

    async def fail(*_args, **_kwargs):
        raise RuntimeError("map unavailable")

    monkeypatch.setattr(deps.context_map, "refresh", fail)
    agent = build_agent(deps, model=_stream_from(["answered"]))
    app = CorvidHarnessTUI(agent, deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _submit(app, pilot, "go")
        transcript = _transcript_text(app)

    assert "⚠ context_map refresh failed: RuntimeError" in transcript
    assert "answered" in transcript


async def test_tui_main_handles_keyboard_interrupt(monkeypatch):
    def interrupted(session: str | None = None) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["corvid-harness-tui"])
    monkeypatch.setattr(tui, "run_tui", interrupted)

    tui.main()


async def test_tui_names_the_conversation_when_a_session_is_given(tmp_path):
    """Without ``--session`` the TUI's conversation ends with the process."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    app = CorvidHarnessTUI(agent, deps, label="test", session="conv-a")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert deps.blackboard.agent_memory.session_id == "conv-a"
        assert "session: conv-a" in _transcript_text(app)

    unnamed = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(unnamed, model="test"), unnamed, label="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert unnamed.blackboard.agent_memory.session_id not in ("", "conv-a")


async def test_tui_history_preserves_one_marked_context_map_per_turn(tmp_path):
    deps = make_deps(tmp_path)
    # A prior distilled entry, so the first turn has a map to carry: maintenance now runs
    # after the run, and a turn never sees the map its own evidence produces.
    await deps.bus.publish(
        ContextMapDistilled(
            session_id="prior",
            observations=[
                ContextObservation(
                    key="seed",
                    kind="insight",
                    summary="Replayed from the log.",
                    source_event_ids=[uuid.uuid4()],
                )
            ],
            processed_through_offset=0,
        )
    )
    replayed_map = deps.context_map.render()
    evidence = await deps.bus.publish(
        StateAppended(session_id="prior", section="notes", text="keep this")
    )
    calls: list[str] = []

    def response_content(messages) -> str:
        prompt = "\n".join(
            str(getattr(part, "content", ""))
            for message in messages
            for part in getattr(message, "parts", [])
        )
        if "Distiller task:" in prompt:
            calls.append("distiller")
            return (
                '{"diagnosis":"Retain the architecture fact.","tags":[],"candidates":['
                '{"kind":"architecture","summary":"The event spine is authoritative.",'
                '"source_event_ids":["'
                f"{evidence.event.event_id}"
                '"]}]}'
            )
        if "Cartographer task:" in prompt:
            calls.append("cartographer")
            return (
                '{"operations":[{"type":"ADD","key":"architecture",'
                '"candidate":{"kind":"architecture",'
                '"summary":"The event spine is authoritative.",'
                '"source_event_ids":["'
                f"{evidence.event.event_id}"
                '"]}}]}'
            )
        calls.append("primary")
        return "ok"

    def function(messages, info):
        return ModelResponse(parts=[TextPart(content=response_content(messages))])

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        yield response_content(messages)

    agent = build_agent(deps, model="test")
    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(function, stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, "first")
            first_history = app._coordinator.history
            await _submit(app, pilot, "second")
            second_history = app._coordinator.history
            await pilot.pause()

    def marked_history(history) -> list[TextContent]:
        return [
            content
            for message in history
            for part in getattr(message, "parts", [])
            if isinstance(part, UserPromptPart)
            for content in ([part.content] if isinstance(part.content, str) else part.content)
            if isinstance(content, TextContent) and content.metadata == "corvid_harness.context_map"
        ]

    assert calls[:3] == ["primary", "distiller", "cartographer"]
    events = [envelope.event for envelope in deps.bus.store._events]
    event_types = [type(event).__name__ for event in events]
    # The coordinator holds the turn open until refresh lands, so the derived event is in the
    # log — after the response it was distilled from — before ``_submit`` returns.
    assert event_types.index("AssistantResponded") < event_types.index("ContextMapDistilled", 1)

    first_marked = marked_history(first_history)
    second_marked = marked_history(second_history)
    assert len(first_marked) == len(second_marked) == 1
    assert [item.metadata for item in first_marked + second_marked] == [
        "corvid_harness.context_map",
        "corvid_harness.context_map",
    ]
    # The first turn carries the replayed map; the second carries what it distilled.
    assert first_marked[0].content == replayed_map
    assert second_marked[0].content == deps.context_map.render()
    assert first_marked[0].content != second_marked[0].content


async def test_tui_compacts_history_without_starting_a_primary_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 2)
    summary_prompts: list[str] = []

    def message_text(messages) -> str:
        return "\n".join(
            str(getattr(part, "content", "")) for message in messages for part in message.parts
        )

    def summary_fn(messages, _info):
        prompt = message_text(messages)
        assert "transient workspace map" not in prompt
        summary_prompts.append(prompt)
        return ModelResponse(parts=[TextPart(content="summary of earlier work")])

    async def stream_fn(messages, _info) -> AsyncIterator[StreamItem]:
        yield "primary turn should not run"

    deps = make_deps(tmp_path)
    agent = build_agent(
        deps,
        model=FunctionModel(function=summary_fn, stream_function=stream_fn),
    )
    app = CorvidHarnessTUI(agent, deps, label="test")
    app._coordinator._history = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        TextContent("transient workspace map", metadata="corvid_harness.context_map"),
                        TextContent("old request"),
                    ]
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content="old response")]),
        ModelRequest(parts=[UserPromptPart(content="recent request")]),
        ModelResponse(parts=[TextPart(content="recent response")]),
    ]

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _submit(app, pilot, "/compact preserve decisions")
        await pilot.pause()
        transcript = _transcript_text(app)

        assert app._turn_state is TurnState.IDLE
        assert app.query_one("#prompt", TextArea).has_focus

    assert len(summary_prompts) == 1
    assert "Give particular weight to: preserve decisions" in summary_prompts[0]
    assert "Summary of previous conversation:\n\nsummary of earlier work" in message_text(
        app._coordinator.history
    )
    assert "transient workspace map" not in message_text(app._coordinator.history)
    assert "· history compacted: 4 →" in transcript
    assert "primary turn should not run" not in transcript


async def test_tui_compaction_failure_preserves_history(tmp_path, monkeypatch):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model=_stream_from(["ordinary turn"]))
    app = CorvidHarnessTUI(agent, deps, label="test")
    history = [ModelRequest(parts=[UserPromptPart(content="keep this")])]
    app._coordinator._history = list(history)

    async def fail_compaction(*args, **kwargs):
        raise RuntimeError("summary unavailable")

    monkeypatch.setattr(session, "compact_history", fail_compaction, raising=False)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _submit(app, pilot, "/compact")
        await pilot.pause()
        transcript = _transcript_text(app)

    assert app._coordinator.history == history
    assert "⚠ history compaction failed: summary unavailable" in transcript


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

    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, "ping please")
            await pilot.pause()
            text = _transcript_text(app)
            assert len(app.query(Collapsible)) == 0

    assert "ping" in text  # tool-call line
    assert "pong" in text  # tool-result line
    assert "got pong" in text  # final output


# --- presentation: tool-call state, the elapsed clock, the identity badge ------


async def _tool_call_state(tmp_path, tool_name: str, body) -> tuple[set[str], dict]:
    """Drive one turn calling ``tool_name``, and report how its call entry ended up.

    Returns the classes on the transcript's tool-call entry and whatever is left in the
    open-call map. Both are read inside ``run_test``, because the DOM is gone once the
    pilot's context exits.
    """
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    agent.tool_plain(body)
    call = {"made": False}

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        if not call["made"]:
            call["made"] = True
            yield {0: DeltaToolCall(name=tool_name, json_args="{}", tool_call_id="c-1")}
        else:
            yield "done"

    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, f"run {tool_name}")
            await pilot.pause()
            column = app.query_one("#transcript", VerticalScroll)
            line = column.query(".tool").only_one(Static)
            return set(line.classes), dict(app._tool_widgets)


async def test_tui_marks_a_succeeded_tool_call(tmp_path):
    """The call entry is recoloured in place, so an outcome reads without its output."""

    def ping() -> str:
        """Return pong."""
        return "pong"

    classes, open_calls = await _tool_call_state(tmp_path, "ping", ping)
    assert "ok" in classes
    assert "fail" not in classes
    # Drained by the result, so a long session does not accumulate call widgets.
    assert open_calls == {}


async def test_tui_marks_a_failed_tool_call(tmp_path):
    """A tool that raises leaves its call entry marked failed, not merely uncoloured."""

    def explode() -> str:
        """Always fail."""
        raise ModelRetry("nope")

    classes, _ = await _tool_call_state(tmp_path, "explode", explode)
    assert "fail" in classes
    assert "ok" not in classes


async def test_tui_status_clock_freezes_after_the_turn(tmp_path):
    """A live turn shows ``⏱``; a finished one shows ``⏲``, so a frozen clock is legible."""
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app._elapsed_text() == ""  # nothing has run yet

        app._turn_started = time.monotonic() - 4.2
        assert app._elapsed_text().startswith("⏱ 4.2")
        assert "⏱ 4.2" in app._status_text()

        app._turn_duration, app._turn_started = 4.2, None
        assert app._elapsed_text() == "⏲ 4.2s"


async def test_tui_shows_model_and_session_in_the_status_badge(tmp_path):
    """Model and session live in the header subtitle and the right-hand badge."""
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test", session="conv-a")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.sub_title == "test · conv-a"
        assert "test · conv-a" in str(app.query_one("#session", Static).content)
        # The metrics keep the ``#status`` id and no longer restate the label.
        assert "test" not in str(app.query_one("#status", Static).content)


async def test_corvid_harness_dark_base_colours_can_blend():
    """Textual derives inline code and every syntax colour by blending the base palette.

    An ANSI colour ignores alpha — ``Color(128, 128, 0, ansi=3).multiply_alpha(0.1)``
    returns itself — so an ANSI base renders ``$warning 10%`` behind inline code as
    saturated yellow with olive text on it, and a fence's identifiers as ``#5656AB`` on
    near-black. Both are unreadable, and neither is visible from the theme definition.
    """
    for role in ("primary", "secondary", "warning", "error", "success", "accent"):
        colour = Color.parse(getattr(CORVID_HARNESS_DARK, role))
        assert colour.ansi is None, f"{role} is an ANSI colour"
        assert colour.multiply_alpha(0.1).a == pytest.approx(0.1), f"{role} ignores alpha"


async def test_tui_stacks_the_page_the_card_and_the_shadow(tmp_path):
    """Three distinct surface tones, ordered, which an ANSI theme cannot supply.

    ``ansi-dark`` resolves ``$background``, ``$surface`` and ``$panel`` all to
    ``ansi_default``, so on it the page, the card and the shadow are one colour and every
    assertion here collapses. The ordering is what makes the prompt read as raised: its
    shadow is darker than the page it falls on, and its own fill is lighter.
    """
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app._say(Static("› hi"), classes="user")
        await pilot.pause()

        page = app.query_one("#transcript", VerticalScroll).background_colors[1]
        shadow = app.query_one("#composer").styles.background
        card = app.query_one("#prompt", TextArea).styles.background

        assert shadow.brightness < page.brightness < card.brightness
        # The user's turn is the same card tone, so the transcript and the prompt read as
        # one surface treatment rather than two.
        assert app.query_one("#transcript > .user").styles.background == card


async def test_tui_collapses_large_tool_result_with_unicode_byte_size(tmp_path):
    payload = "λ" * 300
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def read_large_fixture() -> str:
        """Return a result large enough to collapse."""
        return payload

    call = {"made": False}

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        if not call["made"]:
            call["made"] = True
            yield {0: DeltaToolCall(name="read_large_fixture", json_args="{}", tool_call_id="0")}
        else:
            yield "done"

    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, "read the fixture")
            await pilot.pause()

            result = app.query_one(Collapsible)
            assert result.collapsed
            assert not result.query_one("Contents").display
            assert result.title.startswith("↳ read_large_fixture · 0.6 KiB · 1 line · ")
            assert result.title.endswith("…")

            result.query_one("CollapsibleTitle").focus()
            await pilot.press("enter")
            assert not result.collapsed
            assert result.query_one("Contents").display
            assert payload in _transcript_text(app)


async def test_tui_survives_tool_result_shaped_like_markup(tmp_path):
    """A tool result containing ``[key=value]``-shaped text must not crash the run.

    ``_tool_result_widget`` builds the ``Collapsible`` title as a plain string, which
    Textual parses as content markup. Unescaped, text like a dependency pin
    (``[requests==2.31.0]``) reads as a malformed tag and raises ``MarkupError``,
    killing the turn mid-stream.
    """
    payload = "[requests==2.31.0]\n" * 20
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    @agent.tool_plain
    def list_pinned_dependencies() -> str:
        """Return a result shaped like markup."""
        return payload

    call = {"made": False}

    async def stream_fn(messages, info) -> AsyncIterator[StreamItem]:
        if not call["made"]:
            call["made"] = True
            yield {
                0: DeltaToolCall(
                    name="list_pinned_dependencies", json_args="{}", tool_call_id="0"
                )
            }
        else:
            yield "done"

    app = CorvidHarnessTUI(agent, deps, label="test")
    with agent.override(model=FunctionModel(stream_function=stream_fn)):
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await _submit(app, pilot, "list pinned dependencies")
            await pilot.pause()

            result = app.query_one(Collapsible)
            assert result.title.startswith("↳ list_pinned_dependencies · ")


async def test_model_selector_offers_only_configured_providers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "azure_openai_base_url", "https://example.openai.azure.com")
    monkeypatch.setattr(settings, "azure_openai_api_key", "azure-key")
    monkeypatch.setattr(settings, "azure_openai_deployment", "gpt-5.1")
    monkeypatch.setattr(settings, "azure_deepseek_deployment", "DeepSeek-V4-Flash")
    monkeypatch.setattr(settings, "anthropic_api_key", "anthropic-key")
    monkeypatch.setattr(settings, "anthropic_model", "claude-opus-4-5")

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model=_stream_from(["unused"]))

    async def labels() -> list[str]:
        app = CorvidHarnessTUI(agent, deps, label="test")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            # ``_options`` carries a leading blank entry because ``allow_blank`` is on.
            return [
                str(label)
                for label, value in app.query_one("#model", Select)._options
                if isinstance(value, str)
            ]

    assert await labels() == [
        "azure:gpt-5.1",
        "azure:DeepSeek-V4-Flash",
        "claude-opus-4-5",
    ]

    monkeypatch.setattr(settings, "azure_deepseek_deployment", "")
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

    app = CorvidHarnessTUI(agent, deps, label="test")
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#model", Select).value = "anthropic"
        await pilot.pause()
        await _submit(app, pilot, "hi")
        await pilot.pause()
        text = _transcript_text(app)

    assert "from the selection" in text
    assert "from the built-in model" not in text
    assert "· model: claude-opus-4-5" in text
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


async def test_a_click_on_a_block_that_left_the_prose_stream_does_not_crash(tmp_path):
    """Textual 8.2.8 dereferences a detached widget's parent on mouse-down.

    A streaming prose block replaces and mounts block widgets on every delta, and the
    compositor map outlives the DOM by a frame, so the widget under the cursor can already
    be detached. Without :class:`~corvid_harness.tui._SelectionSafeScreen` this raises
    ``AttributeError: 'NoneType' object has no attribute 'region'`` out of
    ``textual/screen.py`` and takes the whole app down.
    """
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")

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

        prose = app.query_one("#transcript", VerticalScroll).query(Markdown).first()
        block._detach()  # exactly what App._unregister does when a block is removed
        try:
            app.screen._forward_event(_mouse_down(region))
        finally:
            block._attach(prose)  # keep teardown clean
        assert app.screen._select_state is None

        await app._live_clear()  # stop the MarkdownStream task before the app closes
