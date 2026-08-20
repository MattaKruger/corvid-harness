"""Minimal Textual TUI for the deverino agent.

Drives the agent with ``agent.iter()`` — pydantic-ai's native node/event stream —
instead of hand-rolling a loop around ``run_sync``. The typed events a Textual
app wants (live text/thinking deltas, tool-call start, tool result, final output)
all come from the framework; this module only *renders* them.

Layout::

    ┌─ Header ───────────────────────────────────────────┐
    │ transcript (VerticalScroll): one mounted widget    │
    │   per entry — prompts, tool calls, results,        │
    │   pauses, and the assistant prose blocks that      │
    │   stream in place                                  │
    ├─ think (Static):     live thinking, one fixed row  │
    ├─ model (Select):     provider for the next turn    │
    ├─ TextArea:           multiline prompt entry        │
    └─ status (Static):    tools · offset · failures     │

The transcript is a scroll container of widgets rather than a ``RichLog``, because
a log cannot hold a widget that updates in place. Assistant prose streams into a
``Markdown`` mounted *in* the column, and that same widget stays as the durable
record — so the text renders once, where it lands, and the turn ending moves
nothing. The earlier layout streamed into a pane below the transcript and wrote
the final output into the log a second time, which read as a jump and resized the
column twice per turn. Text produced before a tool call is kept for the same
reason: it is already a widget in the column.

Every sibling of the transcript is a fixed height, so the column itself never
resizes mid-turn.

Assistant prose is markdown, rendered through Textual's ``Markdown`` widget driven
by ``Markdown.get_stream()`` (which re-parses only from the last parsed line, so a
delta is cheap). Harness chrome — tool calls, results, pauses, errors — stays
plain ``Text`` in a ``Static``.

Prose is *paced* onto compositor frames rather than rendered on arrival. The model
sends token-sized deltas (measured mean 5.35 characters) but they arrive in
micro-bursts, 0.24ms apart at the median, and Textual repaints at most once per
16.7ms (``UPDATE_PERIOD``, ``textual/screen.py:78``). Rendering on arrival therefore
collapsed each burst into one visible update of ~45 characters, which read as half a
sentence appearing at a time; in the worst case a whole answer landed in five frames.
:meth:`DeverinoTUI._drain` releases a few characters per frame instead, and its rate
rises with the backlog so the render trails arrival by at most ``_MAX_LAG`` however
fast the server floods.

The existing ``run_repl``/``chat``/``main`` REPL is untouched; this adds a
parallel entry point (``deverino-tui``) and a ``run_tui`` function.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from enum import Enum, auto
from math import ceil
from pathlib import Path
from typing import Any, ClassVar

from pydantic_ai import Agent, CancellationToken
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage
from rich.text import Text
from textual import app, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.geometry import Offset
from textual.markup import escape
from textual.screen import Screen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Collapsible, Header, Markdown, Select, Static, TextArea
from textual.widgets.markdown import MarkdownStream
from textual.worker import Worker

from .agent import (
    DEFAULT_MODEL,
    build_agent,
    build_model,
    compact_focus,
    compact_history,
    configured_providers,
    is_compact_command,
    model_label,
)
from .config import usage_limits
from .control import RunPaused
from .deps import Deps, make_deps
from .tui_turn import (
    ProseDelta,
    ProseStarted,
    ThinkingChanged,
    ToolCallStarted,
    ToolResultReceived,
    TurnCancelled,
    TurnCompleted,
    TurnEvent,
    TurnExhausted,
    TurnModelFailed,
    TurnPaused,
    TurnRunner,
)


class TurnState(Enum):
    IDLE = auto()
    RUNNING = auto()
    CANCELLING = auto()


# Prefix marking live thinking output, so a thinking part is distinguishable from
# assistant prose at a glance.
_THINK = "✻ "

# Pacing for assistant prose. Text arrives in micro-bursts, so writing it as it lands
# collapses a whole clump into one compositor frame; buffering and releasing a few
# characters per frame is what makes it read as typing rather than as chunks. The drain
# rate scales with the backlog, so the render trails arrival by at most ``_MAX_LAG``
# whatever the server does. ``_MAX_LAG`` is the one knob: lower it for a shorter tail
# at the end of a turn, raise it for smaller increments.
_TICK = 1 / 60  # textual/screen.py:78 — the compositor's own repaint period
_MIN_CHARS = 4  # floor per frame, so a nearly-drained buffer keeps moving
_MAX_LAG = 0.5  # seconds the rendered text may trail what has arrived

_INLINE_RESULT_CHARS = 240
_INLINE_RESULT_LINES = 2
_RESULT_PREVIEW_CHARS = 80

# Braille spinner frames — one glyph per column keeps the status line from shifting
# width as it cycles, unlike an ascii ``|/-\`` spinner.
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_SPINNER_INTERVAL = 0.08

_REVEAL_DURATION = 0.15


def _tool_result_widget(tool_name: str | None, content: object) -> Widget:
    """Render a short result inline or retain a long one behind native disclosure."""
    text = str(content)
    line_count = text.count("\n") + 1
    if len(text) <= _INLINE_RESULT_CHARS and line_count <= _INLINE_RESULT_LINES:
        return Static(Text(f"  ↳ {text}", style="dim"))

    preview = " ".join(text.split())
    if len(preview) > _RESULT_PREVIEW_CHARS:
        preview = f"{preview[: _RESULT_PREVIEW_CHARS - 1].rstrip()}…"
    unit = "line" if line_count == 1 else "lines"
    # ``Collapsible(title=...)`` renders through Textual's content-markup parser, unlike
    # the ``Text``-wrapped body above. Tool output is arbitrary text (paths, tracebacks,
    # dependency pins) and routinely contains ``[...]`` that reads as a malformed tag,
    # raising ``MarkupError`` and crashing the run — escape it at this boundary.
    title = (
        f"↳ {escape(tool_name or 'tool')} · {len(text.encode('utf-8')) / 1024:.1f} KiB · "
        f"{line_count} {unit} · {escape(preview)}"
    )
    return Collapsible(Static(Text(text, style="dim")), title=title)


class _SelectionSafeScreen(Screen[None]):
    """Hit-testing that ignores widgets which have already left the DOM.

    Textual 8.2.8 kills the app on a mouse-down over a detached widget.
    ``Screen._forward_event`` reads the compositor map, which outlives the DOM by a frame,
    then dereferences ``content_widget.parent.region`` guarding only the widget and never
    the parent (``textual/screen.py:1900-1916``; ``MouseMove``'s drag branch has the same
    hole). ``App._unregister`` clears that parent the moment a widget is removed
    (``textual/app.py:3689``), so the deref raises ``AttributeError: 'NoneType' object has
    no attribute 'region'``. Upstream https://github.com/Textualize/textual/issues/5629 is
    the same root cause and is open; 8.2.8 is the latest release, so there is nothing to
    upgrade to.

    A streaming prose block mounts and replaces block widgets on every delta
    (:meth:`DeverinoTUI._write_markdown` → ``Markdown.append``), so a click landing
    mid-stream is not rare. ``(None, None)`` is already a supported result here:
    the mouse-down starts no selection and the mouse-up clears one. That costs the click
    its text selection and keeps the process alive.

    """

    def get_widget_and_offset_at(self, x: int, y: int) -> tuple[Widget | None, Offset | None]:
        widget, offset = super().get_widget_and_offset_at(x, y)
        if widget is not None and widget.parent is None:
            return None, None
        return widget, offset


class DeverinoTUI(app.App[None]):
    """A minimal Textual TUI over ``agent.iter()``.

    Construct with an agent + deps built the standard way (``build_agent``) and
    drive it with :meth:`run_tui`, or headless via :meth:`_execute` in tests.
    """

    BINDINGS: ClassVar = [
        Binding("ctrl+enter", "submit_prompt", "Submit prompt", show=False),
        Binding("escape", "cancel_turn", "Cancel turn", show=False),
    ]

    CSS = """
    Screen { layout: vertical; }
    #transcript { border: round $primary; height: 1fr; }
    #think { height: 1; padding: 0 1; color: $text-muted; }
    #prompt { height: 5; }
    #controls { height: 1; }
    #model { width: 1fr; height: 1; border: none; background: $boost; color: $text-muted; }
    #model:focus { background: $primary; color: $text; }
    #cancel { width: 10; height: 1; }
    #status { height: 1; padding: 0 1; background: $boost; color: $text-muted; }
    """

    def __init__(
        self,
        agent: Agent[Deps, str],
        deps: Deps,
        *,
        label: str = "deverino",
        session: str | None = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.deps = deps
        self.label = label
        # ``None`` means a fresh conversation for this process; a name resumes one
        # (docs/20260815-memory-scope-and-provenance.md §1).
        self.session = session
        self.history: list[Any] = []
        self._limits = usage_limits()
        # ``None`` means "use the model the agent was built with". A selection replaces it
        # with a concrete ``Model`` passed per turn to ``agent.iter()`` — no rebuild, so the
        # single agent-construction path stays intact.
        self.model: Model | None = None
        # The appender for the open prose block, created on the first text fragment of a part
        # and stopped when the part ends — a stopped stream cannot be written to again.
        self._md_stream: MarkdownStream | None = None
        # Whether this turn produced any prose block. The final output is only written when
        # it did not, so the streamed text is never rendered a second time.
        self._streamed = False
        # Text that has arrived from the model but not yet been released to the widget, and
        # the timer that releases it. Paused whenever the buffer is empty.
        self._pending = ""
        self._pacer: Timer | None = None
        self._turn_state = TurnState.IDLE
        self._turn_token: CancellationToken | None = None
        self._turn_worker: Worker[None] | None = None
        self._runner = TurnRunner(agent, deps, self._limits)
        self._last_usage: RunUsage | None = None
        # Cycles the status line's leading glyph while a turn or compaction is in flight.
        # Paused whenever nothing is busy, so an idle app is not woken 12 times a second.
        self._spinner: Timer | None = None
        self._spinner_index = 0
        self._busy_label = ""

    # --- layout ----------------------------------------------------------------

    def get_default_screen(self) -> Screen[None]:
        """Use the screen that survives a click on a widget mid-removal.

        The app pushes no other screens, so this is the only one that needs it.
        """
        return _SelectionSafeScreen(id="_default")

    def compose(self) -> ComposeResult:
        yield Header()
        # ponytail: one widget per entry, never pruned. A day-long session accumulates them;
        # drop the oldest children here if a session ever gets slow enough to notice.
        yield VerticalScroll(id="transcript")
        yield Static("", id="think", markup=True)
        # Keep controls, status, and prompt in the vertical flow. Independent bottom docks
        # overlap in Textual and hide the status row behind the prompt.
        #
        # Starts unselected, showing the model the agent was built with. Preselecting the
        # configured provider would fire ``Changed`` on mount and build a second model for no
        # reason; ``allow_blank`` also covers the unconfigured case, where there are no options.
        with Horizontal(id="controls"):
            yield Select(
                [(model_label(provider), provider) for provider in configured_providers()],
                id="model",
                prompt=self.label,
                allow_blank=True,
            )
            yield Button("Cancel", id="cancel", disabled=True)
        yield Static(self._status_text(), id="status")
        yield TextArea(id="prompt", placeholder="type a message; Ctrl+Enter to send")

    def on_mount(self) -> None:
        self.query_one("#prompt", TextArea).focus()
        # Keep the newest entry in view, and release the moment the user scrolls up
        # (textual/widget.py:800) — the ``auto_scroll`` this replaced never released.
        self.query_one("#transcript", VerticalScroll).anchor()
        # A Textual timer rather than a task: it is the framework's own mechanism and it keeps
        # firing while ``_execute`` occupies the message handler. Starts paused so an idle app
        # is not woken 60 times a second.
        self._pacer = self.set_interval(_TICK, self._drain, pause=True)
        self._spinner = self.set_interval(_SPINNER_INTERVAL, self._tick_spinner, pause=True)
        import uuid  # noqa: PLC0415

        # Feature 2: stable conversation id for the durable blackboard (the TUI is
        # one conversation across turns; ctx.run_id changes each turn). A named
        # session makes it survive the process too.
        self.deps.blackboard.set_session(self.session or str(uuid.uuid4()))
        self._banner()

    def _say(self, entry: Text | Widget) -> None:
        """Append one chrome entry to the conversation column.

        ``mount`` inserts into the DOM synchronously and returns an awaitable only for the
        mount lifecycle, so ordering holds without awaiting — which keeps the sync callers
        (:meth:`_banner`, :meth:`_on_model_changed`) sync.
        """
        widget = entry if isinstance(entry, Widget) else Static(entry)
        widget.styles.opacity = 0.0
        self.query_one("#transcript", VerticalScroll).mount(widget)
        widget.styles.animate("opacity", value=1.0, duration=_REVEAL_DURATION)

    def _banner(self) -> None:
        self._say(
            Text(
                f"deverino-v2 ({self.label}) — Textual TUI. blank/exit to quit.", style="bold cyan"
            )
        )
        if self.session:
            self._say(Text(f"session: {self.session}", style="cyan"))

    # --- status ----------------------------------------------------------------

    def _status_text(self) -> str:
        st = self.deps.state
        rc = self.deps.run_control
        parts: list[str] = []
        if self._last_usage is not None:
            total = f"total={self._last_usage.total_tokens:,}"
            if self._limits.total_tokens_limit is not None:
                total = f"{total}/{self._limits.total_tokens_limit:,}"
            parts.append(
                "last: "
                f"input={self._last_usage.input_tokens:,} · "
                f"output={self._last_usage.output_tokens:,} · {total}"
            )
        parts.append(f"tools={st.tool_calls}")
        parts.append(f"offset={st.last_offset}")
        parts.append(f"failures={rc.consecutive_failures}/{rc.max_retries}")
        parts.append(self.label)
        return " · ".join(parts)

    def _refresh_status(self) -> None:
        self.query_one("#status", Static).update(self._status_text())

    def _tick_spinner(self) -> None:
        self._spinner_index = (self._spinner_index + 1) % len(_SPINNER_FRAMES)
        self.query_one("#status", Static).update(
            f"{_SPINNER_FRAMES[self._spinner_index]} {self._busy_label} · {self._status_text()}"
        )

    def _start_busy(self, label: str) -> None:
        """Show a cycling spinner in the status line for the duration of one awaited call."""
        self._busy_label = label
        self._spinner_index = 0
        self.query_one("#status", Static).update(
            f"{_SPINNER_FRAMES[0]} {label} · {self._status_text()}"
        )
        if self._spinner is not None:  # unset only before on_mount, which precedes every turn
            self._spinner.resume()

    def _stop_busy(self) -> None:
        if self._spinner is not None:
            self._spinner.pause()

    # --- input -----------------------------------------------------------------

    def _set_turn_state(self, state: TurnState) -> None:
        self._turn_state = state
        editor = self.query_one("#prompt", TextArea)
        selector = self.query_one("#model", Select)
        cancel = self.query_one("#cancel", Button)
        busy = state is not TurnState.IDLE
        editor.disabled = busy
        selector.disabled = busy
        cancel.disabled = state is not TurnState.RUNNING
        if state is TurnState.RUNNING:
            self._start_busy("working · refreshing context / waiting for model")
        elif state is TurnState.CANCELLING:
            self._start_busy("cancelling")
        else:
            editor.focus()
            self._stop_busy()
            self._refresh_status()

    async def action_submit_prompt(self) -> None:
        """Submit the multiline prompt buffer on Ctrl+Enter."""
        if self._turn_state is not TurnState.IDLE:
            return
        editor = self.query_one("#prompt", TextArea)
        prompt = editor.text
        stripped = prompt.strip()
        editor.text = ""
        if not stripped or stripped.lower() in {"exit", "quit"}:
            self.exit()
            return
        if is_compact_command(prompt):
            await self._compact_history(prompt)
            return
        token = CancellationToken()
        self._turn_token = token
        self._set_turn_state(TurnState.RUNNING)
        self._turn_worker = self.run_worker(
            self._run_turn(prompt, token),
            name="agent-turn",
            group="agent-turn",
            exit_on_error=True,
        )

    async def _compact_history(self, prompt: str) -> None:
        """Replace stored history through an explicit harness compaction call."""
        model = self.model or self.agent.model
        if model is None:
            self._say(Text("[history compaction failed: no active model]", style="bold red"))
            return

        usage = RunUsage()
        before = len(self.history)
        self._start_busy("compacting history")
        try:
            compacted = await compact_history(
                self.history,
                model=model,
                focus=compact_focus(prompt),
                usage=usage,
            )
        except Exception as exc:  # noqa: BLE001 — retain history after provider failures
            self._stop_busy()
            self._refresh_status()
            self._say(Text(f"[history compaction failed: {exc}]", style="bold red"))
            return
        self._stop_busy()

        self.history = compacted
        if usage.requests:
            self._last_usage = usage
        self._refresh_status()
        if usage.requests:
            self._say(
                Text(
                    f"[history compacted: {before} → {len(self.history)} messages]",
                    style="bold cyan",
                )
            )
        else:
            self._say(Text(f"[history unchanged: {before} messages]", style="bold cyan"))

    async def action_cancel_turn(self) -> None:
        if self._turn_state is not TurnState.RUNNING or self._turn_token is None:
            return
        self._set_turn_state(TurnState.CANCELLING)
        self._turn_token.cancel()

    @on(Button.Pressed, "#cancel")
    async def _on_cancel_pressed(self) -> None:
        await self.action_cancel_turn()

    @on(Select.Changed, "#model")
    def _on_model_changed(self, event: Select.Changed) -> None:
        """Route the next turn to the chosen provider.

        The model is built here rather than at request time so a bad endpoint surfaces on the
        selection instead of aborting a turn. On failure the widget reverts and the previous
        model stays in force.
        """
        provider = event.value
        if not isinstance(provider, str):  # Select.NULL — the unselected state
            return
        try:
            self.model = build_model(provider)
        except Exception as exc:  # noqa: BLE001 — a bad provider config must not kill the app
            self._say(Text(f"[cannot use {provider}: {exc}]", style="bold red"))
            event.select.clear()
            return
        self.label = model_label(provider)
        self._say(Text(f"[model: {self.label}]", style="bold cyan"))
        self._refresh_status()

    # --- the run: worker-backed turn event stream -----------------------------

    async def _run_turn(self, prompt: str, token: CancellationToken) -> None:
        self._say(Text(f"> {prompt}", style="bold green"))
        self._streamed = False
        await self._live_clear()
        try:
            async for event in self._runner.run(
                prompt=prompt,
                history=self.history,
                model=self.model,
                cancellation_token=token,
            ):
                await self._render_turn_event(event)
        finally:
            await self._live_clear()
            self._turn_token = None
            self._turn_worker = None
            self._set_turn_state(TurnState.IDLE)

    async def _render_turn_event(self, event: TurnEvent) -> None:
        if isinstance(event, ProseStarted):
            await self._close_prose()
            await self._write_markdown(event.content)
        elif isinstance(event, ProseDelta):
            await self._write_markdown(event.content)
        elif isinstance(event, ThinkingChanged):
            self._render_thinking(event.text)
        elif isinstance(event, ToolCallStarted):
            await self._close_prose()
            self._say(Text(f"⟡ {event.name}({event.args})", style="yellow"))
        elif isinstance(event, ToolResultReceived):
            self._say(_tool_result_widget(event.name, event.content))
        elif isinstance(event, TurnCompleted):
            self.history = event.history
            self._last_usage = event.usage
            self._refresh_status()
            if event.output.strip() and not self._streamed:
                await self._write_markdown(event.output)
        elif isinstance(event, TurnPaused):
            self._render_pause(event.pause)
        elif isinstance(event, TurnExhausted):
            self._say(Text(f"[budget exhausted: {event.error}]", style="bold red"))
        elif isinstance(event, TurnModelFailed):
            self._say(Text(f"[model error: {event.message}]", style="bold red"))
        elif isinstance(event, TurnCancelled):
            self._say(Text("[run cancelled]", style="bold yellow"))

    # --- live part rendering ---------------------------------------------------

    async def _write_markdown(self, fragment: str) -> None:
        """Buffer a fragment for the open prose block, mounting one on demand.

        The block is mounted into the conversation column and stays there once the turn
        ends — it is both the live render and the durable record. The fragment is queued
        rather than written, because deltas arrive far faster than the compositor repaints;
        :meth:`_drain` releases it a frame at a time.
        """
        if not fragment:
            return
        if self._md_stream is None:
            block = Markdown("")
            await self.query_one("#transcript", VerticalScroll).mount(block)
            self._md_stream = Markdown.get_stream(block)
        self._streamed = True
        self._pending += fragment
        if self._pacer is not None:  # unset only before on_mount, which precedes every turn
            self._pacer.resume()

    async def _drain(self) -> None:
        """Release one frame's worth of buffered text into the open prose block.

        The count scales with the backlog, so a trickle still moves at ``_MIN_CHARS`` a frame
        while a flood clears in about ``_MAX_LAG``. That bound is the point: without it a
        server that delivers a whole answer at once would leave the render seconds behind.
        """
        if not self._pending or self._md_stream is None:
            return
        n = max(_MIN_CHARS, ceil(len(self._pending) * _TICK / _MAX_LAG))
        chunk, self._pending = self._pending[:n], self._pending[n:]
        await self._md_stream.write(chunk)

    def _render_thinking(self, think: str) -> None:
        """Show the tail of the current thinking part on the one fixed row it gets.

        A pane that grew with the thinking text would resize the conversation column
        mid-turn, which is the movement this layout removes.
        """
        lines = think.splitlines()
        self.query_one("#think", Static).update(
            Text(f"{_THINK}{lines[-1]}" if lines else "", style="dim italic")
        )

    async def _close_prose(self) -> None:
        """Drain what is still buffered, then stop the stream; the block stays mounted.

        A turn normally ends with the buffer full, so releasing it in one write would put
        back the jump this pacing removes. Draining here rather than waiting on the timer
        keeps the loop terminating while the app is tearing down, and it is bounded: the
        rate rule empties any buffer in about ``_MAX_LAG``.
        """
        if self._md_stream is None:
            return
        while self._pending:
            await self._drain()
            await asyncio.sleep(_TICK)
        if self._pacer is not None:
            self._pacer.pause()
        await self._md_stream.stop()
        self._md_stream = None

    async def _live_clear(self) -> None:
        """End the live rendering for a turn.

        Runs in ``_execute``'s ``finally``, which can fire while the app is tearing down
        (quit during a turn) — the widgets are gone by then, and there is nothing to clear.
        """
        await self._close_prose()
        with suppress(NoMatches):
            self.query_one("#think", Static).update("")

    # --- pause surfacing -------------------------------------------------------

    def _render_pause(self, pause: RunPaused) -> None:
        from .control import PauseReason  # noqa: PLC0415

        if pause.reason == PauseReason.human_action_required and pause.content is not None:
            self._say(Text(pause.content, style="bold magenta"))
        else:
            thr = f" (threshold {pause.threshold})" if pause.threshold else ""
            self._say(Text(f"[run paused: {pause.reason.value}{thr}]", style="bold yellow"))


def run_tui(model: str | None = None, session: str | None = None) -> None:
    """Launch the Textual TUI. Defaults to the configured provider model.

    ``session`` names the conversation so it can be resumed; omitted, it ends with the
    process (see :class:`DeverinoTUI`).
    """
    deps = make_deps(Path.cwd())
    agent = build_agent(deps, model=model)
    label = model if isinstance(model, str) else DEFAULT_MODEL
    DeverinoTUI(agent, deps, label=label, session=session).run()


def main() -> None:
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from . import _session_arg  # noqa: PLC0415
    from .log import configure_logging, get_logger  # noqa: PLC0415

    log_path = configure_logging(Path.cwd())
    try:
        run_tui(session=_session_arg("deverino-tui"))
    except KeyboardInterrupt:
        get_logger("deverino_v2.tui").info("interrupted by user")
    except Exception as exc:
        get_logger("deverino_v2.tui").exception("TUI crashed")
        msg = str(exc)
        if "API_KEY" in msg.upper() or "api key" in msg.lower() or "ENDPOINT" in msg:
            print(
                "error: the model provider is not configured. Copy .env.example to .env and "
                "fill in the values for your provider "
                "(PROVIDER=azure|azure-deepseek|anthropic). Azure needs "
                "AZURE_OPENAI_BASE_URL/KEY/DEPLOYMENT (+API_VERSION unless /v1); "
                "azure-deepseek reuses those and adds AZURE_DEEPSEEK_DEPLOYMENT; "
                "Anthropic needs ANTHROPIC_API_KEY and ANTHROPIC_MODEL.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"deverino-tui crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["DeverinoTUI", "main", "run_tui"]
