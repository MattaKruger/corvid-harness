"""Minimal Textual TUI for the corvid-harness agent.

A rendering adapter over :class:`corvid_harness.session.SessionCoordinator`, which owns the
session: message history, turn sequencing, log replay, and the derived refresh that runs
between the model's answer and the turn being reported complete. The typed events a Textual
app wants (live text/thinking deltas, tool-call start, tool result, final output, derived
phase changes) arrive on the coordinator's stream; this module only *renders* them.

Layout::

    ┌─ Header ─────────────────── corvid-harness — model · session ─┐
    │ transcript (VerticalScroll): one mounted widget         │
    │   per entry — prompts, tool calls, results,             │
    │   pauses, and the assistant prose blocks that           │
    │   stream in place                                       │
    ├─ think (Static):     live thinking, one fixed row       │
    ├─ controls:           model (Select) · cancel (Button)   │
    ├─ statusbar:          status (elapsed · usage · offset · │
    │                      failures) · session badge          │
    └─ composer:           prompt (TextArea) + drop shadow    │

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
:meth:`CorvidHarnessTUI._drain` releases a few characters per frame instead, and its rate
rises with the backlog so the render trails arrival by at most ``_MAX_LAG`` however
fast the server floods.

Presentation is data-driven the same way: every transcript entry carries a semantic
class (``user``, ``tool``, ``result``, ``notice``, ``alert``, ``paused``, ``cancelled``)
and ``tui.tcss`` colours it from four theme variables. Nothing here names a colour. The
palette follows openai/codex ``codex-rs/tui/styles.md`` — ANSI names rather than hex, so
it inherits the user's own terminal theme instead of competing with it, and one colour
each for the agent's voice, status, success, and failure with ``dim`` for everything
secondary.

That palette covers the harness chrome and stops there. Everything the *framework* draws
from — surfaces, and the base colours Textual blends its own derived colours out of —
comes from :data:`CORVID_HARNESS_DARK` in real hex, because an ANSI colour cannot do either job:
every ANSI theme collapses ``background``, ``surface``, ``panel`` and ``boost`` into one
``ansi_default``, so no tint renders and no shadow exists, and an ANSI colour silently
ignores alpha, so every ``$text-*`` and every markdown code style derived from it comes
out muddy or saturated solid. The three neutrals plus a shadow are what let the prompt sit
in a framed card over a drop shadow (painted by the ``#composer`` wrapper, since Textual
has no box-shadow and a border is drawn on a widget's edge rather than outside it) and the
user's turn take the backgrounded block Codex uses.

The existing ``run_repl``/``chat``/``main`` REPL is untouched; this adds a
parallel entry point (``corvid-harness-tui``) and a ``run_tui`` function.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from enum import Enum, auto
from math import ceil
from pathlib import Path
from time import monotonic
from typing import ClassVar

from pydantic_ai import Agent, CancellationToken
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage
from rich.text import Text
from textual import app, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.geometry import Offset
from textual.markup import escape
from textual.screen import Screen
from textual.theme import Theme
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
    configured_providers,
    is_compact_command,
    model_label,
)
from .config import usage_limits
from .control import RunPaused
from .deps import Deps, make_deps
from .session import (
    DerivedRefreshFailed,
    DerivedRefreshStarted,
    ProseDelta,
    ProseStarted,
    SessionCoordinator,
    SessionEvent,
    ThinkingChanged,
    ToolCallStarted,
    ToolResultReceived,
    TurnCancelled,
    TurnCompleted,
    TurnExhausted,
    TurnModelFailed,
    TurnPaused,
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

# Live turn duration vs. the last completed one. Two glyphs rather than one, so a frozen
# number is not misread as a stalled clock (the Hermes TUI makes the same split).
_ELAPSED_LIVE = "⏱"
_ELAPSED_DONE = "⏲"


def _tool_result_widget(tool_name: str | None, content: object) -> Widget:
    """Render a short result inline or retain a long one behind native disclosure."""
    text = str(content)
    line_count = text.count("\n") + 1
    if len(text) <= _INLINE_RESULT_CHARS and line_count <= _INLINE_RESULT_LINES:
        return Static(Text(f"↳ {text}"))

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
    return Collapsible(Static(Text(text)), title=title)



# The transcript's own palette is ANSI and lives in ``get_theme_variable_defaults``; this
# theme is what the *framework's* widgets draw from, and it has to be real colour.
#
# Surfaces, because depth needs a tone between the page and the border and ``ansi-dark``
# has none to offer: it resolves ``background``, ``surface``, ``panel`` and ``boost`` all
# four to ``ansi_default``, so a tint renders as nothing and a shadow is impossible.
#
# The base six, because Textual *derives* colours from them by blending — ``$text-primary``
# and the whole markdown syntax theme, ``$warning 10%`` behind inline code — and an ANSI
# colour silently ignores alpha (``Color(128,128,0,ansi=3).multiply_alpha(0.1)`` returns
# itself). Left as ANSI names these produce muddy half-tones and solid blocks: inline code
# came out as olive text on saturated yellow, and a fence's identifiers as ``#5656AB`` on
# near-black. Hues track the ANSI ones so nothing changes character, only legibility.
CORVID_HARNESS_DARK = Theme(
    name="corvid-harness-dark",
    primary="#6d9fe8",
    secondary="#5ec8d8",
    warning="#d4a256",
    error="#e2726e",
    success="#7bc47f",
    # Violet rather than a second green: the syntax theme paints keywords ``$text-accent``
    # and strings ``$text-success``, which are indistinguishable when both come from green.
    accent="#a68ce0",
    foreground="#d3d7de",
    background="#12151c",
    surface="#1a1e27",
    panel="#232834",
    boost="#2b3140",
    dark=True,
)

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
    (:meth:`CorvidHarnessTUI._write_markdown` → ``Markdown.append``), so a click landing
    mid-stream is not rare. ``(None, None)`` is already a supported result here:
    the mouse-down starts no selection and the mouse-up clears one. That costs the click
    its text selection and keeps the process alive.

    """

    def get_widget_and_offset_at(self, x: int, y: int) -> tuple[Widget | None, Offset | None]:
        widget, offset = super().get_widget_and_offset_at(x, y)
        if widget is not None and widget.parent is None:
            return None, None
        return widget, offset


class CorvidHarnessTUI(app.App[None]):
    """A minimal Textual TUI over ``agent.iter()``.

    Construct with an agent + deps built the standard way (``build_agent``) and
    drive it with :meth:`run_tui`, or headless via :meth:`_execute` in tests.
    """

    BINDINGS: ClassVar = [
        Binding("ctrl+enter", "submit_prompt", "Submit prompt", show=False),
        Binding("escape", "cancel_turn", "Cancel turn", show=False),
    ]

    CSS_PATH = "tui.tcss"
    TITLE = "corvid-harness"

    def get_theme_variable_defaults(self) -> dict[str, str]:
        """The transcript palette, as variables any theme may override.

        ANSI names rather than hex: openai/codex ``codex-rs/tui/styles.md`` bans custom
        colours in its TUI because none is guaranteed to contrast well across terminal
        themes, and the same holds here. Four roles is all the transcript needs, with
        ``dim`` carrying every secondary distinction.

        These cannot just be Textual's stock tokens. ``ansi-dark`` maps both ``$accent``
        and ``$success`` to ``ansi_green`` and has no magenta at all, so the agent's own
        colour has nowhere to come from.

        ``dv-shadow`` is the one hex in this set and has to be: a shadow is a tone
        darker than the page, and the ANSI palette offers only ``ansi_black``, which is
        darker than a dark background and *lighter* than a light one. Any theme without a
        neutral darker than its own background should override this to ``transparent``,
        which drops the shadow and leaves the cards flat.
        """
        return {
            "dv-user": "ansi_green",
            "dv-agent": "ansi_magenta",
            "dv-status": "ansi_cyan",
            "dv-fail": "ansi_red",
            "dv-shadow": "#080a0e",
        }

    def __init__(
        self,
        agent: Agent[Deps, str],
        deps: Deps,
        *,
        label: str = "corvid-harness",
        session: str | None = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.deps = deps
        self.label = label
        # ``None`` means a fresh conversation for this process; a name resumes one
        # (docs/20260815-memory-scope-and-provenance.md §1).
        self.session = session
        # The coordinator owns history, turn sequencing, log replay, and post-run derived
        # work. This app renders its event stream and holds widget state only
        # (``docs/20260821-session-coordinator-design.md``).
        self._coordinator = SessionCoordinator(
            agent, deps, session_id=session, limits=usage_limits()
        )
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
        self._last_usage: RunUsage | None = None
        # Cycles the status line's leading glyph while a turn or compaction is in flight.
        # Paused whenever nothing is busy, so an idle app is not woken 12 times a second.
        self._spinner: Timer | None = None
        self._spinner_index = 0
        self._busy_label = ""
        # Monotonic start of the in-flight turn, and the duration of the last finished one.
        # The spinner timer already ticks while a turn runs, so the live clock costs no
        # extra timer.
        self._turn_started: float | None = None
        self._turn_duration: float | None = None
        # Open tool calls by call id, so a result can recolour the call that produced it.
        # Drained by each result and cleared per turn, so a cancelled turn leaks nothing.
        self._tool_widgets: dict[str, Widget] = {}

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
                prompt="model",
                allow_blank=True,
            )
            yield Button("Cancel", id="cancel", disabled=True)
        # Metrics grow to fill the row; the model/session badge is pushed hard right.
        # The metrics keep the ``#status`` id, so a query for it still reaches them.
        with Horizontal(id="statusbar"):
            yield Static(self._status_text(), id="status")
            yield Static(self._session_text(), id="session")
        # The wrapper exists only to paint the prompt's drop shadow: Textual has no
        # box-shadow, and a widget's own border is drawn on its edge rather than outside
        # it, so the offset has to come from a parent one cell larger.
        with Vertical(id="composer"):
            yield TextArea(id="prompt", placeholder="type a message; Ctrl+Enter to send")

    def on_mount(self) -> None:
        # ctrl+p -> "Change theme" still switches to any builtin; the cards go flat on a
        # theme whose surfaces are ANSI, which is the honest result rather than a bug.
        self.register_theme(CORVID_HARNESS_DARK)
        self.theme = CORVID_HARNESS_DARK.name
        self._refresh_identity()
        self.query_one("#prompt", TextArea).focus()
        # Keep the newest entry in view, and release the moment the user scrolls up
        # (textual/widget.py:800) — the ``auto_scroll`` this replaced never released.
        self.query_one("#transcript", VerticalScroll).anchor()
        # A Textual timer rather than a task: it is the framework's own mechanism and it keeps
        # firing while ``_execute`` occupies the message handler. Starts paused so an idle app
        # is not woken 60 times a second.
        self._pacer = self.set_interval(_TICK, self._drain, pause=True)
        self._spinner = self.set_interval(_SPINNER_INTERVAL, self._tick_spinner, pause=True)
        self._banner()

    def _say(self, entry: Text | Widget, *, classes: str = "") -> Widget:
        """Append one chrome entry to the conversation column, styled by its class.

        ``classes`` names the entry's role and ``tui.tcss`` supplies the colour, spacing,
        and indent for it. The mounted widget is returned so a caller can restyle it later
        (:meth:`_render_turn_event` recolours a tool call when its result lands).

        ``mount`` inserts into the DOM synchronously and returns an awaitable only for the
        mount lifecycle, so ordering holds without awaiting — which keeps the sync callers
        (:meth:`_banner`, :meth:`_on_model_changed`) sync.
        """
        widget = entry if isinstance(entry, Widget) else Static(entry)
        if classes:
            widget.add_class(*classes.split())
        widget.styles.opacity = 0.0
        self.query_one("#transcript", VerticalScroll).mount(widget)
        widget.styles.animate("opacity", value=1.0, duration=_REVEAL_DURATION)
        return widget

    def _banner(self) -> None:
        self._say(
            Text(f"corvid-harness ({self.label}) — Textual TUI. blank/exit to quit."),
            classes="notice",
        )
        if self.session:
            self._say(Text(f"session: {self.session}"), classes="notice")

    # --- status ----------------------------------------------------------------

    def _elapsed_text(self) -> str:
        """The running turn's duration, or the last finished turn's, or nothing yet."""
        if self._turn_started is not None:
            return f"{_ELAPSED_LIVE} {monotonic() - self._turn_started:.1f}s"
        if self._turn_duration is not None:
            return f"{_ELAPSED_DONE} {self._turn_duration:.1f}s"
        return ""

    def _session_text(self) -> str:
        """The right-hand badge: which model is answering, and in which conversation."""
        return f"{self.label} · {self.session}" if self.session else self.label

    def _refresh_identity(self) -> None:
        """Put the model and session in the header subtitle and the status badge."""
        self.sub_title = self._session_text()
        with suppress(NoMatches):
            self.query_one("#session", Static).update(self._session_text())

    def _status_text(self) -> str:
        st = self.deps.state
        rc = self.deps.run_control
        parts: list[str] = []
        elapsed = self._elapsed_text()
        if elapsed:
            parts.append(elapsed)
        if self._last_usage is not None:
            total = f"total={self._last_usage.total_tokens:,}"
            limit = self._coordinator.limits.total_tokens_limit
            if limit is not None:
                total = f"{total}/{limit:,}"
            parts.append(
                "last: "
                f"input={self._last_usage.input_tokens:,} · "
                f"output={self._last_usage.output_tokens:,} · {total}"
            )
        parts.append(f"tools={st.tool_calls}")
        parts.append(f"offset={st.last_offset}")
        parts.append(f"failures={rc.consecutive_failures}/{rc.max_retries}")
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
            self._start_busy("working · waiting for model")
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
        self._turn_started = monotonic()
        self._set_turn_state(TurnState.RUNNING)
        self._turn_worker = self.run_worker(
            self._run_turn(prompt, token),
            name="agent-turn",
            group="agent-turn",
            exit_on_error=True,
        )

    async def _compact_history(self, prompt: str) -> None:
        """Replace the coordinator's history through an explicit harness compaction call.

        A missing model surfaces as ``RuntimeError("no active model")`` from the coordinator,
        so both failure modes render through one branch.
        """
        before = len(self._coordinator.history)
        self._start_busy("compacting history")
        try:
            result = await self._coordinator.compact(compact_focus(prompt), model=self.model)
        except Exception as exc:  # noqa: BLE001 — retain history after provider failures
            self._stop_busy()
            self._refresh_status()
            self._say(Text(f"⚠ history compaction failed: {exc}"), classes="alert")
            return
        self._stop_busy()

        if result.changed:
            self._last_usage = result.usage
        self._refresh_status()
        if result.changed:
            self._say(
                Text(f"· history compacted: {before} → {len(result.history)} messages"),
                classes="notice",
            )
        else:
            self._say(Text(f"· history unchanged: {before} messages"), classes="notice")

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
            self._say(Text(f"⚠ cannot use {provider}: {exc}"), classes="alert")
            event.select.clear()
            return
        self.label = model_label(provider)
        self._say(Text(f"· model: {self.label}"), classes="notice")
        self._refresh_identity()
        self._refresh_status()

    # --- the run: worker-backed turn event stream -----------------------------

    async def _run_turn(self, prompt: str, token: CancellationToken) -> None:
        self._say(Text(f"› {prompt}"), classes="user")
        self._streamed = False
        self._tool_widgets.clear()
        await self._live_clear()
        try:
            async for event in self._coordinator.run_turn(
                prompt,
                model=self.model,
                cancellation_token=token,
            ):
                await self._render_turn_event(event)
        finally:
            await self._live_clear()
            self._turn_token = None
            self._turn_worker = None
            # Freeze the clock before the state change, whose refresh renders it.
            if self._turn_started is not None:
                self._turn_duration = monotonic() - self._turn_started
                self._turn_started = None
            self._set_turn_state(TurnState.IDLE)

    async def _render_turn_event(self, event: SessionEvent) -> None:
        if isinstance(event, ProseStarted):
            await self._close_prose()
            await self._write_markdown(event.content)
        elif isinstance(event, ProseDelta):
            await self._write_markdown(event.content)
        elif isinstance(event, ThinkingChanged):
            self._render_thinking(event.text)
        elif isinstance(event, ToolCallStarted):
            await self._close_prose()
            call = self._say(Text(f"⟡ {event.name}({event.args})"), classes="tool")
            if event.call_id:
                self._tool_widgets[event.call_id] = call
        elif isinstance(event, ToolResultReceived):
            # Recolour the call rather than restating its outcome, so a glance over the
            # transcript shows which calls succeeded without reading any output.
            call = self._tool_widgets.pop(event.call_id, None)
            if call is not None:
                call.add_class("fail" if event.failed else "ok")
            self._say(_tool_result_widget(event.name, event.content), classes="result")
        elif isinstance(event, DerivedRefreshStarted):
            # The turn is answered but not yet complete: derived work runs before completion,
            # so the status line names what is actually holding the turn open.
            self._start_busy(f"distilling {event.name}")
        elif isinstance(event, DerivedRefreshFailed):
            self._say(Text(f"⚠ {event.name} refresh failed: {event.error_type}"), classes="alert")
        elif isinstance(event, TurnCompleted):
            self._last_usage = event.usage
            self._refresh_status()
            if event.output.strip() and not self._streamed:
                await self._write_markdown(event.output)
        elif isinstance(event, TurnPaused):
            self._render_pause(event.pause)
        elif isinstance(event, TurnExhausted):
            self._say(Text(f"⚠ budget exhausted: {event.error}"), classes="alert")
        elif isinstance(event, TurnModelFailed):
            self._say(Text(f"⚠ model error: {event.message}"), classes="alert")
        elif isinstance(event, TurnCancelled):
            self._say(Text("· run cancelled"), classes="cancelled")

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
        self.query_one("#think", Static).update(Text(f"{_THINK}{lines[-1]}" if lines else ""))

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
            self._say(Text(pause.content), classes="paused")
        else:
            thr = f" (threshold {pause.threshold})" if pause.threshold else ""
            self._say(Text(f"⚠ run paused: {pause.reason.value}{thr}"), classes="paused")


def run_tui(model: str | None = None, session: str | None = None) -> None:
    """Launch the Textual TUI. Defaults to the configured provider model.

    ``session`` names the conversation so it can be resumed; omitted, it ends with the
    process (see :class:`CorvidHarnessTUI`).
    """
    deps = make_deps(Path.cwd())
    agent = build_agent(deps, model=model)
    label = model if isinstance(model, str) else DEFAULT_MODEL
    CorvidHarnessTUI(agent, deps, label=label, session=session).run()


def main() -> None:
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from . import _session_arg  # noqa: PLC0415
    from .log import configure_logging, get_logger  # noqa: PLC0415

    log_path = configure_logging(Path.cwd())
    try:
        run_tui(session=_session_arg("corvid-harness-tui"))
    except KeyboardInterrupt:
        get_logger("corvid_harness.tui").info("interrupted by user")
    except Exception as exc:
        get_logger("corvid_harness.tui").exception("TUI crashed")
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
        print(f"corvid-harness-tui crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["CorvidHarnessTUI", "main", "run_tui"]
