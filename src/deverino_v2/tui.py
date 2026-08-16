"""Minimal Textual TUI for the deverino agent.

Drives the agent with ``agent.iter()`` — pydantic-ai's native node/event stream —
instead of hand-rolling a loop around ``run_sync``. The typed events a Textual
app wants (live text/thinking deltas, tool-call start, tool result, final output)
all come from the framework; this module only *renders* them.

Layout::

    ┌─ Header ───────────────────────────────────────────┐
    │ transcript (RichLog): user, tool calls, results,   │
    │                       pauses, final assistant text │
    ├─ think (Static):     live thinking deltas          │
    ├─ stream (Markdown):  live assistant text           │
    ├─ model (Select):     provider for the next turn    │
    ├─ TextArea:           multiline prompt entry        │
    └─ status (Static):    tools · offset · failures     │

This is a prototype: the live widgets show deltas as they arrive; the
``transcript`` keeps the durable record (tool calls, results, pauses, and the
final output from ``run.result.output``). Intermediate text produced before a
tool call is shown live but only the final output is retained in the transcript
— a deliberate scope cut for the prototype.

Assistant prose is markdown, so it is rendered as markdown rather than flat text:
live through Textual's ``Markdown`` widget driven by ``Markdown.get_stream()``
(which re-parses only from the last parsed line, so a delta is cheap), and in the
transcript through ``rich.markdown.Markdown``. Harness chrome — tool calls,
results, pauses, errors — stays plain ``Text``.

The existing ``run_repl``/``chat``/``main`` REPL is untouched; this adds a
parallel entry point (``deverino-tui``) and a ``run_tui`` function.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from pydantic_ai import (
    Agent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
    ThinkingPartDelta,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import TextPart, ThinkingPart
from pydantic_ai.models import Model
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text
from textual import app, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.geometry import Offset
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Header, Markdown, RichLog, Select, Static, TextArea
from textual.widgets.markdown import MarkdownStream

from .agent import (
    DEFAULT_MODEL,
    build_agent,
    build_model,
    configured_providers,
    model_label,
)
from .config import usage_limits
from .control import RunPaused
from .deps import Deps, make_deps

# Prefix marking live thinking output, so a thinking part is distinguishable from
# assistant prose at a glance.
_THINK = "✻ "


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

    The live markdown pane mounts and removes block widgets on every delta
    (:meth:`DeverinoTUI._write_markdown`, :meth:`DeverinoTUI._live_clear`), so a click
    landing mid-stream is not rare. ``(None, None)`` is already a supported result here:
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

    BINDINGS: ClassVar = [Binding("ctrl+enter", "submit_prompt", "Submit prompt", show=False)]

    CSS = """
    Screen { layout: vertical; }
    #transcript { border: round $primary; height: 1fr; }
    #think { height: auto; min-height: 1; padding: 0 1; color: $text-muted; }
    #think:empty { display: none; }
    #stream { height: auto; max-height: 15; overflow-y: auto; padding: 0 1; background: $surface; }
    #prompt { dock: bottom; height: 5; }
    #model { height: 1; border: none; background: $boost; color: $text-muted; }
    #model:focus { background: $primary; color: $text; }
    #status { dock: bottom; height: 1; padding: 0 1; background: $boost; color: $text-muted; }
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
        # The live markdown appender, created on the first text fragment of a part and
        # stopped when the pane is cleared — a stopped stream cannot be written to again.
        self._md_stream: MarkdownStream | None = None

    # --- layout ----------------------------------------------------------------

    def get_default_screen(self) -> Screen[None]:
        """Use the screen that survives a click on a widget mid-removal.

        The app pushes no other screens, so this is the only one that needs it.
        """
        return _SelectionSafeScreen(id="_default")

    def compose(self) -> ComposeResult:
        yield Header()
        yield RichLog(id="transcript", wrap=True, markup=True, auto_scroll=True)
        yield Static("", id="think", markup=True)
        # ``Markdown`` always holds child block widgets, so ``:empty`` never matches it —
        # visibility is toggled explicitly in ``_live_clear``/``_live_stream``.
        yield Markdown("", id="stream")
        # In the vertical flow rather than docked: the docked prompt and status already
        # overlap by a row, and a third dock lands on top of the status line.
        #
        # Starts unselected, showing the model the agent was built with. Preselecting the
        # configured provider would fire ``Changed`` on mount and build a second model for no
        # reason; ``allow_blank`` also covers the unconfigured case, where there are no options.
        yield Select(
            [(model_label(provider), provider) for provider in configured_providers()],
            id="model",
            prompt=self.label,
            allow_blank=True,
        )
        yield Static(self._status_text(), id="status")
        yield TextArea(id="prompt", placeholder="type a message; Ctrl+Enter to send")

    def on_mount(self) -> None:
        self.query_one("#prompt", TextArea).focus()
        self.query_one("#stream", Markdown).display = False
        import uuid  # noqa: PLC0415

        # Feature 2: stable conversation id for the durable blackboard (the TUI is
        # one conversation across turns; ctx.run_id changes each turn). A named
        # session makes it survive the process too.
        self.deps.blackboard.set_session(self.session or str(uuid.uuid4()))
        self._banner()

    def _banner(self) -> None:
        log = self.query_one("#transcript", RichLog)
        log.write(Text(f"deverino-v2 ({self.label}) — Textual TUI. blank/exit to quit.", style="bold cyan"))
        if self.session:
            log.write(Text(f"session: {self.session}", style="cyan"))

    # --- status ----------------------------------------------------------------

    def _status_text(self) -> str:
        st = self.deps.state
        rc = self.deps.run_control
        return (
            f"tools={st.tool_calls} · offset={st.last_offset} · "
            f"failures={rc.consecutive_failures}/{rc.max_retries} · {self.label}"
        )

    def _refresh_status(self) -> None:
        self.query_one("#status", Static).update(self._status_text())

    # --- input -----------------------------------------------------------------

    async def action_submit_prompt(self) -> None:
        """Submit the multiline prompt buffer on Ctrl+Enter."""
        editor = self.query_one("#prompt", TextArea)
        prompt = editor.text
        stripped = prompt.strip()
        editor.text = ""
        if not stripped or stripped.lower() in {"exit", "quit"}:
            self.exit()
            return
        selector = self.query_one("#model", Select)
        editor.disabled = True
        selector.disabled = True
        try:
            await self._execute(prompt)
        finally:
            editor.disabled = False
            selector.disabled = False
            editor.focus()
            self._refresh_status()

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
        log = self.query_one("#transcript", RichLog)
        try:
            self.model = build_model(provider)
        except Exception as exc:  # noqa: BLE001 — a bad provider config must not kill the app
            log.write(Text(f"[cannot use {provider}: {exc}]", style="bold red"))
            event.select.clear()
            return
        self.label = model_label(provider)
        log.write(Text(f"[model: {self.label}]", style="bold cyan"))
        self._refresh_status()

    # --- the run: native agent.iter() event stream -----------------------------

    async def _execute(self, prompt: str) -> None:
        """Run one turn via ``agent.iter()`` and render the typed event stream.

        ``_execute`` is a plain coroutine so it can be awaited directly in
        headless tests; :meth:`_on_submit` awaits it on the main thread.
        """
        log = self.query_one("#transcript", RichLog)

        log.write(Text(f"> {prompt}", style="bold green"))
        await self._live_clear()
        self.query_one("#status", Static).update(
            f"working · refreshing context / waiting for model · {self._status_text()}"
        )

        # Accumulated thinking text for the *current* thinking part; assistant prose needs
        # no buffer here because ``MarkdownStream`` accumulates it in the widget.
        think = ""

        try:
            async with self.agent.iter(
                prompt,
                deps=self.deps,
                message_history=self.history,
                usage_limits=self._limits,
                model=self.model,
            ) as run:
                async for node in run:
                    if Agent.is_user_prompt_node(node):
                        continue
                    if Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as request_stream:
                            async for event in request_stream:
                                if isinstance(event, PartStartEvent):
                                    think = await self._on_part_start(event, think)
                                elif isinstance(event, PartDeltaEvent):
                                    think = await self._on_part_delta(event, think)
                                elif isinstance(event, FinalResultEvent):
                                    # The model is producing the final result; the
                                    # remaining text deltas stream until the node ends.
                                    pass
                    elif Agent.is_call_tools_node(node):
                        async with node.stream(run.ctx) as handle_stream:
                            async for event in handle_stream:
                                if isinstance(event, FunctionToolCallEvent):
                                    part = event.part
                                    log.write(
                                        Text(f"⟡ {part.tool_name}({part.args})", style="yellow")
                                    )
                                elif isinstance(event, FunctionToolResultEvent):
                                    result_text = getattr(event.part, "content", None)
                                    log.write(
                                        Text(f"  ↳ {result_text}", style="dim")
                                    )
                    elif Agent.is_end_node(node):
                        result = run.result
                        if result is not None:
                            self.history = result.all_messages()
                            output = str(result.output)
                            if output.strip():
                                log.write(RichMarkdown(output))
        except RunPaused as pause:
            self._render_pause(log, pause)
        except UsageLimitExceeded as exhausted:
            log.write(Text(f"[budget exhausted: {exhausted}]", style="bold red"))
        finally:
            await self._live_clear()
            self._refresh_status()

    # --- live part rendering ---------------------------------------------------

    async def _on_part_start(self, event: PartStartEvent, think: str) -> str:
        part = event.part
        if isinstance(part, TextPart):
            # A new text part restarts the live markdown document, matching the
            # per-part reset the plain-text renderer had.
            await self._live_clear()
            await self._write_markdown(part.content)
        elif isinstance(part, ThinkingPart):
            think = f"{_THINK}{part.content}"
            self._render_thinking(think)
        # Tool calls form here too, but they are rendered at CallToolsNode; ignore.
        return think

    async def _on_part_delta(self, event: PartDeltaEvent, think: str) -> str:
        delta = event.delta
        if isinstance(delta, TextPartDelta):
            await self._write_markdown(delta.content_delta or "")
        elif isinstance(delta, ThinkingPartDelta):
            think += delta.content_delta or ""
            self._render_thinking(think)
        # ToolCallPartDelta (args streaming) is ignored — rendered at CallToolsNode.
        return think

    async def _write_markdown(self, fragment: str) -> None:
        """Append a fragment to the live markdown document, starting a stream on demand."""
        if not fragment:
            return
        stream = self.query_one("#stream", Markdown)
        if self._md_stream is None:
            self._md_stream = Markdown.get_stream(stream)
        stream.display = True
        await self._md_stream.write(fragment)

    def _render_thinking(self, think: str) -> None:
        self.query_one("#think", Static).update(Text(think, style="dim italic"))

    async def _live_clear(self) -> None:
        """Reset both live panes.

        Runs in ``_execute``'s ``finally``, which can fire while the app is tearing down
        (quit during a turn) — the widgets are gone by then, and there is nothing to clear.
        """
        if self._md_stream is not None:
            await self._md_stream.stop()
            self._md_stream = None
        with suppress(NoMatches):
            stream = self.query_one("#stream", Markdown)
            await stream.update("")
            stream.display = False
            self.query_one("#think", Static).update("")

    # --- pause surfacing -------------------------------------------------------

    def _render_pause(self, log: RichLog, pause: RunPaused) -> None:
        from .control import PauseReason  # noqa: PLC0415

        if pause.reason == PauseReason.human_action_required and pause.content is not None:
            log.write(Text(pause.content, style="bold magenta"))
        else:
            thr = f" (threshold {pause.threshold})" if pause.threshold else ""
            log.write(Text(f"[run paused: {pause.reason.value}{thr}]", style="bold yellow"))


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
                "fill in the values for your provider (PROVIDER=azure|anthropic). Azure needs "
                "AZURE_OPENAI_BASE_URL/KEY/DEPLOYMENT (+API_VERSION unless /v1); Anthropic needs "
                "ANTHROPIC_API_KEY and ANTHROPIC_MODEL.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"deverino-tui crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["DeverinoTUI", "main", "run_tui"]
