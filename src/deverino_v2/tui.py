"""Minimal Textual TUI for the deverino agent.

Drives the agent with ``agent.iter()`` — pydantic-ai's native node/event stream —
instead of hand-rolling a loop around ``run_sync``. The typed events a Textual
app wants (live text/thinking deltas, tool-call start, tool result, final output)
all come from the framework; this module only *renders* them.

Layout::

    ┌─ Header (model label) ────────────────────────────┐
    │ transcript (RichLog): user, tool calls, results,  │
    │                       pauses, final assistant text │
    ├─ stream (Static):    live assistant text/thinking  │
    ├─ Input:              prompt entry                  │
    └─ status (Static):    tools · offset · failures      │

This is a prototype: the live ``stream`` widget shows deltas as they arrive; the
``transcript`` keeps the durable record (tool calls, results, pauses, and the
final output from ``run.result.output``). Intermediate text produced before a
tool call is shown live but only the final output is retained in the transcript
— a deliberate scope cut for the prototype.

The existing ``run_repl``/``chat``/``main`` REPL is untouched; this adds a
parallel entry point (``deverino-tui``) and a ``run_tui``/``tui`` function.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic_ai import (
    Agent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
    ThinkingPartDelta,
    ToolCallPartDelta,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ThinkingPart, TextPart, ToolCallPart
from rich.text import Text
from textual import app, on
from textual.app import ComposeResult
from textual.widgets import Header, Input, RichLog, Static

from .agent import DEFAULT_MODEL, build_agent
from .config import usage_limits
from .control import RunPaused
from .deps import Deps, make_deps

# Sentinels for the two part *styles* we render live. Keeping these as the first
# character of the live buffer lets us switch style on part boundaries.
_THINK = "✻ "
_REPLY = ""


class DeverinoTUI(app.App[None]):
    """A minimal Textual TUI over ``agent.iter()``.

    Construct with an agent + deps built the standard way (``build_agent``) and
    drive it with :meth:`run_tui`, or headless via :meth:`_execute` in tests.
    """

    CSS = """
    Screen { layout: vertical; }
    #transcript { border: round $primary; height: 1fr; }
    #stream { height: auto; min-height: 1; padding: 0 1; color: $text-muted; }
    #stream:empty { display: none; }
    #prompt { dock: bottom; }
    #status { dock: bottom; height: 1; padding: 0 1; background: $boost; color: $text-muted; }
    """

    def __init__(
        self,
        agent: Agent[Deps, str],
        deps: Deps,
        *,
        label: str = "deverino",
    ) -> None:
        super().__init__()
        self.agent = agent
        self.deps = deps
        self.label = label
        self.history: list[Any] = []
        self._limits = usage_limits()

    # --- layout ----------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        yield RichLog(id="transcript", wrap=True, markup=True, auto_scroll=True)
        yield Static("", id="stream", markup=True)
        yield Static(self._status_text(), id="status")
        yield Input(id="prompt", placeholder="type a message, or blank to quit")

    def on_mount(self) -> None:
        self.query_one("#prompt", Input).focus()
        import uuid  # noqa: PLC0415

        # Feature 2: stable conversation id for the durable blackboard (the TUI is
        # one conversation across turns; ctx.run_id changes each turn).
        self.deps.blackboard.set_session(str(uuid.uuid4()))
        self._banner()

    def _banner(self) -> None:
        log = self.query_one("#transcript", RichLog)
        log.write(Text(f"deverino-v2 ({self.label}) — Textual TUI. blank/exit to quit.", style="bold cyan"))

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

    @on(Input.Submitted, "#prompt")
    async def _on_submit(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()
        event.input.value = ""
        if not prompt or prompt.lower() in {"exit", "quit"}:
            self.exit()
            return
        event.input.disabled = True
        try:
            await self._execute(prompt)
        finally:
            event.input.disabled = False
            event.input.focus()
            self._refresh_status()

    # --- the run: native agent.iter() event stream -----------------------------

    async def _execute(self, prompt: str) -> None:
        """Run one turn via ``agent.iter()`` and render the typed event stream.

        ``_execute`` is a plain coroutine so it can be awaited directly in
        headless tests; :meth:`_on_submit` awaits it on the main thread.
        """
        log = self.query_one("#transcript", RichLog)
        stream = self.query_one("#stream", Static)

        log.write(Text(f"> {prompt}", style="bold green"))
        self._stream_clear(stream)

        # Per-turn buffers for the live widget. ``buf`` carries the accumulated
        # text/thinking for the *current* part; we switch style on part start.
        buf = ""
        style: str | None = None  # "think" | "reply" | None

        try:
            async with self.agent.iter(
                prompt,
                deps=self.deps,
                message_history=self.history,
                usage_limits=self._limits,
            ) as run:
                async for node in run:
                    if Agent.is_user_prompt_node(node):
                        continue
                    if Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as request_stream:
                            async for event in request_stream:
                                if isinstance(event, PartStartEvent):
                                    buf, style = self._on_part_start(event, stream, buf, style)
                                elif isinstance(event, PartDeltaEvent):
                                    buf = self._on_part_delta(event, stream, buf, style)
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
                                log.write(Text(output, style="white"))
            self._stream_clear(stream)
        except RunPaused as pause:
            self._stream_clear(stream)
            self._render_pause(log, pause)
        except UsageLimitExceeded as exhausted:
            self._stream_clear(stream)
            log.write(Text(f"[budget exhausted: {exhausted}]", style="bold red"))
        finally:
            self._refresh_status()

    # --- live part rendering ---------------------------------------------------

    def _on_part_start(
        self,
        event: PartStartEvent,
        stream: Static,
        buf: str,
        style: str | None,
    ) -> tuple[str, str | None]:
        part = event.part
        if isinstance(part, TextPart):
            new_style: str | None = "reply"
            buf = part.content
        elif isinstance(part, ThinkingPart):
            new_style = "think"
            buf = f"{_THINK}{part.content}"
        else:
            # Tool calls form here but we render them at CallToolsNode; ignore.
            return buf, style
        self._stream_render(stream, buf, new_style)
        return buf, new_style

    def _on_part_delta(
        self,
        event: PartDeltaEvent,
        stream: Static,
        buf: str,
        style: str | None,
    ) -> str:
        delta = event.delta
        if isinstance(delta, TextPartDelta):
            chunk = delta.content_delta or ""
            buf += chunk
            self._stream_render(stream, buf, "reply")
        elif isinstance(delta, ThinkingPartDelta):
            chunk = delta.content_delta or ""
            buf += chunk
            self._stream_render(stream, buf, "think")
        # ToolCallPartDelta (args streaming) is ignored — rendered at CallToolsNode.
        return buf

    def _stream_render(self, stream: Static, buf: str, style: str | None) -> None:
        if not buf:
            stream.update("")
            return
        if style == "think":
            stream.update(Text(buf, style="dim italic"))
        else:
            stream.update(Text(buf))

    def _stream_clear(self, stream: Static) -> None:
        stream.update("")

    # --- pause surfacing -------------------------------------------------------

    def _render_pause(self, log: RichLog, pause: RunPaused) -> None:
        from .control import PauseReason  # noqa: PLC0415

        if pause.reason == PauseReason.human_action_required and pause.content is not None:
            log.write(Text(pause.content, style="bold magenta"))
        else:
            thr = f" (threshold {pause.threshold})" if pause.threshold else ""
            log.write(Text(f"[run paused: {pause.reason.value}{thr}]", style="bold yellow"))


def run_tui(model: str | None = None) -> None:
    """Launch the Textual TUI. Defaults to the configured provider model."""
    deps = make_deps(Path.cwd())
    agent = build_agent(deps, model=model)
    label = model if isinstance(model, str) else DEFAULT_MODEL
    DeverinoTUI(agent, deps, label=label).run()


def tui(inputs: Iterable[str] | None = None) -> None:
    """Module-level convenience entry (mirrors ``chat``)."""
    run_tui()


def main() -> None:
    import sys
    from pathlib import Path

    from .log import configure_logging, get_logger, install_excepthook

    log_path = configure_logging(Path.cwd())
    install_excepthook()
    try:
        run_tui()
    except Exception as exc:  # noqa: BLE001 - clear message at the CLI boundary
        get_logger("deverino_v2.tui").exception("TUI crashed")
        msg = str(exc)
        if "API_KEY" in msg.upper() or "api key" in msg.lower() or "ENDPOINT" in msg:
            print(
                "error: the model provider is not configured. Copy .env.example to .env and "
                "fill in the values for your provider (PROVIDER=azure|anthropic). Azure needs "
                "AZURE_OPENAI_ENDPOINT/KEY/DEPLOYMENT (+API_VERSION unless /v1); Anthropic needs "
                "ANTHROPIC_API_KEY and ANTHROPIC_MODEL.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"deverino-tui crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["DeverinoTUI", "main", "run_tui", "tui"]
