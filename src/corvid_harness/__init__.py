"""corvid-harness: a pydantic-ai-harness-native, event-sourced agent harness.

Entry point for the ``corvid-harness`` console script. Wires the event spine (``make_deps``),
builds the agent, and runs an interactive REPL over a :class:`SessionCoordinator`, which
owns conversation history, turn sequencing, and post-run derived work. This module only
renders the coordinator's event stream.

Requires a provider API key in the environment (e.g. ``ANTHROPIC_API_KEY``) for the
default model.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models import Model

from .agent import (
    DEFAULT_MODEL,
    build_agent,
    compact_focus,
    is_compact_command,
)
from .config import usage_limits
from .control import PauseReason
from .deps import Deps, make_deps
from .session import (
    ProseStarted,
    SessionCoordinator,
    SessionEvent,
    TurnCompleted,
    TurnExhausted,
    TurnModelFailed,
    TurnPaused,
)


def _render(event: SessionEvent, out) -> None:
    """Print one coordinator event. Silent for anything the REPL does not surface."""
    if isinstance(event, TurnCompleted):
        print(event.output, file=out)
    elif isinstance(event, TurnPaused):
        # The control plane decided the run should stop. Surface the verbatim content for a
        # human-in-loop pause, or the reason for a circuit trip.
        pause = event.pause
        if pause.reason is PauseReason.human_action_required and pause.content is not None:
            print(pause.content, file=out)
        else:
            print(
                f"[run paused: {pause.reason.value}"
                + (f" (threshold {pause.threshold})" if pause.threshold else "")
                + "]",
                file=out,
            )
    elif isinstance(event, TurnExhausted):
        print(f"[budget exhausted: {event.error}]", file=out)
    elif isinstance(event, TurnModelFailed):
        print(f"[model error: {event.message}]", file=out)


def _event_loop() -> asyncio.AbstractEventLoop:
    """One event loop for the whole REPL session.

    ``asyncio.run`` per turn closes its loop on the way out, and a ``SqlEventStore``'s
    connection pool is bound to the loop that opened it — the second turn would fail with
    "attached to a different loop". ``Agent.run_sync``, which this replaced, reused a single
    loop for the same reason; the loop is left open for the life of the process.
    """
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop


async def _consume(stream: AsyncIterator[SessionEvent], out) -> None:
    async for event in stream:
        # Prose is streamed to the TUI a delta at a time; the REPL prints the completed
        # output once, so only the terminal events matter here.
        if not isinstance(event, ProseStarted):
            _render(event, out)


def run_repl(
    agent: Agent[Deps, str],
    deps: Deps,
    *,
    inputs: Iterable[str],
    session: str | None = None,
    out=sys.stdout,
) -> list[Any]:
    """Drive the agent turn-by-turn over ``inputs`` through one :class:`SessionCoordinator`.

    Returns the coordinator's final message history. This is the conversational core,
    separated from stdin/stdout so it's testable; :func:`chat` wraps it with the real input
    loop.

    ``session`` names the conversation. Omitted, the coordinator mints a fresh id and the
    conversation ends with the process — a ``scope="session"`` memory written under it is
    unreadable afterwards. Pass a name (``--session``) to resume one
    (``docs/20260815-memory-scope-and-provenance.md`` §1).

    A run may be aborted by the control plane (a human-in-loop stop-signal or a
    consecutive-failure circuit trip) or by the framework (a request/token/tool-call
    budget). The coordinator maps both to terminal events: the turn ends, the reason is
    surfaced, and the committed history is preserved for the next turn.
    """
    coordinator = SessionCoordinator(
        agent,
        deps,
        session_id=session,
        # Built here, not inside the coordinator, so the module-level ``usage_limits`` stays
        # the one seam a caller can substitute.
        limits=usage_limits(),
    )
    state = deps.state
    loop = _event_loop()

    for prompt in inputs:
        if not prompt.strip() or prompt.strip().lower() in {"exit", "quit"}:
            break
        if is_compact_command(prompt):
            before = len(coordinator.history)
            try:
                result = loop.run_until_complete(coordinator.compact(compact_focus(prompt)))
            except Exception as exc:  # noqa: BLE001 — retain history after provider failures
                print(f"[history compaction failed: {exc}]", file=out)
            else:
                if result.changed:
                    print(
                        f"[history compacted: {before} → {len(result.history)} messages]",
                        file=out,
                    )
                else:
                    print(f"[history unchanged: {before} messages]", file=out)
        else:
            loop.run_until_complete(_consume(coordinator.run_turn(prompt), out))
        print(
            f"[{state.tool_calls} tool call(s) · offset {state.last_offset}]",
            file=out,
        )

    return coordinator.history


def chat(model: str | Model | None = None, session: str | None = None) -> None:
    """Interactive REPL on stdin/stdout. Blank line, ``exit``/``quit``, or EOF ends it.

    Defaults to the configured provider (``settings.provider``); pass ``model`` to override.
    ``session`` names the conversation so it can be resumed (see :func:`run_repl`).
    """
    deps = make_deps(Path.cwd())
    agent = build_agent(deps, model=model)

    label = model if isinstance(model, str) else DEFAULT_MODEL
    print(f"corvid-harness ({label}) — type a message, or blank/exit to quit.")
    if session:
        print(f"session: {session}")

    def _readlines() -> Iterable[str]:
        while True:
            try:
                yield input("> ")
            except EOFError, KeyboardInterrupt:
                print()
                return

    run_repl(agent, deps, inputs=_readlines(), session=session)


def _session_arg(prog: str) -> str | None:
    """Parse ``--session`` off the console-script command line. Shared with the TUI.

    The only CLI flag either frontend takes. Kept here rather than in a ``cli`` module
    so there is one parser, not two that drift.
    """
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument(
        "--session",
        metavar="NAME",
        help="name this conversation so it can be resumed; default is a fresh id per process",
    )
    return parser.parse_args().session


def main() -> None:
    from .log import configure_logging, get_logger  # noqa: PLC0415

    log_path = configure_logging(Path.cwd())
    try:
        chat(session=_session_arg("corvid-harness"))
    except Exception as exc:
        get_logger("corvid_harness").exception("REPL crashed")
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
        print(f"corvid-harness crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["chat", "main", "run_repl"]
