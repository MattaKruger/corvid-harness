"""deverino-v2: a pydantic-ai-harness-native, event-sourced agent harness.

Entry point for the ``deverino-v2`` console script. Wires the event spine
(``make_deps``), builds the agent, subscribes a ``SessionState`` projection, and runs an
interactive REPL that carries conversation history across turns.

Requires a provider API key in the environment (e.g. ``ANTHROPIC_API_KEY``) for the
default model.
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage

from .agent import (
    DEFAULT_MODEL,
    build_agent,
    compact_focus,
    compact_history,
    is_compact_command,
)
from .config import usage_limits
from .control import RunPaused
from .deps import Deps, make_deps
from .events import SessionState


def run_repl(
    agent: Agent[Deps, str],
    deps: Deps,
    *,
    inputs: Iterable[str],
    session: str | None = None,
    out=sys.stdout,
) -> list[Any]:
    """Drive the agent turn-by-turn over ``inputs``, threading history across turns.

    Returns the final message history. This is the conversational core, separated from
    stdin/stdout so it's testable; :func:`chat` wraps it with the real input loop.

    ``session`` names the conversation. Omitted, a fresh id is minted and the conversation
    ends with the process — a ``scope="session"`` memory written under it is unreadable
    afterwards. Pass a name (``--session``) to resume one
    (``docs/20260815-memory-scope-and-provenance.md`` §1).

    A run may be aborted by the control plane (:class:`RunPaused` — a human-in-loop stop-signal
    or a consecutive-failure circuit trip) or by the framework (:class:`UsageLimitExceeded` —
    a request/token/tool-call budget). Both are caught here: the turn ends, the reason (or the
    verbatim human-in-loop content) is surfaced, and history is preserved for the next turn.
    """
    session_state = SessionState()
    deps.bus.subscribe(session_state.apply)
    # Feature 2: give the blackboard a stable conversation id (not the per-run
    # ``ctx.run_id``, which changes each turn) so durable memory/state persist
    # across the conversation. A named session makes it survive the process too.
    deps.blackboard.set_session(session or str(uuid.uuid4()))
    history: list[Any] = []
    limits = usage_limits()

    for prompt in inputs:
        if not prompt.strip() or prompt.strip().lower() in {"exit", "quit"}:
            break
        if is_compact_command(prompt):
            model = agent.model
            if model is None:
                print("[history compaction failed: no active model]", file=out)
            else:
                usage = RunUsage()
                before = len(history)
                try:
                    compacted = asyncio.run(
                        compact_history(
                            history,
                            model=model,
                            focus=compact_focus(prompt),
                            usage=usage,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 — retain history after provider failures
                    print(f"[history compaction failed: {exc}]", file=out)
                else:
                    history = compacted
                    if usage.requests:
                        print(
                            f"[history compacted: {before} → {len(history)} messages]",
                            file=out,
                        )
                    else:
                        print(f"[history unchanged: {before} messages]", file=out)
            print(
                f"[{session_state.tool_calls} tool call(s) · offset {session_state.last_offset}]",
                file=out,
            )
            continue
        try:
            result = agent.run_sync(
                prompt, deps=deps, message_history=history, usage_limits=limits
            )
            history = result.all_messages()
            print(result.output, file=out)
        except RunPaused as pause:
            # The control plane decided the run should stop. Surface the verbatim content for
            # a human-in-loop pause, or the reason for a circuit trip. History is preserved up
            # to the abort for the next turn.
            if pause.reason.value == "human_action_required" and pause.content is not None:
                print(pause.content, file=out)
            else:
                print(
                    f"[run paused: {pause.reason.value}"
                    + (f" (threshold {pause.threshold})" if pause.threshold else "")
                    + "]",
                    file=out,
                )
        except UsageLimitExceeded as exhausted:
            print(f"[budget exhausted: {exhausted}]", file=out)
        print(
            f"[{session_state.tool_calls} tool call(s) · offset {session_state.last_offset}]",
            file=out,
        )

    return history


def chat(model: str | Model | None = None, session: str | None = None) -> None:
    """Interactive REPL on stdin/stdout. Blank line, ``exit``/``quit``, or EOF ends it.

    Defaults to the configured provider (``settings.provider``); pass ``model`` to override.
    ``session`` names the conversation so it can be resumed (see :func:`run_repl`).
    """
    deps = make_deps(Path.cwd())
    agent = build_agent(deps, model=model)

    label = model if isinstance(model, str) else DEFAULT_MODEL
    print(f"deverino-v2 ({label}) — type a message, or blank/exit to quit.")
    if session:
        print(f"session: {session}")

    def _readlines() -> Iterable[str]:
        while True:
            try:
                yield input("> ")
            except (EOFError, KeyboardInterrupt):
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
        chat(session=_session_arg("deverino-v2"))
    except Exception as exc:
        get_logger("deverino_v2").exception("REPL crashed")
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
        print(f"deverino crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["chat", "main", "run_repl"]
