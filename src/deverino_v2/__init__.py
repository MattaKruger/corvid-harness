"""deverino-v2: a pydantic-ai-harness-native, event-sourced agent harness.

Entry point for the ``deverino-v2`` console script. Wires the event spine
(``make_deps``), builds the agent, subscribes a ``SessionState`` projection, and runs an
interactive REPL that carries conversation history across turns.

Requires a provider API key in the environment (e.g. ``ANTHROPIC_API_KEY``) for the
default model.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any
import uuid

from pydantic_ai import Agent
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models import Model

from .agent import DEFAULT_MODEL, build_agent
from .config import usage_limits
from .control import RunPaused
from .deps import Deps, make_deps
from .events import SessionState


def run_repl(
    agent: Agent[Deps, str],
    deps: Deps,
    *,
    inputs: Iterable[str],
    out=sys.stdout,
) -> list[Any]:
    """Drive the agent turn-by-turn over ``inputs``, threading history across turns.

    Returns the final message history. This is the conversational core, separated from
    stdin/stdout so it's testable; :func:`chat` wraps it with the real input loop.

    A run may be aborted by the control plane (:class:`RunPaused` — a human-in-loop stop-signal
    or a consecutive-failure circuit trip) or by the framework (:class:`UsageLimitExceeded` —
    a request/token/tool-call budget). Both are caught here: the turn ends, the reason (or the
    verbatim human-in-loop content) is surfaced, and history is preserved for the next turn.
    """
    session = SessionState()
    deps.bus.subscribe(session.apply)
    # Feature 2: give the blackboard a stable conversation id (not the per-run
    # ``ctx.run_id``, which changes each turn) so durable memory/state persist
    # across the conversation.
    deps.blackboard.set_session(str(uuid.uuid4()))
    history: list[Any] = []
    limits = usage_limits()

    for prompt in inputs:
        if not prompt.strip() or prompt.strip().lower() in {"exit", "quit"}:
            break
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
        print(f"[{session.tool_calls} tool call(s) · offset {session.last_offset}]", file=out)

    return history


def chat(model: str | Model | None = None) -> None:
    """Interactive REPL on stdin/stdout. Blank line, ``exit``/``quit``, or EOF ends it.

    Defaults to the configured provider (``settings.provider``); pass ``model`` to override.
    """
    deps = make_deps(Path.cwd())
    agent = build_agent(deps, model=model)

    label = model if isinstance(model, str) else DEFAULT_MODEL
    print(f"deverino-v2 ({label}) — type a message, or blank/exit to quit.")

    def _readlines() -> Iterable[str]:
        while True:
            try:
                yield input("> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return

    run_repl(agent, deps, inputs=_readlines())


def main() -> None:
    from .log import configure_logging, get_logger, install_excepthook

    log_path = configure_logging(Path.cwd())
    install_excepthook()
    try:
        chat()
    except Exception as exc:  # noqa: BLE001 - surface a clear message at the CLI boundary
        get_logger("deverino_v2").exception("REPL crashed")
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
        print(f"deverino crashed — full traceback in: {log_path}", file=sys.stderr)
        raise


__all__ = ["chat", "main", "run_repl"]
