"""Stop-signal hook — the enforced ``orchestrator_action_required`` convention.

The old harness wrapped a tool result in JSON ``{"orchestrator_action_required": True, ...}``
and relied on policy *text* to make the model stop — it was never enforced. Here a
``tool_execute`` *wrap* hook inspects each executed tool's result: if it is JSON carrying that
flag, the hook raises :class:`RunPaused` (reason ``human_action_required``) with the tool's
``content`` to surface verbatim, instead of returning the result. The run aborts and the REPL
surfaces ``content`` unchanged.

This is a ``tool_execute`` wrap, the same seam the dedup/budget guard uses. Composition is
robust to ordering: if an *inner* wrap raised :class:`ToolFailed` (a policy refusal), it
propagates out of ``handler(args)`` here — we re-raise it without inspecting anything, so the
stop-signal only ever inspects results from calls that actually executed.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ToolCallPart

from ..deps import Deps
from .pause import PauseReason, RunPaused


def _extract_action_required(result: Any) -> str | None:
    """Return the ``content`` to surface verbatim if ``result`` signals a human action.

    Tolerant: non-JSON or a missing key returns ``None`` (pass through). The convention is a
    JSON object with ``orchestrator_action_required: true`` and a ``content`` string; the
    model is told this shape in the tool policy block.
    """
    if not isinstance(result, str):
        return None
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    if not parsed.get("orchestrator_action_required"):
        return None
    content = parsed.get("content")
    return content if isinstance(content, str) else None


def stop_signal_hooks() -> Hooks:
    """Build the Hooks capability that enforces the ``orchestrator_action_required`` stop."""
    hooks = Hooks()

    @hooks.on.tool_execute
    async def inspect_result(
        _ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: object,
        args: Any,
        handler: Any,
    ) -> Any:
        try:
            result = await handler(args)
        except ToolFailed:
            # A policy refusal (dedup/budget) from an inner wrap — let it propagate; the
            # failed ToolReturned was already published by the enforcement hook.
            raise
        content = _extract_action_required(result)
        if content is not None:
            raise RunPaused(
                PauseReason.human_action_required,
                content=content,
                threshold=None,
            )
        return result

    return hooks


__all__ = ["stop_signal_hooks"]
