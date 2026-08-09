"""Circuit-breaker hook — the consecutive-tool-failure trigger.

The old circuit breaker also owned the token budget; that is now :class:`UsageLimits` (raised by
the framework as :class:`UsageLimitExceeded`). What is genuinely left for a custom breaker is the
one thing pydantic-ai does not cover natively: **consecutive tool failures**. The projection
(:class:`RunControl`) derives the count from ``ToolReturned(failed=...)`` on the log; this hook
reads it before each tool call and raises :class:`RunPaused` (reason ``consecutive_failures``)
when the count exceeds ``max_retries``.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.messages import ToolCallPart

from ..deps import Deps
from .pause import PauseReason, RunPaused


def circuit_breaker_hooks() -> Hooks:
    """Build the Hooks capability that trips the breaker on consecutive failures.

    A ``before_tool_execute`` hook: cheap, runs before the tool handler, refuses to start a call
    that would push the run past the failure threshold. The ``max_retries`` threshold lives on
    :class:`RunControl` (held on :class:`Deps`); the count is derived from the log by the
    projection, so this hook reads :attr:`RunControl.consecutive_failures`.
    """
    hooks = Hooks()

    @hooks.on.before_tool_execute
    async def trip(
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: object,
        args: Any,
    ) -> Any:
        control = ctx.deps.run_control
        if control.consecutive_failures >= control.max_retries:
            raise RunPaused(
                PauseReason.consecutive_failures,
                threshold=str(control.max_retries),
            )
        return args

    return hooks


__all__ = ["circuit_breaker_hooks"]
