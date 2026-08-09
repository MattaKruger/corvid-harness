"""Tool-policy enforcement (Feature 5, Seam B: enforcement as hooks, not grammar).

The old ACDL faked enforcement as a parsed turn-loop grammar that never ran. Here the policy
*text* (``TOOL_BUDGET`` in :mod:`deverino_v2.prompts.blocks`) tells the model what happens;
the actual enforcement is real code: a per-run counter + seen-set on :class:`ToolPolicy`,
applied via the ``tool_execute`` wrap hook. A refused call raises :class:`ToolFailed` so the
model sees a real failed-tool result (no retry budget consumed) and the tool handler is *not*
invoked.

Budgets are per-tool per-run and reset each run (``before_run``). The framework owns the
overall step limit; this module owns the tool-call budget + duplicate guard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ToolCallPart

from ..deps import Deps


@dataclass(slots=True)
class ToolPolicy:
    """Per-run tool-call budget + duplicate-call guard.

    Held on :class:`Deps` (a frozen dataclass holding a *reference* to this mutable object)
    so the enforcement hooks can read and mutate it across the run. ``reset_for_run`` clears
    the per-run state at run start.
    """

    max_calls_per_run: dict[str, int] = field(default_factory=dict)
    _calls: dict[str, int] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def reset_for_run(self) -> None:
        self._calls.clear()
        self._seen.clear()

    def guard(self, tool_name: str, args_key: str) -> str | None:
        """Return a refusal message, or ``None`` to allow the call.

        Allowed calls are recorded (count incremented, args_key added to the seen-set). The
        caller raises :class:`ToolFailed` with a non-``None`` message so the model sees a real
        failed-tool result (no retry budget consumed) rather than a synthetic success string.
        """
        if args_key in self._seen:
            return f"duplicate call to '{tool_name}' refused by tool policy"
        limit = self.max_calls_per_run.get(tool_name)
        if limit is not None and self._calls.get(tool_name, 0) >= limit:
            return f"'{tool_name}' exceeded per-run budget of {limit} call(s)"
        self._seen.add(args_key)
        self._calls[tool_name] = self._calls.get(tool_name, 0) + 1
        return None


def _args_key(args: Any) -> str:
    try:
        return json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(args)


def enforcement_hooks(policy: ToolPolicy) -> Hooks:
    """Build the Hooks capability that enforces ``policy`` on every tool call.

    ``before_run`` resets per-run counters; ``tool_execute`` wraps each call, refusing
    duplicates/budget breaches by publishing a failed ``ToolReturned`` and raising ``ToolFailed``
    (the model sees a real failed-tool result, no retry budget consumed; the handler is *not*
    invoked). The failed ``ToolReturned`` keeps the log as the source of truth for the circuit
    breaker's consecutive-failure count.
    """
    hooks = Hooks()

    @hooks.on.before_run
    async def reset(_ctx: RunContext[Deps]) -> None:
        policy.reset_for_run()

    @hooks.on.tool_execute
    async def guard_call(
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: object,
        args: Any,
        handler: Any,
    ) -> Any:
        key = f"{call.tool_name}:{_args_key(args)}"
        refusal = policy.guard(call.tool_name, key)
        if refusal is not None:
            # Record the refusal on the log as a failed tool return *before* raising, so the
            # event log stays the source of truth (the circuit-breaker projection derives its
            # consecutive-failure count from ``ToolReturned(failed=True)``). ``after_tool_execute``
            # does not fire on a wrap raise, so we publish here.
            from ..events import ToolReturned  # noqa: PLC0415 - avoid a circular import at load

            await ctx.deps.bus.publish(
                ToolReturned(
                    session_id=ctx.run_id or "",
                    tool_name=call.tool_name,
                    result=refusal,
                    failed=True,
                )
            )
            # Idiomatic failure path (pydantic-ai skill guidance): raise ToolFailed so the
            # model sees a real failed-tool result and adapts, without consuming the retry
            # budget. The handler is not invoked.
            raise ToolFailed(refusal)
        return await handler(args)

    return hooks


__all__ = ["ToolPolicy", "enforcement_hooks"]
