"""Tool-policy enforcement (Feature 5, Seam B: enforcement as hooks, not grammar).

The policy text (``TOOL_BUDGET`` in :mod:`corvid_harness.prompts.blocks`) tells the model what
happens; the actual enforcement is real code: a per-run counter on :class:`ToolPolicy`, applied
via the ``tool_execute`` wrap hook. A budget refusal raises :class:`ToolFailed` so the model sees
a failed-tool result (no retry budget consumed) and the tool handler is *not* invoked.

Budgets are per-tool per-run and reset each run (``before_run``). The framework owns the overall
step limit; this module owns only explicitly configured per-tool call budgets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ToolCallPart

from ..deps import Deps


@dataclass(slots=True)
class ToolPolicy:
    """Per-run tool-call budget.

    Held on :class:`Deps` (a frozen dataclass holding a *reference* to this mutable object) so
    the enforcement hooks can read and mutate it across the run. ``reset_for_run`` clears the
    per-run state at run start.
    """

    max_calls_per_run: dict[str, int] = field(default_factory=dict)
    _calls: dict[str, int] = field(default_factory=dict)

    def reset_for_run(self) -> None:
        self._calls.clear()

    def guard(self, tool_name: str) -> str | None:
        """Return a budget-refusal message, or ``None`` to allow the call."""
        limit = self.max_calls_per_run.get(tool_name)
        if limit is not None and self._calls.get(tool_name, 0) >= limit:
            return f"'{tool_name}' exceeded per-run budget of {limit} call(s)"
        self._calls[tool_name] = self._calls.get(tool_name, 0) + 1
        return None


def enforcement_hooks(policy: ToolPolicy) -> Hooks:
    """Build the Hooks capability that enforces ``policy`` on every tool call.

    ``before_run`` resets per-run counters; ``tool_execute`` wraps each call and refuses a
    budget breach by publishing ``ToolRefused`` and raising ``ToolFailed``. The handler is not
    invoked and the refusal does not alter the circuit-breaker projection.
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
        refusal = policy.guard(call.tool_name)
        if refusal is not None:
            from ..events import ToolRefused  # noqa: PLC0415 - avoid a circular import at load

            await ctx.deps.bus.publish(
                ToolRefused(
                    session_id=ctx.run_id or "",
                    tool_name=call.tool_name,
                    reason=refusal,
                )
            )
            # ToolFailed is model-visible and does not consume retry budget. The handler is not
            # invoked.
            raise ToolFailed(refusal)
        return await handler(args)

    return hooks


__all__ = ["ToolPolicy", "enforcement_hooks"]
