"""Control plane — the machinery that stops a run the harness decides should not continue.

Replaces two things from the old harness:

- The ``orchestrator_action_required`` convention, which was *never enforced* there (a tool
  returned JSON, the policy text told the model to stop, no code did).
- The circuit-breaker sidecar that published ``StreamPaused`` for the worker loops to break
  on. In the new world pydantic-ai owns the loop, so the signal is a *raised exception* the
  REPL catches, not a log event the workers react to.

Most of the old circuit breaker (token/request/tool-call budgets) is now ``UsageLimits`` and
raised by the framework as ``UsageLimitExceeded``. What is genuinely left for a custom breaker
is the two things pydantic-ai does not cover natively — **consecutive tool failures** and the
**human-in-loop stop-signal**. Both raise :class:`RunPaused` here.

See ``docs/20260809-control-plane.md``.
"""

from __future__ import annotations

from .circuit_breaker import circuit_breaker_hooks
from .pause import PauseReason, RunControl, RunPaused
from .stop_signal import stop_signal_hooks

__all__ = [
    "PauseReason",
    "RunControl",
    "RunPaused",
    "circuit_breaker_hooks",
    "stop_signal_hooks",
]
