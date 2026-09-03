# Tool-failure Semantics

**Status:** Approved for implementation
**Date:** 2026-08-20
**Supersedes:** The duplicate-call portions of `docs/20260809-control-plane.md`

## Goal

Count consecutive tool-execution failures within one agent run without treating a repeated
successful call as a failure. Preserve `max_calls_per_run` as a hard per-tool policy limit.

## Context

`ToolPolicy` currently records an exact `tool_name + arguments` signature in `_seen`. A later
matching call is refused, published as `ToolReturned(failed=True)`, and surfaced to the model as
`ToolFailed` (`src/corvid_harness/prompts/enforcement.py:37-59,93-113`). `RunControl` increments
for every such failed return and `circuit_breaker_hooks()` pauses the run at three consecutive
failures (`src/corvid_harness/control/pause.py:52-70`,
`src/corvid_harness/control/circuit_breaker.py:33-47`).

That conflates a policy refusal with a tool that could not perform its requested work. Repeating
an exact read, listing, or query is legitimate when workspace state may have changed or when the
previous result is insufficient.

## Decisions

### Repeated calls

The harness must permit every repeated tool call. It must not deduplicate calls by tool name or
arguments.

Remove `_seen` and `_args_key()` from `ToolPolicy`. `ToolPolicy.guard()` receives only the tool
name and enforces only an explicitly configured `max_calls_per_run[tool_name]` limit. It continues
to increment the per-tool call count only for calls that will execute a tool handler.

The system prompt must replace the current duplicate-call prohibition with this guidance:

> Re-run a tool when state may have changed or prior output is insufficient. After a tool error,
> change arguments or choose another tool unless the error indicates a transient condition.

This is advice, not an enforcement rule.

### Three distinct tool outcomes

Add a `ToolRefused` event to `src/corvid_harness/events/base.py`:

```python
@register_event
class ToolRefused(BaseEvent):
    type: Literal["tool_refused"] = "tool_refused"
    tool_name: str
    reason: str
```

`ToolReturned` represents a handler outcome only:

- `failed=False`: the handler completed and returned a result.
- `failed=True`: the handler failed or requested a model-visible retry.

`ToolRefused` records a policy decision made before the handler starts. It is neither a successful
handler result nor a tool-execution failure.

Export `ToolRefused` from `src/corvid_harness/events/__init__.py` and add it to the public event
exports in `src/corvid_harness/events/base.py`. Existing stored `ToolReturned` events remain
compatible because their schema is unchanged.

### Per-tool call budget

Keep `ToolPolicy.max_calls_per_run` and its existing default of no configured per-tool limits.
When a configured limit has been reached:

1. Publish `ToolRefused(session_id=..., tool_name=..., reason=...)`.
2. Raise `ToolFailed(reason)` so the model receives the refusal and can adapt.
3. Do not publish `ToolReturned` for that request.
4. Do not increment, reset, or otherwise alter `RunControl.consecutive_failures`.

The result text must name the tool and configured limit, for example:

```text
'list_directory' exceeded its per-run budget of 2 call(s)
```

The policy must leave its call count unchanged for a refused call.

### Circuit-breaker meaning and lifecycle

`RunControl` derives `consecutive_failures` from `ToolReturned(failed=True)` and resets the
count on `ToolReturned(failed=False)`. It ignores `ToolRefused` events.

`SessionStarted` is the run boundary. `RunControl.apply()` must reset the count to zero when it
receives `SessionStarted`, before any tool can execute in that agent run. The event is already
published by `_event_hooks().on_before_run`, after event replay and before tool hooks execute.
This supersedes the session-scoped lifecycle recorded in
`docs/20260809-control-plane.md:305-313`.

`circuit_breaker_hooks()` continues to pause before starting a tool call when the count is at
its configured threshold. Three actual, consecutive handler failures in one agent run therefore
still pause the agent. A repeated successful call resets the counter normally.

### Real failures

Keep the existing event paths for real handler failures:

- `_event_hooks().on_retryable_tool_error` publishes
  `ToolReturned(failed=True)` and raises `ToolFailed`.
- `_event_hooks().on_tool_error` publishes `ToolReturned(failed=True)` and re-raises the original
  exception.
- `_event_hooks().on_after_tool` publishes `ToolReturned(failed=False)` for every successful
  handler result.

No policy refusal may enter these failure paths.

## File-level changes

| File | Change |
| --- | --- |
| `src/corvid_harness/events/base.py` | Define and register `ToolRefused`; export it. Leave `ToolReturned.failed` unchanged. |
| `src/corvid_harness/events/__init__.py` | Re-export `ToolRefused`. |
| `src/corvid_harness/prompts/enforcement.py` | Remove `_seen` and `_args_key`; enforce only `max_calls_per_run`; publish `ToolRefused` before raising `ToolFailed` when the limit is reached. |
| `src/corvid_harness/prompts/blocks.py` | Replace the duplicate-call prohibition with the advisory guidance above. |
| `src/corvid_harness/control/pause.py` | Reset `RunControl` on `SessionStarted`; retain its `ToolReturned` outcome rule. |
| `src/corvid_harness/control/circuit_breaker.py` | Clarify comments and docstrings so the threshold is described as handler failures in one agent run. No hook behavior change is required. |
| `tests/test_control.py` | Remove duplicate refusal and duplicate-loop expectations; add acceptance coverage for repeated successful calls, budget refusals, real failures, and `SessionStarted` reset behavior. |
| `tests/test_prompts.py` | Keep per-tool budget coverage and revise it to assert a `ToolRefused` event. |
| `tests/test_events.py` | Add event-store round-trip coverage for `ToolRefused`. |
| `docs/20260809-control-plane.md` | Add a dated amendment stating that policy refusals use `ToolRefused`, do not consume the consecutive-tool-failure threshold, and that `SessionStarted` resets the counter. |

## Acceptance criteria

1. Two calls with the same tool name and arguments both execute when no per-tool limit is
   configured. Each produces `ToolReturned(failed=False)` when the handler succeeds.
2. The three-strike circuit breaker still pauses after three consecutive real tool failures. The
   existing missing-file scenario is a valid integration seam because every attempt reaches the
   handler.
3. A configured per-tool budget refuses the first call beyond its limit, publishes one
   `ToolRefused`, and returns a model-visible `ToolFailed` result. It publishes no failed
   `ToolReturned` event.
4. A policy refusal leaves a nonzero `RunControl.consecutive_failures` value unchanged. A later
   successful handler result resets it to zero.
5. Replaying an event store containing pre-change `ToolReturned` records and new `ToolRefused`
   records succeeds. `SessionStarted` resets the replayed count before the next agent run can
   execute a tool, so historical policy refusals cannot pause the new run.
6. The tool-budget prompt contains no statement that repeated calls are refused. It advises
   changed arguments or a different tool only after an actual tool error.
7. `uv run pytest tests/test_control.py tests/test_prompts.py tests/test_events.py -q`,
   `uv run ruff check .`, and `uv run ty check src` pass.

## Historical event policy

The event log is append-only. Pre-change policy refusals were stored as
`ToolReturned(failed=True)`, and their payload has no source field that can distinguish them from
actual historical tool failures. The implementation must not rewrite or infer a new meaning for
those records.

`SessionStarted` resets the projection after replay and before the next tool call. Historical
records therefore remain readable without affecting the active run. New policy refusals use
`ToolRefused` and never enter the counter. This keeps the schema change forward-correct without a
destructive event-log migration.

## Non-goals

- Inferring whether a repeated call is justified from workspace mutations, timestamps, or model
  history.
- Changing `max_calls_per_run` defaults or adding limits for tools that are currently unbounded.
- Replacing framework `UsageLimits` for requests, tool calls, or tokens.
- Adding a model call, classifier, or heuristic loop detector for repeated tool calls.
