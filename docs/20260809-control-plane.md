# Control Plane: Circuit Breaker + Stop-Signal

**Status:** implemented (iteration 1) — all 6 phases landed. 34 tests pass; pyrefly clean.
**Date:** 2026-08-09
**Lives in:** `corvid-harness` (package `corvid_harness`).
**Depends on:**
- `corvid_harness/events/` (the event spine — to be enriched with a tool-failure flag)
- `corvid_harness/prompts/enforcement.py` (`ToolPolicy` + `ToolFailed` hook — the stop-signal
  reuses the same `tool_execute` wrap seam)
- `corvid_harness/__init__.py` (`run_repl` — where `RunPaused` / `UsageLimitExceeded` are caught)
**Feeds:**
- Feature 3 (PEEK) — the control plane is the "spine" the context map hangs off; a paused
  run is a paused materialization, and the stop-signal is how human-in-loop pauses surface.
- Phase 2 orchestration (goal loop) — `build_agent(assembly=...)` parametrization lands here.

## What this is

A **control plane** for the agent run: the machinery that *stops a run* when the harness
decides the model should not continue — for a human-in-loop pause, for a budget breach, or
for a failure cascade. It replaces two things from the old harness:

1. The **`orchestrator_action_required`** convention — which was *never enforced* in the old
   harness (the tool returned JSON, the policy *text* told the model to stop, no code did).
2. The **circuit breaker** sidecar (`harness_poc/core/processors/circuit_breaker.py` +
   `v2/subscribers/circuit_breaker.py`) — which published a `StreamPaused` event that the
   worker loops broke on. In the new world we don't own the loop, so that pattern does not
   map directly.

## What the old circuit breaker actually was

`harness_poc/core/processors/` ran three **sidecar asyncio tasks** subscribed to the session's
event stream:

- `run_circuit_breaker` — watched `SkillCompleted` + `LLMActionEmitted`, published
  `StreamPaused` when consecutive skill failures > `max_retries` (`reason="consecutive_failures"`)
  or cumulative tokens > `max_tokens` (`reason="budget_exhausted"`).
- `run_llm_worker` / `run_tool_worker` — the actual ReAct loop workers; they `break` their
  `async for event in bus.subscribe_session(...)` loop on `StreamPaused`.
- `ProcessorSupervisor` — owned the task lifecycle (`start`/`stop`/`restart`/`cancel_in_flight`).
- `repl.py` subscribed to `StreamPaused` via `on_pause`; the reducers projection derived a
  `stream_paused` flag from it.

So the old pattern was: **a sidecar subscriber watches the log and publishes a pause event;
the workers and REPL react to it.** It was a *pause signal*, not an exception — the loop
"stopped" because the workers broke out of their own event loop. The old harness owned the loop.

`orchestrator_action_required` (`harness_poc/core/runtime/pydantic_runtime.py:743`) wrapped a
tool result in JSON `{"orchestrator_action_required": True, ...}` and relied on policy text.
Pure prompt, no code. That is the gap this doc closes.

## The key difference in the new world

We don't own the loop anymore — **pydantic-ai owns it.** There are no worker tasks to break.
The old "sidecar publishes `StreamPaused` → workers break" pattern does not map. Instead the
control plane uses three pydantic-ai-native mechanisms:

| Concern | Old harness | New mechanism |
|---|---|---|
| Max tool rounds / request limit | `ToolBudgetBlock` text | `UsageLimits(request_limit=...)` — framework-owned, raises `UsageLimitExceeded` |
| Token budget | circuit breaker `max_tokens` | `UsageLimits(total_tokens_limit=...)` — framework-owned, same exception |
| Tool-call budget | `ToolBudgetBlock` text | `UsageLimits(tool_calls_limit=...)` — framework-owned |
| Duplicate tool calls | policy text | ✅ done — `ToolPolicy` + `ToolFailed` hook |
| **Consecutive tool failures** | circuit breaker `max_retries` | **`CircuitBreaker` projection + hook raises `RunPaused`** — not a pydantic-ai native limit |
| **Human-action-required stop** | `orchestrator_action_required` JSON + text (never enforced) | **`tool_execute` wrap hook raises `RunPaused`** — not a native limit |

**Most of the old circuit breaker is now `UsageLimits`.** What is genuinely left for a custom
circuit breaker is exactly the two things pydantic-ai does not natively cover: **consecutive
tool failures** and the **human-action-required stop-signal**. Both become: a projection tracks
state, a hook raises `RunPaused`, the REPL catches it and surfaces the reason/content unchanged.

## Verified pydantic-ai facts (v2.27)

- **A custom exception raised from a hook propagates and aborts the run.** From the
  `building-pydantic-ai-agents` skill (TOOLS-ADVANCED.md:72): *"Any other exception [besides
  `ToolFailed`/`ModelRetry`] propagates and aborts the run."* So a `RunPaused` raised from a
  `tool_execute` wrap hook aborts `agent.run`; the REPL catches it. This is the
  raise-and-catch primitive the control plane rests on.
- **`ToolFailed` is the wrong primitive for a stop-signal.** `ToolFailed` is *model-visible*
  (the model sees a failed-tool result and adapts, no retry budget consumed) — that is the
  opposite of "stop the run." The stop-signal wants the run to *end*, so it raises a *custom*
  exception, not `ToolFailed`. (The dedup/budget guard in `enforcement.py` correctly uses
  `ToolFailed`; the stop-signal does not.)
- **`UsageLimits`** (`pydantic_ai.usage.UsageLimits`) — fields: `request_limit` (default 50),
  `tool_calls_limit`, `total_tokens_limit`, `input_tokens_limit`, `output_tokens_limit`,
  `cost_limit`, `per_request_input_tokens_limit`, `count_tokens_before_request`. Passed to
  `agent.run(usage_limits=...)`. Breaching raises `UsageLimitExceeded`. This owns the
  request/token/tool-call budgets natively — the control plane does **not** re-implement them.
- **`after_run`** gets `result: AgentRunResult` with `result.usage` (`RunUsage`:
  `input_tokens`, `output_tokens`, `requests`, `cost`). But `after_run` fires at run *end* —
  so mid-run token budget is **not** a control-plane concern; it is `UsageLimits`'. The
  control plane's `CircuitBreaker` projection tracks *tool failures* (per-tool, from the log),
  not tokens.
- **`for_run()` for per-run state.** The skill warns that mutable per-run state on a capability
  shared across concurrent runs is unsafe; override `for_run()` to return a fresh instance
  (`replace(self)`). The control-plane projection held on `Deps` (sequential REPL) is acceptable
  now; if concurrent runs arrive, move it into a capability with `for_run()`.

## Architecture

```mermaid
graph TD
    Run["agent.run (pydantic-ai owns the loop)"] -->|tool_execute wrap| Stop["StopSignal hook"]
    Run -->|before_tool_execute| CB["CircuitBreaker hook"]
    Run -->|usage_limits| UL["UsageLimits (framework)"]
    Stop -->|sees orchestrator_action_required| RP["raise RunPaused"]
    CB -->|consecutive failures > max_retries| RP
    UL -->|breach| ULE["raise UsageLimitExceeded"]
    RP --> REPL["run_repl catches RunPaused"]
    ULE --> REPL
    REPL -->|surface content unchanged / reason| Out["user"]
    CB -->|subscribe| Bus["EventBus"]
    Bus -->|ToolReturned(failed=...)| Log["EventStore"]
    Log --> CB
```

## Component design

### `control/pause.py` — the exception + projection

```python
class PauseReason(StrEnum):
    human_action_required = "human_action_required"
    consecutive_failures = "consecutive_failures"
    # budget_exhausted is intentionally NOT here — it is UsageLimitExceeded.


class RunPaused(Exception):
    """Raised by a control-plane hook to abort the run cleanly.

    NOT ToolFailed: we do not want the model to 'see and adapt' — we want the run to end.
    Propagates out of agent.run; the REPL catches it and surfaces content/reason unchanged.
    """

    reason: PauseReason
    content: str | None  # for human_action_required: the tool content to surface verbatim
    threshold: str | None  # for consecutive_failures: the breached limit, for observability
```

A `RunControl` projection (or just fields on `Deps` — see "where does state live") tracks the
control-plane state the hooks read: consecutive failure count, last failure. It subscribes to
the bus (like `SessionState`) so it derives from the log.

### `control/stop_signal.py` — the human-in-loop trigger

A `tool_execute` wrap hook. After `result = await handler(args)`, inspect the result:

- If the result is a JSON object containing `"orchestrator_action_required": true`, raise
  `RunPaused(reason=human_action_required, content=<the tool's content>)` **instead of**
  returning `result`. The run aborts; the REPL surfaces `content` unchanged.
- Otherwise return `result` unchanged.

Detection is tolerant: try `json.loads(result)`; on non-JSON or missing key, pass through. A
tool that wants to surface a human-in-loop pause returns the conventional JSON; the harness
enforces the stop the old harness only *described*.

This reuses the exact seam the dedup/budget guard uses (`tool_execute` wrap), so both hooks
compose on the same agent. Ordering: the enforcement hook runs first (it may raise
`ToolFailed` for a duplicate — then the stop-signal hook never sees the call). The stop-signal
hook only runs on calls that *executed*.

### `control/circuit_breaker.py` — the consecutive-failure trigger

A projection subscribing to the bus, plus a `before_tool_execute` hook.

- The projection increments a consecutive-failure counter on `ToolReturned(failed=True)` and
  resets it on `ToolReturned(failed=False)`. (Requires the event-spine enrichment below.)
- The `before_tool_execute` hook checks the counter; if it exceeds `max_retries`, raises
  `RunPaused(reason=consecutive_failures, threshold=str(max_retries))` *before* the tool runs.
- `max_retries` is configured on `Deps`/`make_deps` (frozen config), not in the prompt.

Why a projection + hook, not a sidecar? There is no worker loop to break. The projection keeps
the log as the source of truth (a subscriber, like `SessionState`); the hook is the enforcement
point. The REPL catching `RunPaused` is the "workers broke" equivalent.

### `UsageLimits` wiring — framework-owned budgets

In `config.py`: add `max_request_limit`, `max_total_tokens`, `max_tool_calls` settings. In
`run_repl` (or `make_deps`): build `UsageLimits(...)` and pass to `agent.run_sync(...,
usage_limits=limits)`. The `TOOL_BUDGET` prompt block is updated to *describe* the configured
limits; `UsageLimits` *enforces* them. The old `max_consecutive_tool_rounds: 10` text becomes
a real `request_limit=10`. `UsageLimitExceeded` is caught in the REPL alongside `RunPaused`.

This is deliberately *not* a custom circuit-breaker concern — pydantic-ai already enforces it.

### REPL catch — `__init__.py`

`run_repl` wraps `agent.run_sync`:

```python
try:
    result = agent.run_sync(prompt, deps=deps, message_history=history, usage_limits=limits)
    history = result.all_messages()
    print(result.output, file=out)
except RunPaused as pause:
    # Surface content unchanged for human_action_required; reason for consecutive_failures.
    # History is preserved (the run produced messages up to the abort) for the next turn.
    ...
except UsageLimitExceeded as exhausted:
    # Surface "budget exhausted: <which limit>". History preserved.
    ...
```

Both end the turn cleanly and keep `history` for the next turn. Neither retries.

## Event-spine enrichment (decision A — confirmed)

To track consecutive tool failures with the log as the source of truth, `ToolReturned` gains a
`failed: bool` field (default `False`), and the enforcement hook publishes a failed
`ToolReturned` when it raises `ToolFailed`:

- `ToolReturned(..., failed=False)` for normal tool returns (today's behavior).
- The dedup/budget `tool_execute` wrap, when it raises `ToolFailed`, **also** publishes
  `ToolReturned(tool_name=..., result=<refusal>, failed=True)` before raising, so the log
  records the refused call as a failure. (Today a `ToolFailed` from the wrap produces *no*
  `ToolReturned` event — `after_tool_execute` does not fire on a wrap raise. This fills that
  gap.)
- `AssistantResponded` is unchanged. Token usage is **not** added to the log — `UsageLimits`
  owns the token budget natively via `result.usage`; the log does not need it.

This is the only event-spine change. It keeps the principle ("the event log is the source of
truth") intact: a projection can rebuild the failure count from the log.

Open sub-decision: should a *tool-handler* exception (the tool itself raised, not a policy
refusal) also publish `ToolReturned(failed=True)`? Today `after_tool_execute` fires after
successful execution; a tool that raises propagates and aborts the run (pydantic-ai does not
auto-recover a tool exception). If we want the circuit breaker to count *handler* exceptions
too, the event hook would need a `tool_execute_error` hook publishing a failed
`ToolReturned`. Defer until a real failure mode needs it — start with policy-refusal failures
only.

## Where the control-plane state lives

`RunControl` (the failure counter) as a projection held on `Deps`, subscribed to the bus — the
same pattern as `SessionState`. Sequential REPL is fine; the skill's concurrent-run warning is
noted and deferred. If concurrent runs arrive, promote `RunControl` (and `ToolPolicy`) into
capabilities with `for_run()` returning fresh instances.

`Deps` grows to `(workspace, bus, state, tool_policy, run_control)` and `make_deps` subscribes
both projections. `max_retries` lives on `Deps` (frozen config field) or on `RunControl`.

## `build_agent(assembly=...)` parametrization (confirmed, lands here)

`build_agent(deps, *, model=None, assembly: list[PromptBlock] | None = None)`. Default
`default_assembly()`. A future `goal_assembly(objective, budget)` passes its own list. One
agent-construction path, one control flow; the system prompt adapts. No behavior yet — pure seam
for Phase 2.

## Per-run conditional convention (confirmed: option i)

Once a dynamic block's data source exists (e.g. PEEK lands), the block is always registered but
may be empty for a given turn. Convention: the renderer emits a **minimal honest placeholder**
("no context map materialized for this corpus") rather than `""`. pydantic-ai always emits a
dynamic part, so `""` would be noise; a placeholder is honest to the model. No `ConditionalBlock`
type — keep two block shapes (Static/Dynamic).

This doc records the convention; it takes effect when Feature 3 lands.

## Phased plan (✅ all landed)

1. ✅ **`RunPaused` + REPL catch** (`control/pause.py`, `__init__.py`) — the exception +
   `RunControl` projection; the REPL catches `RunPaused` and `UsageLimitExceeded`.
2. ✅ **`UsageLimits` wiring** (`config.py` + REPL) — `max_request_limit` (default 10),
   `max_total_tokens`, `max_tool_calls` settings; `usage_limits()` builder; `TOOL_BUDGET` text
   updated to describe the framework-enforced limits.
3. ✅ **Stop-signal hook** (`control/stop_signal.py`) — the `orchestrator_action_required` trigger;
   a `tool_execute` wrap that raises `RunPaused(human_action_required)` with verbatim content. No
   event-spine change.
4. ✅ **Event-spine enrichment** — `ToolReturned.failed: bool`; the enforcement hook publishes a
   failed `ToolReturned` before raising `ToolFailed`.
5. ✅ **Circuit breaker** (`control/circuit_breaker.py`) — `RunControl` projection (subscribed
   to the bus in `make_deps`) + `before_tool_execute` hook raising
   `RunPaused(consecutive_failures)` when the count ≥ `max_retries` (default 3).
6. ✅ **`build_agent(assembly=...)`** — `assembly: Sequence[PromptBlock] | None = None`, defaulting
   to `default_assembly()`. Pure seam for Phase 2.

Tests at each step: `FunctionModel` (not `TestModel`) for any run touching real tools; a model
fn that emits a tool call returning the `orchestrator_action_required` JSON to exercise the
stop-signal; a model fn that triggers N failing calls to exercise the circuit breaker; a REPL
test that `RunPaused` is caught and content surfaced unchanged with history preserved.

After landing: re-review against the `building-pydantic-ai-agents` + `pydantic-ai-harness`
skills (the stop-signal's custom-exception-propagates behavior and the `for_run()` concurrency
note are the two things to double-check).

## Amendment (2026-08-20)

`docs/20260820-tool-failure-semantics-spec.md` supersedes every duplicate-call and
failure-count statement in this historical plan. Earlier descriptions remain as an implementation
record, not current behavior. Repeated tool calls execute normally. An explicitly configured
per-tool budget denial publishes `ToolRefused` and raises model-visible `ToolFailed`; it does not
publish `ToolReturned(failed=True)` or consume a circuit-breaker strike.

`ToolReturned(failed=True)` now represents a handler failure or a model-visible handler retry.
`SessionStarted` resets `RunControl`, so the three-strike threshold applies to consecutive real
tool failures within one agent run. Historical `ToolReturned(failed=True)` events remain
readable, then are cleared by the next `SessionStarted` before another tool can execute.

## Framework-skill review (2026-08-09)

Reviewed the landed control plane against the `building-pydantic-ai-agents` +
`pydantic-ai-harness` skills:

- **Custom exception propagates and aborts the run** (TOOLS-ADVANCED.md:72: "Any other
  exception [besides `ToolFailed`/`ModelRetry`] propagates and aborts the run"). Confirmed by
  the circuit-breaker and stop-signal tests: a `RunPaused` raised from a `tool_execute` wrap /
  `before_tool_execute` hook propagates out of `agent.run_sync`, caught by `run_repl`. This is
  the raise-and-catch primitive the whole control plane rests on.
- **`ToolFailed` is the wrong primitive for a stop-signal** — `ToolFailed` is *model-visible*
  (the model sees a failed-tool result and adapts, no retry budget consumed), the opposite of
  "stop the run." The stop-signal raises a *custom* `RunPaused` instead. The dedup/budget guard
  in `enforcement.py` correctly keeps using `ToolFailed` (it wants the model to adapt). Two
  distinct failure primitives for two distinct intents.
- **`UsageLimits` owns the budgets natively** — verified `UsageLimits(request_limit=...,
  total_tokens_limit=..., tool_calls_limit=...)` via `agent.run(usage_limits=...)`, raising
  `UsageLimitExceeded`. The control plane does **not** re-implement the token/request/tool-call
  budgets (the old circuit breaker's `max_tokens`); only the consecutive-failure budget is
  bespoke, because pydantic-ai has no native limit for it.
- **Per-run mutable state isolation** — `RunControl` (like `ToolPolicy`) is held on `Deps` and
  the failure count is derived from the log (not reset in `before_run` — it accumulates across
  the session, by design, since it's a *consecutive* failure count). The skill's
  concurrent-run warning applies to *per-run* mutable state; `RunControl` is session-scoped, so
  for the sequential REPL this is fine. If concurrent runs arrive, promote `RunControl` (and
  `ToolPolicy`) into capabilities with `for_run()` returning fresh instances. Note: the circuit
  breaker intentionally does **not** reset the count at `before_run` — a failure cascade
  should trip even if it spans the REPL's run boundary; `max_retries` is a *consecutive*
  threshold, not a per-run one.
- **`wrap_run()` / `try/finally` for cleanup** — not needed; the control plane raises to abort,
  it holds no external resources to clean up.

## Non-Goals

- A sidecar processor supervisor / asyncio task pool — pydantic-ai owns the loop.
- Re-implementing token/request/tool-call budgets — `UsageLimits` owns them.
- A `StreamPaused` event on the log — the new signal is an exception, not a log event. (A
  `RunPaused` *could* be recorded on the log for observability later, but it is not a write
  the projections derive state from; YAGNI until a dashboard needs it.)
- The goal-loop variant assembly itself — only the `assembly=` seam lands here.
- Counting tool *handler* exceptions as failures until a real failure mode needs it.

## Resolved decisions

1. **`RunPaused` is a pure control-flow exception** — not recorded on the event log. Logging
   it could be noise; in the future an agent eval module can catch it (out of scope here).
2. **`max_retries` default = 3** — kept from the old harness.
3. **`UsageLimits` values come from `config.py`** — they're deployment config, not per-session.

## Open questions

1. Should `RunPaused` itself be recorded on the event log (a `RunPaused` event) for
   observability/replay, or stay a pure control-flow exception the REPL catches? (Lean: stay
   pure for now; add a log event only if a dashboard/projection needs it.)
2. `max_retries` default — old harness used 3; keep 3?
3. Where do `UsageLimits` values come from — `config.py` settings, or `Deps`? (Lean:
   `config.py`, since they're deployment config, not per-session.)
