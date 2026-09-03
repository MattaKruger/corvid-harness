# Session coordinator design

## Decision

Introduce a process-local `SessionCoordinator` as the sole owner of cross-turn execution. It replaces frontend-owned message history, turn sequencing, post-run derived work, and completion state.

Use a plain Python module first. Preserve a narrow interface so a future `pydantic_graph` implementation can sit behind the same seam when the session lifecycle gains branches, resumable continuations, approval states, or concurrent background work.

The append-only event log remains authoritative for domain facts and projections. The coordinator keeps only process-local control state.

## Scope

The coordinator covers one process-local conversation session:

- retains primary-agent message history;
- serializes one active turn;
- accepts a frontend-selected model and cancellation token per turn;
- streams normalized turn events to the caller;
- runs context-map refresh after a successful primary turn, and advisor refresh once
  `AdvisorReview` exists (no advisor module is implemented today);
- waits for derived refresh before marking the turn complete;
- exposes explicit history compaction.

A named session does not restore full model-message history across processes. Existing durable blackboard state, event projections, and derived findings still resume through the event log and projections.

## Non-goals

- Durable transcript storage or cross-process transcript portability.
- Live advisor steering or primary-run transcript injection.
- Background derived work after the frontend returns to idle.
- Replacing the event log with graph state.
- Introducing `pydantic_graph` before its state-machine leverage is required.

## Component model

```mermaid
flowchart TB
    REPL[REPL adapter]
    TUI[TUI adapter]
    Coordinator[SessionCoordinator]
    Agent[Primary Agent\nAgent[Deps, str]]
    Bus[EventBus\nappend-only event log]
    State[SessionState and RunControl\nprojections]
    Map[ContextMap\nprojection and refresh]
    Advisor[AdvisorReview (planned)\nprojection and refresh]

    REPL -->|prompt, model| Coordinator
    TUI -->|prompt, model, cancellation| Coordinator
    Coordinator -->|primary run| Agent
    Agent -->|lifecycle events| Bus
    Bus --> State
    Bus -->|apply| Map
    Bus -->|apply| Advisor
    Coordinator -->|bounded evidence refresh| Map
    Coordinator -->|bounded evidence refresh| Advisor
    Map -->|ContextMapDistilled| Bus
    Advisor -->|AdvisorReviewRecorded| Bus
    Coordinator -->|SessionEvent stream| REPL
    Coordinator -->|SessionEvent stream| TUI
```

The frontends become rendering adapters. They do not own message history, invoke `Agent.run*()` directly, or trigger derived work.

## Event ownership

Use `EventBus` for durable domain facts. Its subscribers run in order under the publish lock, so subscriber work must remain short.

| Producer | Event or work | Rule |
|---|---|---|
| Primary agent hooks | `SessionStarted`, `ToolCalled`, `ToolReturned`, `AssistantResponded` | Keep current hooks and publication path. |
| Context-map projection | `ContextMap.apply(envelope)` | Cheap, deterministic subscriber. |
| Advisor projection *(planned)* | `AdvisorReview.apply(envelope)` | Cheap, deterministic subscriber. |
| `ContextMap.refresh()` | bounded evidence selection, model calls, `ContextMapDistilled` | Runs outside event dispatch. |
| `AdvisorReview.refresh()` *(planned)* | bounded evidence selection, reviewer call, `AdvisorReviewRecorded` | Runs outside event dispatch. Not implemented; the seam is the same call site as the context map. |
| `SessionCoordinator` | process-local sequencing and `SessionEvent`s | Publishes no generic control events. |

The coordinator invokes refresh methods after a successful primary result. Each derived module publishes its own validated event. This preserves provenance, replay, and projection locality.

## Turn flow

```mermaid
sequenceDiagram
    participant F as REPL or TUI
    participant C as SessionCoordinator
    participant A as Primary Agent
    participant B as EventBus
    participant M as ContextMap
    participant R as AdvisorReview (planned)

    F->>C: run_turn(prompt, model, cancellation)
    C->>A: run(prompt, history, deps, limits)
    A->>B: SessionStarted and tool lifecycle events
    B-->>M: apply(envelope)
    B-->>R: apply(envelope)
    A->>B: AssistantResponded through primary hook
    A-->>C: primary result and message history
    C->>M: refresh(model, session_id)
    M->>B: ContextMapDistilled
    B-->>M: apply(envelope)
    C->>R: refresh(model, session_id)
    R->>B: AdvisorReviewRecorded
    B-->>R: apply(envelope)
    C-->>F: TurnCompleted(history, output, usage)
```

A paused, exhausted, cancelled, or failed primary run skips derived refresh. The coordinator retains the last committed history. A derived-refresh failure is logged and does not discard the primary result.

## Coordinator interface

```python
class SessionCoordinator:
    async def run_turn(
        self,
        prompt: str,
        *,
        model: Model | None,
        cancellation_token: CancellationToken | None = None,
    ) -> AsyncIterator[SessionEvent]: ...

    async def compact(
        self,
        focus: str | None,
        *,
        model: Model | str | None = None,
    ) -> CompactionResult: ...

    @property
    def history(self) -> list[ModelMessage]: ...

    @property
    def limits(self) -> UsageLimits: ...
```

The frontend owns model selection, so both operations take the model per call. `compact()` falls back to the agent's own model and raises `RuntimeError("no active model")` when there is none — the string both frontends already render.

Construction receives the primary agent, `Deps`, a stable session ID, and configured usage limits. It sets the blackboard session and replays the event log once before the first turn. `EventBus.replay()` is already idempotent, so the coordinator keeps no replay flag of its own. `limits` is exposed because the TUI status line renders the configured total-token ceiling.

`SessionEvent` carries frontend-relevant facts only: prose and thinking deltas, tool calls and results, derived-refresh phase changes, completion, pause, exhaustion, cancellation, and model failure. It is a transient stream. EventBus events remain the replayable record.

## Frontend adapters

### REPL

`run_repl()` creates one coordinator and consumes its event stream through a synchronous bridge (`asyncio.run` per turn). It prints the completed output, pauses, exhaustion notices, and status, and delegates `/compact` to `SessionCoordinator.compact()`. It builds the `UsageLimits` itself so the module-level `usage_limits` stays the one substitutable seam, and it reads status from `deps.state` rather than subscribing a second `SessionState`.

### TUI

`CorvidHarnessTUI` creates one coordinator and consumes the same event stream. The model selector passes a per-turn `Model | None`; the cancellation button cancels the active token. `TurnRunner`, `self.history`, `self._limits`, the blackboard session id, and direct `agent.iter()` ownership all left the TUI. The status line's busy label dropped "refreshing context" from the waiting-for-model phase, which now has its own `DerivedRefreshStarted` event, and a `DerivedRefreshFailed` is rendered rather than only logged.

## State model

```mermaid
stateDiagram-v2
    [*] --> Ready
    Ready --> Running: submit prompt
    Running --> Refreshing: primary completed
    Refreshing --> Ready: derived refresh completed or degraded
    Running --> Paused: RunPaused
    Running --> Exhausted: UsageLimitExceeded
    Running --> Cancelled: cancellation token
    Running --> Failed: model failure
    Paused --> Ready: next prompt
    Exhausted --> Ready: next prompt
    Cancelled --> Ready: next prompt
    Failed --> Ready: next prompt
```

The plain coordinator implements these transitions directly. A future graph implementation may encode this state model without changing the coordinator interface.

## Migration status

Implemented (`src/corvid_harness/session.py`):

1. Event replay moved off the primary agent's lifecycle hooks. `_event_replay_hooks()` is gone; the coordinator awaits `EventBus.replay()` before each operation, and the bus's own latch makes it a no-op after the first.
2. Post-run context-map refresh moved to the coordinator. `_context_map_hooks()` became `_context_map_injection_hooks()` and holds only `before_model_request` injection. Refresh runs after the `agent.iter()` context exits, so every `after_run` hook has published first and `ContextMapDistilled` always follows the `AssistantResponded` it was distilled from.
3. Primary lifecycle publication and tool enforcement stayed in `build_agent()`.
4. REPL and TUI migrated together. `SessionCoordinator` is the single caller of primary agent runs; `tui_turn.py` is deleted and its node traversal lives in `session.py`. Both frontends stream, so a model reaching a primary request must support streamed requests.

Remaining:

5. Add `AdvisorReview.refresh()` beside context-map refresh once its event and projection exist. No advisor module is implemented yet; the call site is the same block that runs the context-map refresh.

## Verification

- Coordinator tests prove one successful turn commits history only after derived refresh completes.
- Pause, exhaustion, cancellation, and model-failure tests prove derived refresh is skipped and committed history remains unchanged.
- Context-map and advisor tests prove refresh runs outside `EventBus` subscriber dispatch and publish only validated derived events.
- REPL and TUI adapter tests prove each renders the same `SessionEvent` outcomes without owning history.
- Event-replay tests prove projections rebuild from the log independently of coordinator process-local state.

## Sources

- [`src/corvid_harness/agent.py`](../src/corvid_harness/agent.py)
- [`src/corvid_harness/deps.py`](../src/corvid_harness/deps.py)
- [`src/corvid_harness/events/bus.py`](../src/corvid_harness/events/bus.py)
- [`src/corvid_harness/context_map.py`](../src/corvid_harness/context_map.py)
- [`src/corvid_harness/__init__.py`](../src/corvid_harness/__init__.py)
- [`src/corvid_harness/tui.py`](../src/corvid_harness/tui.py)
- [`src/corvid_harness/session.py`](../src/corvid_harness/session.py)
- [`docs/20260821-advisor-integration-spike.md`](20260821-advisor-integration-spike.md)
- [`docs/20260821-pydantic-ai-advisor-boundary-research.md`](20260821-pydantic-ai-advisor-boundary-research.md)
- [Pydantic AI programmatic hand-off](https://pydantic.dev/docs/ai/guides/multi-agent-applications/#programmatic-agent-hand-off)
- [Pydantic Graphs](https://pydantic.dev/docs/ai/graph/graph/)
