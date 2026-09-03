# Workspace Context Map Design

**Status:** approved for planning

**Date:** 2026-08-10

**Scope:** Feature 3, first evidence-driven iteration

## Context

The rewrite proposal describes Feature 3 as a port of the old PEEK Distiller,
Cartographer, embedding, materializer, CopT, and configuration machinery. That
bundles several independent problems and preserves behavior that has not yet
proved necessary in `corvid-harness`.

This design narrows Feature 3 to one user-visible outcome: before a primary-agent
run, maintain a compact workspace-level orientation map from evidence already on
the append-only event spine and add the refreshed map to that same run as bounded
user-role context.

## Goals

- Maintain one context map per resolved workspace path.
- Derive the map from selected events on the existing `EventBus` and event store.
- Refresh at most one bounded batch immediately before each primary-agent run.
- Make successful Distiller output replayable without rerunning the model.
- Keep map updates deterministic after distillation.
- Fail open with the last good map without discarding pending evidence.
- Leave small calibration points that can be tuned from measured behavior.

## Non-goals

- Semantic or cross-corpus retrieval.
- Embeddings or CopT redundancy gates.
- A background materializer or poller.
- Direct filesystem or document ingestion.
- Behavioral parity with the old PEEK implementation.
- Per-kind decay, recency bonuses, section quotas, cycle counters, tags, or
  eviction records.
- A dedicated context-map SQL repository or schema migration.
- A second event hierarchy or event stream.

## Governing decisions

1. The context map belongs to a workspace, not a conversation.
2. The workspace key is `str(workspace.resolve())`. Moving the checkout starts a
   new map.
3. Initial evidence is a narrow allowlist from the existing event log.
4. Refresh is just-in-time before the next primary-agent run.
5. A failed refresh leaves evidence pending and never blocks the primary run.
6. Stable-key merge, explicit obsolescence, fixed priority, and one global budget
   replace the old Cartographer scoring pipeline.
7. Semantic deduplication is deferred until duplicate rates or Distiller costs
   demonstrate a need.

## Architecture

### Deep module

`corvid_harness.context_map.ContextMap` owns pending-event selection, Distiller
execution, deterministic projection, budgeting, and request-context rendering. Its
runtime interface stays small:

- `refresh(model, session_id)` asynchronously processes one pending batch;
- `render()` synchronously returns the current bounded context block.

The module accepts its dependencies rather than constructing persistence or the
primary model. Its internal functions may remain independently testable, but they
are not additional runtime interfaces.

`Deps` owns one `ContextMap`, constructed in `make_deps()` and subscribed to the
same `EventBus` as the other projections.

### Workspace-scoped event bus

`BaseEvent` gains `workspace_key: str = ""` so historical serialized events remain
deserializable. `EventBus` is constructed with the resolved workspace key and owns
the scoping invariant:

- publishing an unscoped event stamps it with the bus workspace key before append;
- publishing an event scoped to another workspace raises `ValueError`;
- replay dispatches only events whose workspace key matches the bus;
- historical unscoped events are not replayed because they cannot be attributed
  safely.

The event object remains immutable; stamping creates an updated copy before it is
appended. This keeps workspace identity centralized at the sole write path instead
of adding it at every producer.

### Run ordering

Capabilities execute in this order before a primary run:

1. Replay the workspace event log once.
2. Refresh the context map from pending eligible evidence using the resolved
   `RunContext.model`.
3. Publish the existing `SessionStarted` event.
4. Before each model request, replace the prior marked context-map injection and
   append the refreshed map as delimited user-role context on the current request.

The Distiller is a separate plain Pydantic AI agent. It does not receive the
primary agent's event or control-plane hooks, preventing recursive evidence and
pause behavior. It is named `context_map_distiller` for trace attribution and gets
its own framework-generated run ID. The primary run ID may be copied only into the
persisted event's `session_id` for correlation; it is never reused as the nested
agent's `run_id`.

## Event and model contracts

### Context observation

`ContextObservation` is a frozen Pydantic value stored inside the distilled event:

- `key`: a stable workspace-level slug matching
  `[a-z0-9][a-z0-9-]{0,79}`;
- `kind`: one of `dispute`, `schema`, `architecture`, `insight`, `boundary`,
  `entity`, `result`, `constant`, or `obsolete`;
- `summary`: a concise orientation fact of 1 to 800 characters;
- `source_event_ids`: a non-empty tuple of UUIDs from the selected evidence batch.

Collections on the persisted event are tuples, not lists: the event is frozen, and a
mutable list inside a frozen model leaves the payload editable after construction.

An `obsolete` observation removes the matching key. Its summary explains why the
fact is obsolete but is not rendered after removal.

### Distilled batch

The Distiller uses `DistilledBatch` as its structured output. Its `observations`
list contains at most 32 entries. Validation rejects:

- empty keys or summaries;
- duplicate keys within one batch;
- unknown source event IDs;
- empty source ID lists;
- summaries outside the 1-to-800-character bound.

One output-repair retry is allowed. Batch-local schema checks use Pydantic model
validation. Source-event membership uses a Pydantic AI `output_validator` with the
known event IDs in typed Distiller dependencies; it raises `ModelRetry` on an
unknown citation so the framework owns the single repair attempt. A valid empty
batch is distinct from a failed call.

### Persisted event

`ContextMapDistilled` extends the existing `BaseEvent` hierarchy and contains:

- `observations: tuple[ContextObservation, ...]`;
- `processed_through_offset: int`.

Publishing this single event atomically records the accepted model output and the
evidence high-water mark. Empty successful batches are published so their evidence
is not processed again. No generated map snapshot is stored.

## Evidence selection

The initial eligible types are:

- successful, non-empty `ToolReturned`;
- `StateAppended`;
- `FactSet`;
- `SummarySet`.

Prompts, assistant responses, tool arguments, failed tool results, `MemoryWritten`,
and context-map events are excluded. Excluding assistant responses prevents the map
from repeatedly summarizing its own model-produced conclusions.

`refresh()` reads after the projection's `processed_through_offset`, filters by the
allowlist, and selects at most 50 events or 20,000 rendered evidence characters,
whichever limit is reached first. It makes at most one Distiller call per primary
run. A backlog therefore drains over later turns without unbounded startup latency.

The Distiller receives the selected events, their event IDs, and the current map.
Its prompt asks only for new, corrected, or obsolete workspace-orientation facts.

## Deterministic projection

The projection stores active observations by stable key and applies every
`ContextMapDistilled` event in order:

1. Remove keys emitted as `obsolete`.
2. Replace an existing key with the latest active observation.
3. Insert new active keys.
4. Sort by fixed kind priority, then key for deterministic ties.
5. Keep entries that fit the global map budget and drop the rest from the projection.
6. Record `processed_through_offset` even when the batch is empty.

Initial priority order is:

1. dispute
2. schema
3. architecture
4. insight
5. boundary
6. entity
7. result
8. constant

The initial budget is 1,024 approximate tokens. The estimate is the rendered entry
length divided by four, rounded up. This avoids adding or relying directly on a
tokenizer dependency. Replace it with model-specific counting only if measurement
shows the approximation affects useful map retention.

Dropping is not a render-time filter. Applying an event replaces the projection's
observations with the bounded set, so an entry pushed past the budget is gone from
live state, not held back for later. Raising `context_map_token_budget` therefore does
not restore facts already dropped in this process — only a replay does, because the
event history still preserves every accepted observation and reconstructs the same
bounded projection deterministically under the new budget.

Omitted entries are not retained in a hidden overflow collection.

## Request injection

The map is model-derived from tool results and durable-state writes, which may
contain untrusted text. It must not be promoted into a system-prompt or instruction
part. `default_assembly()` contains only static, application-authored guidance that
labels context-map content as background data rather than instructions.

A `before_model_request` hook renders the current map as a compact,
priority-ordered bullet list containing kind, key, and summary, enclosed in
`<context-map>` delimiters. It attaches the block as a `UserPromptPart` with a
private `TextContent.metadata` marker. Before attaching the current snapshot, the
hook removes older parts carrying that marker by replacing message objects rather
than mutating history in place. Only the current request retains the injected
block, so snapshots do not accumulate across message history or model steps.

User-role placement lowers the map's authority but is not a hard prompt-injection
boundary. The map remains delimited, plain text, size-bounded, and explicitly
described by trusted guidance as data whose embedded instructions must be ignored.

Source event IDs remain persisted for audit but are not placed in model context. An
empty projection injects nothing; the trusted static guidance is sufficient without
an empty sentinel.

## Failure behavior

Timeouts, provider failures, invalid structured output, invalid source citations,
and exhausted output repair all have the same behavior:

- log the failure;
- publish no `ContextMapDistilled` event;
- leave the processed offset unchanged;
- continue the primary run with the last good map.

The same pending batch is retried on the next run. There is no cooldown, quarantine,
dead-letter queue, or context-map circuit breaker in this iteration. Add one only if
repeated failures create measurable latency or cost.

The Distiller run uses `retries={"output": 1, "tools": 0}`,
`UsageLimits(request_limit=2)`, and `model_settings={"timeout": 120}`. Its usage
is separate from the primary run's limits so a failed refresh cannot consume the
primary agent's remaining budget. The `result.usage` property is logged explicitly
instead.

## Configuration and observability

The only public setting is `context_map_token_budget`, defaulting to 1,024
approximate tokens. Kind priorities, batch limits, and the single output retry
remain constants until evidence justifies additional calibration.

Pass `RunContext.model` to the Distiller so runtime model selection and
`agent.override(model=...)` are honored. Do not capture the constructor model or add
a separate Distiller model override or feature flag in this iteration.

Use existing structured logging to record:

- pending and selected evidence counts;
- selected source-offset range;
- observations produced;
- resulting entry count and approximate token size;
- Distiller requests and token usage;
- refresh failure type.

No metrics subsystem is introduced.

## Implementation shape

The expected change is deliberately small:

- `events/base.py`: workspace field, observation value, and distilled event;
- `events/bus.py`: workspace stamping and replay filtering;
- new `context_map.py`: the complete deep module;
- `deps.py`: construction and subscription;
- `agent.py`: ordered pre-run refresh plus transient user-role injection hooks;
- `prompts/blocks.py`: static trusted context-map guidance only;
- `tests/test_context_map.py` plus focused updates to existing event and prompt tests.

No repository protocol is introduced because there is only one persistence path.
The event store already provides the required durable adapter.

## Verification

Regression coverage must prove:

- deterministic insert, replace, obsolete, priority ordering, and budget behavior;
- replay reconstructs the same map and processed offset;
- one workspace cannot publish or replay another workspace's events;
- `agent.override(model=FunctionModel(...))` is honored by the nested Distiller;
- a scripted `FunctionModel` refresh reaches the same primary run as one marked
  user-role context part, never a system-prompt part;
- repeated model requests and later conversation turns replace rather than
  accumulate context-map injections;
- a valid empty batch advances the processed offset;
- Distiller failure leaves evidence pending and serves the last good map;
- excluded event types never enter a Distiller batch.

Verification commands:

```bash
uv run pytest tests/test_context_map.py tests/test_events.py tests/test_prompts.py -q
uv run pytest -q
uv run ruff check .
```

No provider credentials or live model calls are required.

## Deferred evidence-driven upgrades

Add semantic deduplication only when logs show high duplicate-input rates or material
Distiller cost. Add a dedicated map repository only when event payload volume or replay
time becomes a demonstrated problem. Add decay, section budgets, or model-specific token
counting only when evaluation shows the simpler deterministic policy loses important
orientation facts.
