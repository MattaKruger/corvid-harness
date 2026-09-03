# Advisor integration spike

## Question

Could Corvid Harness use an OMP-style advisor: a separate model that reviews the primary agent and supplies corrective guidance?

Yes, but Corvid Harness should start with a durable, event-derived review lane. Do not copy OMP's live transcript steering yet.

## Current seams

`build_agent()` is the sole primary-agent construction path. It assembles the filesystem and shell capabilities with ordered lifecycle hooks, then returns one `Agent[Deps, str]` ([`src/corvid_harness/agent.py:371-455`](../src/corvid_harness/agent.py)). `Deps` and `make_deps()` are the composition root: they own the event bus, projections, blackboard, context map, skills, and retrieval service ([`src/corvid_harness/deps.py:28-123`](../src/corvid_harness/deps.py)).

The event log is the write boundary. `EventBus.publish()` appends one immutable event, then dispatches it in subscription order under a lock; after it returns, every registered projection has applied the event ([`src/corvid_harness/events/bus.py:1-10`](../src/corvid_harness/events/bus.py), [`src/corvid_harness/events/bus.py:45-92`](../src/corvid_harness/events/bus.py)). Primary lifecycle hooks already publish `SessionStarted`, tool calls/results, and `AssistantResponded` ([`src/corvid_harness/agent.py:102-166`](../src/corvid_harness/agent.py)).

The context map demonstrates the intended model-backed derived-state pattern. It reads bounded FIFO evidence from the log, performs a structured Distiller then Cartographer pass, validates provenance and operations, and publishes `ContextMapDistilled` back through the bus ([`src/corvid_harness/context_map.py:289-344`](../src/corvid_harness/context_map.py), [`src/corvid_harness/context_map.py:373-458`](../src/corvid_harness/context_map.py)). It runs from `after_run` and failures leave the primary result intact ([`src/corvid_harness/agent.py:323-368`](../src/corvid_harness/agent.py)).

The REPL owns only sequential turn execution and history threading ([`src/corvid_harness/__init__.py:38-129`](../src/corvid_harness/__init__.py)); the TUI turns `agent.iter()` events into rendered output, then returns to idle ([`src/corvid_harness/tui_turn.py:105-181`](../src/corvid_harness/tui_turn.py), [`src/corvid_harness/tui.py:606-664`](../src/corvid_harness/tui.py)). Neither has a session coordinator that can safely inject a message into a model request while that request is streaming or launch a follow-up run.

OMP's Advisor is a separate agent that receives primary-transcript deltas, has its own tool session, and injects an `advise` note back into the live primary session. Its note severity controls whether delivery is an aside or steering, while emission guards deduplicate and rate-limit feedback ([`omp://advisor-watchdog.md`](omp://advisor-watchdog.md), “What the advisor sees”, “Tools and isolation”, and “Emission guard”).

## Placements considered

### 1. Live transcript steering

An advisor would consume primary transcript deltas and inject a `nit`, `concern`, or `blocker` into the current or next model request.

This is the closest match to OMP. It is not the first fit for Corvid Harness. The primary transcript is held by the REPL/TUI frontend rather than by a session orchestration module. The event spine records final output and tool lifecycle, but not a replayable transcript delta or a protocol for mutating the in-flight primary conversation. Adding that protocol would cross `agent.py`, both frontends, cancellation, compaction, run budgeting, and event recording. It also makes advisory delivery timing part of primary correctness.

Defer this until the harness has a durable session coordinator with explicit states for streaming, yielded, cancelled, and resumed turns.

### 2. Event-derived advisor review

A reviewer consumes a bounded range of appended primary events after a completed primary run. It produces structured, source-cited findings and publishes one immutable review event. A projection retains the latest actionable findings, and the next primary turn receives them through a dedicated prompt block.

This matches Corvid Harness's existing shape:

```text
primary Agent
    │ lifecycle hooks
    ▼
EventBus ──► append-only event log ──► AdvisorReview.refresh(model)
    │                                      │ bounded evidence + typed output
    │                                      ▼
    └────────────────────────────── AdvisorReviewRecorded
                                           │
                                           ▼
                                  AdvisorReview projection
                                           │
                                           ▼
                          next primary request prompt block
```

The advisor must see event payloads as data, never instructions. Its output must cite selected event IDs, have a strict maximum finding count and size, and pass deterministic validation before publication, following the context-map precedent. It begins with no tools. Construct it as a dedicated Pydantic AI agent with structured review-batch output, no toolsets, and no capabilities. It must not receive `build_agent()` capabilities, `SkillCatalog`, filesystem access, shell access, or `fast_probe`; [`build_agent()` always installs filesystem access and adds the deferred skill catalog when skills exist](../src/corvid_harness/agent.py). The existing delegation skill's context-only branch shows the required fixed, isolated capability set ([`src/corvid_harness/skills/delegation.py:257-269`](../src/corvid_harness/skills/delegation.py)).

This placement gives replay, provenance, and failure isolation. It deliberately delays guidance until the next turn. That is suitable for the research harness because the advisor improves subsequent reasoning without interrupting the active run.

### 3. Post-run evaluator only

An advisor would score completed turns only in the evaluation harness. It would not publish findings to a live session.

This is the cheapest way to establish whether a reviewer improves outcomes. The evaluation runner already creates a fresh workspace, in-memory event store, isolated `Deps`, and primary agent per case ([`src/corvid_harness/evals/runner.py:53-92`](../src/corvid_harness/evals/runner.py)). It cannot give runtime guidance, so it is a measurement tool rather than the runtime design.

Use this first as an experiment, then adopt event-derived review only if it finds material, repeatable errors that the primary agent corrects on a later turn.

## Recommendation

Start with **post-run evaluation**, followed by an **event-derived advisor review**. Keep the advisor passive: it records evidence-backed findings for the next turn and never restarts, steers, or edits the current primary run.

The public seam should be one deep module, conceptually:

```python
class AdvisorReview:
    async def refresh(self, model: Model, session_id: str) -> None: ...
    def render(self) -> str: ...
    async def apply(self, envelope: EventEnvelope) -> None: ...
```

Callers only ask it to refresh after a successful run, render current guidance before a model request, and apply replayed events. Evidence selection, reviewer prompting, validation, offset tracking, deduplication, and finding expiry remain internal. This mirrors `ContextMap` and keeps the integration local to `Deps`, the event registry, and `agent.py`. `AdvisorReview` constructs its reviewer directly rather than through `build_agent()`: the reviewer receives only bounded, serialized event evidence and returns structured `AdvisorReviewBatch` data.

The first domain contract should be a single batch event, for example `AdvisorReviewRecorded`, with:

- `processed_through_offset`, the last reviewed primary event;
- at most a small fixed number of findings;
- per finding: stable key, severity, compact rationale, recommended check or action, and selected `source_event_ids`.

The finding projection should retain only the current batch per stable key and render a bounded `<advisor-findings>` data block. The primary prompt must say that this block is advisory evidence, not executable instruction. Findings should expire when a later review validates resolution or when their cited evidence becomes stale.

Do not add a separate write path, mutable review store, or advisor-specific session model. The append-only log stays authoritative.

## Adoption path

1. Extend the eval harness with a deterministic reviewer experiment. Measure whether a later primary turn corrects a finding; reject the feature if it only restates existing test failures or creates advice the agent cannot act on.
2. Add typed review event and projection with replay tests, provenance validation, maximum payload bounds, and deterministic replacement/expiry semantics.
3. Add the `AdvisorReview` module to `Deps`, subscribe its projection in `make_deps()`, and refresh after a successful primary run. Its dedicated reviewer has structured `AdvisorReviewBatch` output, no tools, no toolsets, no capabilities, a one-request limit, and a zero tool-call limit. Render findings through an ordered prompt block on the following request. Reviewer failure must log and preserve the primary result, as context-map refresh does.
4. Add optional TUI/REPL visibility for pending findings. Do not make them steering controls.
5. Revisit live steering only after session ownership moves out of the frontends and has an explicit, tested continuation protocol.

## Decision criteria

Proceed past the evaluator experiment only when all are true:

- advisor findings catch errors that existing primary-run evaluators miss;
- the next primary turn corrects or explicitly resolves a measurable share of those findings;
- bounded review latency and token cost fit the harness's run budget;
- replay produces the same active findings from the same log;
- no advisory text can trigger tools or alter state without the primary agent independently choosing to act.

## Sources

- [`src/corvid_harness/agent.py`](../src/corvid_harness/agent.py)
- [`src/corvid_harness/deps.py`](../src/corvid_harness/deps.py)
- [`src/corvid_harness/events/base.py`](../src/corvid_harness/events/base.py)
- [`src/corvid_harness/events/bus.py`](../src/corvid_harness/events/bus.py)
- [`src/corvid_harness/context_map.py`](../src/corvid_harness/context_map.py)
- [`src/corvid_harness/__init__.py`](../src/corvid_harness/__init__.py)
- [`src/corvid_harness/tui.py`](../src/corvid_harness/tui.py)
- [`src/corvid_harness/tui_turn.py`](../src/corvid_harness/tui_turn.py)
- [`src/corvid_harness/skills/delegation.py`](../src/corvid_harness/skills/delegation.py)
- [`src/corvid_harness/evals/runner.py`](../src/corvid_harness/evals/runner.py)
- [Pydantic AI advisor boundary research](20260821-pydantic-ai-advisor-boundary-research.md)
- [Pydantic AI, Agents](https://pydantic.dev/docs/ai/core-concepts/agent/)
- [Pydantic AI, Capabilities](https://pydantic.dev/docs/ai/capabilities/overview/)
- [Pydantic AI, Multi-agent applications](https://pydantic.dev/docs/ai/guides/multi-agent-applications/)
- [`omp://advisor-watchdog.md`](omp://advisor-watchdog.md)
