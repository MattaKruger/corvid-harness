# Context-map Cartographer

**Status:** Proposal
**Date:** 2026-08-20
**Reference:** PEEK, arXiv:2605.19932v1

## Summary

Add a distinct Cartographer stage to the workspace context-map maintenance pipeline. The
Distiller will diagnose the evidence and propose transferable context knowledge; the
Cartographer will translate that diagnosis into explicit keyed `ADD`, `REPLACE`, and `DELETE`
operations; deterministic application will validate and apply those operations; and the
existing bounded projection will remain the final budget authority.

This follows PEEK's separation of diagnosis from edit planning. PEEK reports that its
monolithic update variant trails the separated Distiller/Cartographer pipeline in its OOLONG
ablation, while the paper's Cartographer is specifically responsible for deduplication and
minimal structured edits (arXiv:2605.19932v1, §3.2 and §4.5).

This document is a design proposal only. It does not authorize implementation.

## Existing implementation and boundary

`ContextMap` currently creates one nested PydanticAI agent that returns final
`ContextObservation` values (`src/corvid_harness/context_map.py:70-105`). The same call therefore
both interprets evidence and decides how the current map changes.

`refresh()` reads workspace-scoped events after `processed_through_offset`, selects eligible
`ToolReturned`, `StateAppended`, `FactSet`, and `SummarySet` evidence, invokes the nested agent,
and publishes a `ContextMapDistilled` event (`src/corvid_harness/context_map.py:144-193`). The
current evidence selection is FIFO and bounded at 50 events or 20,000 characters
(`src/corvid_harness/context_map.py:37-39,217-243`).

The projection already has stable-key replacement and deletion semantics:

- A normal observation replaces the entry with the same key.
- An observation with `kind="obsolete"` removes the key.
- The projection reapplies the token budget after each distilled event
  (`src/corvid_harness/context_map.py:117-130`).

Rendering is deterministic: observations are ordered by `_KIND_PRIORITY` and key, then greedily
kept within the configured token budget (`src/corvid_harness/context_map.py:261-281`). The default
budget is 1,024 tokens (`src/corvid_harness/config.py:63`; construction in
`src/corvid_harness/deps.py:99`).

The runtime refreshes before a run and injects the last good map as transient user content. A
refresh failure is deliberately fail-open: the primary run continues with the previous map
(`src/corvid_harness/agent.py:322-351`). The event bus remains the source of truth and projections
must be wired through the single composition root (`CLAUDE.md:71-100`).

## Reference design: PEEK

PEEK treats a context map as a small, prompt-resident cache of reusable orientation knowledge,
not as a transcript or answer store. Its update policy has three separable modules
(arXiv:2605.19932v1, §3.1-§3.2):

1. **Distiller:** analyzes an execution trajectory and current map; returns a diagnosis, tags
   for current items (`helpful`, `harmful`, `neutral`, `stale`), and transferable cache
   candidates.
2. **Cartographer:** deduplicates candidates against the current map and emits a minimal set
   of keyed `ADD`, `DELETE`, or `REPLACE` edits.
3. **Evictor:** enforces a fixed token budget using priority-based eviction, protecting the
   highest-value map sections until lower-value entries are removed.

PEEK's Distiller examines a trajectory because orientation knowledge is distinct from
question-specific work. Corvid Harness's available evidence is the event stream rather than a
single RLM trajectory, but the separation still applies: evidence interpretation and map edit
planning are different model responsibilities.

This is a lifecycle adaptation rather than a direct implementation of PEEK's online loop.
PEEK updates after an agent task completes, while Corvid Harness currently refreshes before the
primary run (`src/corvid_harness/agent.py:322-331`). The first implementation keeps that
pre-run hook: evidence produced by run N is incorporated for run N+1. A post-run refresh is
out of scope because it would require new lifecycle handling for failed, paused, and
interrupted runs.

The PEEK Cartographer prompt also requires that entries remain compact, transferable across
future questions, and structurally identifiable. It prefers replacement over duplicate adds
and returns an empty edit set when no new shared understanding is worth retaining
(arXiv:2605.19932v1, Appendix E.3-E.4).

## Decision

Adopt a two-stage LLM pipeline, followed by deterministic operation validation and application.

```text
eligible event evidence
        |
        v
Distiller: diagnosis + item tags + candidates
        |
        v
Cartographer: ADD / REPLACE / DELETE operations
        |
        v
validated deterministic application
        |
        v
bounded ContextMapDistilled event and projection
```

The Cartographer is a planning boundary, not a second mutable projection. It must not mutate
`ContextMap._observations` directly. Only the event bus publication and normal projection
application may change durable or projected state.

The first implementation should preserve the existing `ContextMapDistilled` replay contract:
its `observations` field remains the final accepted delta, and the projection remains backward
compatible with existing events. Persisting raw Cartographer operations is deferred unless
operation-level auditability becomes a requirement.

## Proposed contracts

The Distiller output should represent diagnosis rather than final edits. The exact model names
are implementation details, but the contract should contain:

```text
DistillerResult
  diagnosis: bounded explanation
  tags: existing key -> helpful | harmful | neutral | stale, with source event IDs for harmful/stale
  candidates: bounded transferable observations

Candidates should use the existing observation vocabulary and source-event provenance. They
must preserve exact domain constants where relevant, while excluding task-specific answers,
raw dumps, advisory rules, and verbose excerpts. This is the PEEK cache-understanding
criterion (arXiv:2605.19932v1, Appendix E.3-E.4).

Harmful and stale tags must cite selected evidence. This gives the Cartographer the provenance
required for a `DELETE`; tags without evidence cannot justify removing an active map entry.

Candidates do not own stable identity. The Cartographer compares them with the current map,
preserves an existing key for a replacement or semantic duplicate, and generates a valid
stable key only for genuinely new knowledge. This assigns deduplication and identity
preservation to the stage PEEK assigns responsibility for local map edits.

The Cartographer output should contain a bounded list of operations:

```text
MapOperation
  type: ADD | REPLACE | DELETE
  key: stable observation key
  observation: ContextObservation for ADD or REPLACE
```

Contract rules:

- `ADD` requires an observation and targets a previously absent key.
- `REPLACE` requires an observation and preserves the target key.
- `DELETE` requires selected-evidence source IDs from the relevant harmful or stale tag and
  targets an existing key.
- Observations retain the existing key, kind, summary, and source-event validation rules
  (`src/corvid_harness/events/base.py:210-228`).
- The Cartographer may not cite source event IDs outside the selected evidence batch. The
  existing distiller source validator establishes the pattern (`src/corvid_harness/context_map.py:107-115`).
- Operation count and candidate length must be bounded before application.
- The Cartographer should emit the minimal edit set and prefer `REPLACE` over `DELETE` plus
  `ADD` when identity is unchanged.

The application layer should normalize one final operation per key. Duplicate or contradictory
operations for a key must be rejected or deterministically normalized before publication; the
choice should be explicit in the implementation and covered by tests.

## Edit application and event semantics

Introduce a pure application boundary, conceptually:

```text
apply_operations(current_observations, operations) -> accepted observations
```

It should:

1. Validate operation shape and keys.
2. Validate existence rules for `ADD`, `REPLACE`, and `DELETE`.
3. Validate source IDs against the selected evidence IDs.
4. Reject duplicate or contradictory operations unless the normalization policy permits them.
5. Apply accepted edits to a candidate map, not the live projection.
6. Apply the existing token-budget bound.
7. Publish one `ContextMapDistilled` event containing the accepted observation delta.

The processed offset must advance only after the complete Distiller → Cartographer →
validation → publication sequence succeeds. If either model call or validation fails, no
partial event is published and the old map remains usable. This preserves the current
fail-open runtime behavior (`src/corvid_harness/agent.py:326-331`) without silently losing
unprocessed evidence.

For compatibility, deletion can initially be translated into the existing
`ContextObservation(kind="obsolete")` representation. The Cartographer's `DELETE` operation
therefore becomes an explicit planning concept while replay continues to use the existing
projection contract. A later event-schema change can persist operations directly if audit
requirements justify it.

## Eviction and budget policy

The Cartographer may receive the configured budget and current usage as context, but it is not
the final budget authority. The existing deterministic bounding logic remains authoritative
(`src/corvid_harness/context_map.py:261-269`).

The first version should not introduce PEEK's accumulated per-item score model. Corvid Harness has no
current score persistence, recency field, or map-item age model, and adding those would expand
the change beyond a Cartographer. Continue to order by the existing kind priority and key
(`src/corvid_harness/context_map.py:27-36,271-275`).

A future Evictor could add per-item utility scores and age-based tie-breaking, but that is a
separate design decision. The PEEK result supports separating edit planning from eviction; it
does not require importing its scoring machinery into this implementation.

## Refresh and cost control

Each evidence batch would require two structured model stages instead of one. The current
nested distiller uses `UsageLimits(request_limit=2)` (`src/corvid_harness/context_map.py:164-170`).
The implementation must define whether that limit is:

- two requests per stage,
- two requests total per batch, or
- a refresh-wide budget shared across all FIFO batches.

Adopt a hard refresh-wide limit of four evidence batches. Each completed batch uses one
Distiller call and one Cartographer call. The per-agent output retry policy may retry either
stage once, so the maximum is sixteen nested model requests when every stage exhausts its retry
allowance. The limit applies across the whole `refresh()` call, not independently to each stage.

When the limit is reached, successfully published batches remain processed, remaining evidence
stays pending, and `refresh()` returns without skipping evidence. A later refresh resumes from the
next pending offset. A failure in the current batch publishes no partial event and leaves that
batch's evidence pending; previously published batches remain processed.

This supersedes the unbounded full-backlog drain described in
`docs/20260820-context-map-fifo-evidence-cap-followup.md:22-34`. FIFO selection and the per-batch
evidence caps remain unchanged; only the number of batches processed by one refresh is bounded.

The initial implementation should make no change to the primary run's usage limits. Cartographer
maintenance remains a nested refresh concern and must not block the primary request except for
the existing pre-run refresh latency.

### Amendment 2026-08-21: refresh runs after the run, not before it

The pre-run refresh latency this section allowed turned out to dominate the first response of
every process. Measured on the durable log: replaying 4,606 events costs 0.09s and wiring
`make_deps` costs 0.26s, while one evidence batch costs a median of 4s, a p90 of 20s and a
worst observed 137s over 337 logged batches (`corvid-harness/logs/corvid-harness.log`). Because
`processed_through_offset` survives a restart, a resuming process drained up to four of those
batches before its first token, so the first response paid for the previous session's evidence.

`_context_map_hooks` now attaches `refresh` as `after_run` (`src/corvid_harness/agent.py`).
Evidence is selected from the same offsets in the same FIFO order and the same events are
published, so the map any later turn reads is unchanged. Two consequences are accepted:

- The first turn of a process reads the map as replayed from the log, without draining pending
  evidence first. Its own evidence reaches the map on the following turn.
- A run that raises (`RunPaused`, `UsageLimitExceeded`) never reaches `after_run`, so its
  evidence stays pending until the next completed turn distils it.

A dedicated cheap deployment for the two stages was measured and rejected: on the same evidence
the `azure-deepseek` deployment (DeepSeek-V4-Flash) took 46.1s against 10.1s for the primary
`gpt-5.6-luna` deployment. `openai_reasoning_effort: "none"` on the two stage agents measured
7.9s with no visible quality loss, and remains an open option; `"low"` and `"minimal"` are
rejected by the deployment because structured output uses function tools on
`/v1/chat/completions`.

## Rejected alternatives

### Deterministic Cartographer only

Rejected as the primary design. Python rules can map an exact existing key to `REPLACE` and an
obsolete tag to `DELETE`, but they cannot reliably deduplicate semantically equivalent
candidates, consolidate related orientation facts, or select the best compact rewrite. Those
are the responsibilities PEEK assigns to the Cartographer.

The deterministic application layer is retained; only edit planning is model-assisted.

### Keep the monolithic distiller

Rejected for this proposal. It is the current design and provides no explicit boundary between
what was learned and how the map is edited. PEEK's ablation reports a lower-performing
monolithic update than its separated pipeline (arXiv:2605.19932v1, §4.5). That result is
external evidence, not a guarantee for Corvid Harness, so implementation must include a local
regression/evaluation path.

### Persist a new operation event immediately

Deferred. A new event type would improve edit-level auditability but would expand replay,
schema, fixtures, and migration surface. Final accepted observations plus existing source IDs
are sufficient to preserve current behavior for the first iteration.

### Add accumulated utility scores and a new Evictor

Deferred. The current map has deterministic kind-priority bounding but no score lifecycle. A
score model should be introduced only with a separate design and evaluation showing that its
additional state improves map utility enough to justify complexity.

### Replace FIFO evidence selection

Rejected. The recent FIFO cap follow-up deliberately chose full backlog draining rather than
skipping evidence or introducing a selection heuristic
(`docs/20260820-context-map-fifo-evidence-cap-followup.md:43-53`). A Cartographer does not
require changing that decision.

## Risks and settled decisions

1. **Quality versus cost:** a second model call may improve edits but increase refresh latency,
   token use, and provider failure probability. Local evaluation must measure this tradeoff.
2. **Candidate identity:** candidates are unkeyed; the Cartographer preserves existing keys for
   replacements and semantic duplicates and creates readable keys only for genuinely new items.
3. **Operation normalization:** duplicate or contradictory same-key operations are rejected rather
   than reduced by an implicit last-wins policy.
4. **Empty updates:** a successful no-op publishes an empty `ContextMapDistilled` event and
   advances the processed offset. Failures leave the current batch pending.
5. **Audit depth:** final accepted observations and existing source IDs remain sufficient for the
   first iteration; exact model operations are not persisted.
6. **Backlog budget:** one refresh processes at most four FIFO evidence batches. Remaining evidence
   stays pending and is never skipped. This supersedes the unbounded drain described in
   `docs/20260820-context-map-fifo-evidence-cap-followup.md:22-34`.
7. **Map semantics:** the Cartographer receives the active bounded projection and must preserve the
   context map as transferable workspace orientation knowledge, not a conversation summarizer or
   answer cache.
8. **PEEK fidelity:** Corvid Harness adopts the Distiller–Cartographer separation and orientation-cache
   semantics, but retains event evidence, pre-run timing, and deterministic kind-priority bounding
   instead of PEEK's trajectory loop and utility-scored Evictor.

## Verification plan

Before implementation is considered complete:

### Unit and contract tests

Add focused tests in `tests/test_context_map.py` for:

- Distiller output being passed to the Cartographer.
- Valid `ADD`, `REPLACE`, and `DELETE` operations.
- Rejection of malformed operations and invalid keys.
- Rejection of source IDs outside the selected evidence.
- `REPLACE` preserving stable identity.
- `DELETE` translating to the existing obsolete projection behavior.
- Duplicate and contradictory operation normalization.
- Empty Cartographer output producing a valid no-op outcome.
- No event or offset advancement after Distiller, Cartographer, or validation failure.
- Replay reconstructing the same map from the published event.
- Final rendering remaining within the configured token budget.
- FIFO multi-batch refresh completing the two-stage pipeline for every batch.

Use `FunctionModel`, not `TestModel`, for model-controlled tests, and assert the published
ordered event sequence because event publication is the event-sourced contract
(`CLAUDE.md:167-187`).

### Static and repository checks

Run:

```text
uv run pytest tests/test_context_map.py -q
uv run pytest -q
uv run ruff check .
uv run ty check src
```

### Evaluation

Add or extend context-map evaluation cases that distinguish:

- monolithic final-observation updates,
- Distiller plus Cartographer updates,
- duplicate candidate handling,
- correction/obsolete handling,
- budget pressure and priority retention,
- refresh cost and number of nested requests.

The local result should report map quality, stale-fact retirement, duplicate rate, rendered
budget, refresh requests, and primary-run continuity. PEEK's reported ablation is a motivation
for this comparison, not a substitute for a Corvid Harness measurement
(arXiv:2605.19932v1, §4.5).

## Implementation phases

1. Add the Distiller intermediate result model and revise its prompt from final edits to
   diagnosis, tags, and candidates.
2. Add the Cartographer structured output model and prompt using the current map, Distiller
   result, and budget.
3. Add pure operation validation, normalization, and application.
4. Translate accepted operations into the existing `ContextMapDistilled` event contract.
5. Integrate the two-stage calls into FIFO refresh with an explicit nested request budget.
6. Add focused tests and evaluation cases.
7. Measure against the current monolithic baseline before deciding whether to retain the
   additional provider cost.

## Decision required

Approve or reject the two-stage LLM Distiller → Cartographer pipeline, with deterministic
operation application and the existing event/replay contract retained for the first
implementation. Approval should also specify the refresh-wide nested request/cost budget and
whether no-op batches advance `processed_through_offset`.
