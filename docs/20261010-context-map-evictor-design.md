# Priority-based Evictor for the Context Map

**Status:** Proposal
**Date:** 2026-10-10
**Reference:** PEEK, arXiv:2605.19932v1, §3.1–§3.2

## Summary

Add a priority-based Evictor stage to the context-map maintenance pipeline, between the Cartographer's edit-planning output and the deterministic projection application. The Evictor will enforce the configured token budget by scoring each active entry, sorting by ascending score, and evicting lowest-scored entries until the budget is satisfied — replacing the current greedy-first-fit approach (`_bounded_observations`) with a scoring model that reflects what PEEK calls "section-value hierarchy" and per-item utility.

This follows PEEK's three-module cache policy (arXiv:2605.19932v1, §3.2, Algorithm 1):

```text
Distiller → Cartographer → **Evictor** → Apply
```

The Cartographer design doc (`docs/20260820-context-map-cartographer-design.md`) explicitly deferred this component (§"Rejected alternatives", "Add accumulated utility scores and a new Evictor") until a separate design and evaluation could show benefit. This document makes that case.

## Existing implementation and boundary

### Current budget enforcement

`ContextMap._bounded_observations()` (`src/corvid_harness/context_map.py:569-577`) uses a **greedy first-fit** approach:

```python
def _bounded_observations(self) -> list[ContextObservation]:
    kept: list[ContextObservation] = []
    remaining = self.token_budget
    for observation in self._ordered_observations():
        cost = math.ceil(len(self._render_observation(observation)) / 4)
        if cost <= remaining:
            kept.append(observation)
            remaining -= cost
    return kept
```

Observations are pre-sorted by `_ordered_observations()` (`src/corvid_harness/context_map.py:579-583`) using `_KIND_PRIORITY` and key:

```python
_KIND_PRIORITY = {
    "dispute": 0,
    "schema": 1,
    "architecture": 2,
    "insight": 3,
    "boundary": 4,
    "entity": 5,
    "result": 6,
    "constant": 7,
}
```

Entries are iterated in this fixed priority order and admitted greedily — the first N entries that fit the budget survive. This means:

1. **No per-entry utility scoring.** All entries of the same kind are treated as equally valuable, regardless of accuracy, freshness, or relevance.
2. **No age-based tie-breaking.** Older entries are not distinguished from newer ones within the same kind.
3. **No cross-kind tradeoff.** An insightful but large entry cannot displace a stale but small schema entry; kind priority is absolute.
4. **No eviction records.** When an entry is dropped, that fact is not persisted or distinguishable from never having been added.

The same `_bounded_observations` logic runs on every project state change (`src/corvid_harness/context_map.py:356-358`), so the greedy bound is always re-applied after each `ContextMapDistilled` event.

### Current pipeline integration

The Cartographer prompt (`src/corvid_harness/context_map.py:547-567`) explicitly tells the model not to enforce the budget:

```
Do not enforce the final token budget; deterministic projection code does that.
```

The Evictor is not called from `refresh()` or `apply()`. The projection is installed directly from `_bounded_observations()` without a distinct Evictor stage.

### Evaluation infrastructure

The evaluation pipeline (`src/corvid_harness/evals/context_map_models.py`, `context_map_runner.py`) supports `pipeline: Literal["monolithic", "cartographer"]` selection and reports `observations`, `request_count`, `batch_count`, `deferred_eligible_events`, and `refresh_latency_seconds`. It does not currently report per-entry scores, eviction decisions, or budget utilization rates.

## Reference design: PEEK's Evictor

PEEK defines three eviction mechanisms operating together (arXiv:2605.19932v1, §3.2):

### 1. Per-item accumulated scores

Each entry carries a score accumulated by the Distiller across runs. The Distiller tags entries as `helpful`, `harmful`, `neutral`, or `stale` per run (`§3.2`). These tags feed a running score that reflects historical usefulness. (Note: PEEK's Distiller operates on execution trajectories, not Corvid Harness's event stream, but the tagging concept maps.)

### 2. Age-based tie-breaking

When two entries have the same score, the older entry is evicted first. Age is measured as insertion time or last-use time.

### 3. Section-value hierarchy (inverse priority)

Eviction follows a fixed section hierarchy — entries in lower-value sections are evicted before entries in higher-value sections:

| Section | Protection level |
|---|---|
| `Parsing Schema` | Evicted first (lowest value) |
| `Reusable Results` | Evicted second |
| `Domain Constants` | Evicted third |
| `Context Roadmap` | Protected until last |
| `Context Understanding` | Protected until last |

This inverse hierarchy is the ordering guarantee: no high-value section entry is evicted while any low-value section entry remains.

### 4. Hard token budget

The map has a fixed token budget `B`, configured once per context and constant across queries. The Evictor enforces `B` after every cache update by evicting items in ascending score order, with age-breaking ties, constrained by the section hierarchy.

### Key differences from Corvid Harness's approach

| Dimension | PEEK Evictor | Corvid Harness current (`_bounded_observations`) |
|---|---|---|
| **Item ordering** | Ascending by accumulated score, then age | Fixed kind priority, then key |
| **Budget enforcement** | Evict lowest-scored items until under budget | Greedy first-fit in priority order |
| **Score model** | Per-item running score from Distiller tags | None (all entries within a kind equal) |
| **Age component** | Older entries tie-broken first | No age tracking |
| **Eviction record** | Not specified (log-style) | Entries silently discarded |
| **Section hierarchy** | Explicit, with two protected tiers | Implicit via kind priority (all kinds ordered) |

## Decision

Adopt a two-component Evictor design that (a) adds per-entry utility scores fed by the Distiller's item tags, and (b) replaces the greedy first-fit `_bounded_observations()` with a sort-by-score-then-age, evict-lowest approach. The existing kind priority is retained as the section-value hierarchy (the inverse of `_KIND_PRIORITY`), acting as the **primary sort key** — no entry from a higher-priority kind may be evicted while any entry from a lower-priority kind remains.

```text
current observations + Distiller tags + accumulated scores
        |
        v
Evictor: compute scores, sort by (kind_priority, score, last_helpful_at), truncate to budget
        |
        v
bounded observations (replaces _bounded_observations)
```

### Score model

Each entry accumulates a running utility score `s ∈ [-1.0, 1.0]`, initialized to `0.0` on creation. After each refresh, the Distiller's tags for that entry update the score:

| Tag | Score delta | Rationale |
|---|---|---|
| `helpful` | +0.2 | Entry was useful in this run |
| `neutral` | +0.0 | No signal |
| `stale` | -0.3 | Entry is out of date |
| `harmful` | -0.5 | Entry actively misled |

Score is clamped to [-1.0, 1.0]. The initial 0.0 means "unproven" — neither rewarded nor penalized.

**Why these values?** They are initial calibration points derived from the PEEK tagging semantics: `helpful` confirms value, `harmful` is most informative (entry is worse than absent), `stale` is informative but less severe (entry is obsolete but not misleading). Neutral provides no signal. These should be tuned from evaluation measurement.

Score memory is **not persisted** in the event log in the first iteration. Scores live in memory on the `ContextMap` instance and are lost on restart. A replayed context map will re-initialize all scores to 0.0. Score persistence is deferred until evaluation shows that score memory across restarts materially improves map utility.

### Age

Each entry carries a `created_at` timestamp (set when the entry is first added to the active projection) and a `last_helpful_at` timestamp (updated when a `helpful` tag is received). Age-based tie-breaking uses `last_helpful_at` descending (most recently helpful survives).

### Section-value hierarchy

The existing `_KIND_PRIORITY` dictionary is reused as-is. The eviction invariant is:

> No entry of kind `K` shall be evicted while any entry of kind `L` exists where `_KIND_PRIORITY[K] < _KIND_PRIORITY[L]`.

In practice: the Evictor sorts entries by `(_KIND_PRIORITY[kind], score, last_helpful_at)` ascending, then keeps the top N that fit the budget.

This differs from the current `_bounded_observations` which sorts descending by priority and takes the first entries that fit. Under the new design, **lowest-scored entries within the lowest-priority kind** are removed first, which is the correct inverse of the value hierarchy.

### Relationship to Cartographer

The Cartographer plans edits without knowing the final budget outcome. The Evictor runs after edits are applied but before the event is published. This means:

1. Cartographer adds/removes entries.
2. Evictor re-scores all entries, sorts, and truncates to budget.
3. The final `ContextMapDistilled` event contains only entries that survived both stages.
4. The projection updates from the event as before.

The Cartographer prompt's existing instruction ("Do not enforce the final token budget") remains correct.

### Eviction event logging

When the Evictor drops an entry, a structured log line is emitted containing:

- `key` of the evicted entry
- `kind`
- `score` before eviction
- `last_helpful_at`
- `cost` (approximate tokens)
- `reason`: `low_score`, `budget_pressure`, or `kind_pressure` (lower-priority kind entries consumed the budget)

This supports evaluation and debugging without persisting eviction to the event log.

## Proposed contracts

### ScoreTracker

```python
@dataclass
class _ScoreEntry:
    score: float = 0.0
    created_at: float  # time.monotonic()
    last_helpful_at: float  # time.monotonic()

class _ScoreMap:
    """Per-key score and age tracking, not persisted."""
    _entries: dict[str, _ScoreEntry]

    def upsert(self, key: str) -> None: ...
    def apply_tag(self, key: str, tag: Literal["helpful", "neutral", "stale", "harmful"]) -> None: ...
    def remove(self, key: str) -> None: ...
    def get_score(self, key: str) -> float: ...
```

### EvictorResult

No new Pydantic model. The Evictor is a pure method on `ContextMap` that returns the bounded `list[ContextObservation]` — same signature as the current `_bounded_observations()`.

### Modified DistillerResult path

The Evictor receives `DistillerResult.tags` after the Cartographer runs. The tags are consumed by `_ScoreMap.apply_tag()` before the Evictor sorts and truncates. If no `DistillerResult` is available (e.g., a no-op refresh), scores are not updated and the Evictor uses the existing scores.

## Scoring policy details

### New entry initialization

When `ContextMap.apply()` processes a `ContextMapDistilled` event with a new observation key:

1. A `_ScoreEntry` is created with `score=0.0`, `created_at=now`, `last_helpful_at=now`.
2. This initializes the entry as "unproven" — it will not be preferentially retained or evicted relative to other 0.0-scored entries of the same kind.

### Tag application order

Tags from one `DistillerResult` are applied before the Evictor runs for that same batch. The sequence within one `refresh()` iteration is:

1. Distiller produces `tags`.
2. Cartographer produces `operations` (using the tags as context).
3. `validate_operations` + `translate_operations` produce observations.
4. **`_ScoreMap.apply_tag()` for each tag.**
5. **Evictor sorts and truncates.**
6. Observations are packaged into `ContextMapDistilled` and published.
7. `ContextMap.apply()` subscribes to the event and updates `_observations` + `_ScoreMap` (upsert new keys, remove deleted keys).

### Score decay (proportional)

Each refresh cycle, every score decays proportionally toward zero before tags are applied. This ensures that entries must be periodically reconfirmed to maintain their score — entries that no evidence speaks about gradually fade rather than persisting at their historical value forever.

```python
_DECAY_FACTOR = 0.05  # 5% per refresh cycle

def decay(self) -> None:
    for entry in self._entries.values():
        entry.score -= entry.score * _DECAY_FACTOR
```

**Why proportional decay?** Scale-invariant: a +0.2 entry decays at the same relative rate as a +1.0 entry. Asymptotically approaches zero from either direction but never crosses into the opposite sign — an entry that was helpful in the past remains above zero (unconfirmed, not harmful) and an entry that was harmful stays below zero until positive evidence outweighs it.

**Why 5%?** At 5% per refresh (4 batches = ~1 session), an entry with score +0.2 (one helpful tag) decays below a competitor at 0.0 after ~14 refreshes (~3.5 sessions). An entry with +0.8 (accumulated multiple helpful tags) decays to 0.0 after ~60 refreshes (~15 sessions). These feel like reasonable forgetting horizons: a mildly helpful entry fades after a few sessions of irrelevance; a deeply confirmed entry persists longer. Tune from evaluation.

**Interaction with kind protection:** Decay applies within each kind independently via the sort key `(kind_priority, score, last_helpful_at)`. A decaying entry of kind `schema` competes only against other `schema` entries until all `schema` entries are gone. Kind protection is unaffected by decay.

**Interaction with `last_helpful_at`:** When two entries of the same kind have both decayed to near-zero scores, `last_helpful_at` becomes the effective tie-breaker. More recently confirmed entries survive longer. This is correct — if two entries are both "unconfirmed" from decay, the one that was useful more recently should be preferred.

**Ordering within refresh cycle:**
1. Decay all scores (`_ScoreMap.decay()`)
2. Apply Distiller tags (`_ScoreMap.apply_tag()`)
3. Re-clamp to [-1.0, 1.0]
4. Sort and truncate (`_bounded_observations()`)

This ordering means a helpful tag (+0.2) applied to an entry that decayed from 0.8 to 0.76 produces 0.96 — the entry recovers quickly with reconfirmation. A harmful tag (-0.5) applied to a decayed negative entry pushes it further negative, compounding faster than decay alone can recover it. This is the correct asymmetry: harmful entries should be penalized aggressively, not gradually forgiven by decay.

**Replay:** On replay, `_ScoreMap` is empty and scores are 0.0. `decay()` on 0.0 scores is a no-op (0 - 0 × 0.05 = 0). No replay concern.

### Handling deleted entries

When a `DELETE` operation removes an entry, the corresponding `_ScoreEntry` is removed from `_ScoreMap`. If the same key reappears later (via `ADD`), it gets a fresh `_ScoreEntry` with score 0.0 — no memory of its prior life. This prevents a "rehabilitated" entry from being penalized by an old score.

## Rejected alternatives

### Keep greedy first-fit (no change)

Rejected. The current approach has no score model and cannot distinguish between a high-value and low-value entry within the same kind. A stale `schema` entry that was contradicted two runs ago has the same retention priority as a recently confirmed `schema` entry. The Evictor is an explicit, evaluable policy boundary rather than an artifact of sort order.

### Persist scores in the event log

Deferred. Adding a `ContextMapScored` event type or extending `ContextObservation` with a score field would require schema migration, replay compatibility analysis, and new projection logic. The first iteration keeps scores in memory. If evaluation shows that score loss on restart materially degrades map quality over long sessions, persistence can be added with a dedicated design.

### Per-entry age as a first-class score component

Deferred. PEEK uses age as a tie-breaker, not a primary score dimension. The initial implementation matches that: age only breaks ties between equal-scored entries of the same kind. A recency bonus or temporal-decay model can be added as a separate evaluation-driven change.

### LLM-assigned utility scores

Rejected. The Distiller already tags entries with a classifier-scale judgment (helpful/neutral/harmful/stale). Translating those to scalar deltas is a deterministic computation costing zero model calls. Asking the LLM to emit a numeric score would add fragility, cost, and variance without a demonstrated benefit over the tag-to-delta mapping.

### Separate Evictor model call

Rejected. The Evictor is purely deterministic (sort + truncate). It does not need its own LLM agent, prompt, or retry policy. This keeps the three-module pipeline at two model calls (Distiller + Cartographer) plus deterministic eviction.

### Cross-kind eviction without priority protection

Rejected for the first iteration. PEEK's section hierarchy protects high-value sections explicitly. Removing the kind-priority invariant would allow a very low-scored `dispute` entry to be evicted while a neutral-scored `constant` entry survives, which contradicts the semantic value ordering established in the original context-map design (`docs/superpowers/specs/2026-08-10-context-map-design.md:188-197`). Cross-kind score comparison is a plausible future relaxation if evaluation shows it improves outcomes, but the default protects the priority order.

## Risks and settled decisions

1. **Score volatility:** a single `harmful` tag (-0.5) can drop an entry to -0.5, while a single `helpful` tag (+0.2) raises it to only 0.2. This asymmetry is intentional — harmful entries are more informative and should be demoted aggressively. Reevaluate if evaluation shows stable entries being prematurely evicted due to a single outlier tag.

2. **Memory loss on restart:** scores are not persisted. A crash or restart resets all scores to 0.0. The map's content survives via event replay, but the scoring history is lost. This is acceptable for the first iteration because (a) scores converge to stable values over multiple tag applications, and (b) the kind-priority hierarchy provides a fallback ordering that does not depend on scores. Add persistence only if evaluation shows measurable degradation after restart.

3. **Tag frequency imbalance:** a frequently-refreshed entry accumulates more tag applications than a rarely-seen entry, which may drive its score toward ±1.0 faster. This is correct behavior — frequently-observed entries should converge quickly, rarely-seen entries should remain near neutral (0.0). If evaluation shows that fast convergence causes premature eviction of good-but-recently-unlucky entries, introduce a per-`refresh()` tag cap (one tag per entry per refresh, ignoring duplicates).

4. **Score boundary effects:** scores clamped to [-1.0, 1.0] mean an entry cannot be "more harmful" after a second harmful tag than after the first. The clamp is intentional — it limits the influence of any single kind of feedback. If evaluation shows that genuinely bad entries need faster removal, increase the harmful delta or add an eviction threshold (e.g., score < -0.8 triggers immediate eviction without budget consideration).

5. **Cartographer does not see scores.** The Cartographer prompt shows the current active map but not per-entry scores. This preserves the separation: the Cartographer plans content, the Evictor plans budget. If the Cartographer were score-aware, it might avoid emitting high-value candidates to save budget, which is not its responsibility.

6. **Evaluation must measure before and after.** The existing evaluation pipeline (`evals/datasets/context-map.yaml`) must be extended with cases that distinguish greedy-first-fit from score-based eviction. The defining scenario: two entries of the same kind, one stale (score -0.5) and one confirmed (score +0.2), competing for the last budget slot. The current greedy approach keeps whichever appears first in key order; the Evictor should keep the confirmed entry.

## Verification plan

### Unit and contract tests

Add tests in `tests/test_context_map.py` for:

- Score initialization: new entries start at 0.0.
- Tag application: each tag produces the correct delta, clamped to [-1.0, 1.0].
- Score accumulation: two helpful tags produce +0.4, not +0.2.
- Age tracking: `last_helpful_at` updates on helpful tag, not on other tags.
- Eviction ordering: entries sorted by `(kind_priority, score, last_helpful_at)`.
- Budget enforcement: entries beyond budget are removed from the returned list.
- Kind protection: no higher-priority entry evicted while lower-priority entries remain.
- Score tie-breaking: equal-scored entries of same kind, older `last_helpful_at` evicted first.
- DELETE cleanup: score entry removed when key is deleted.
- ADD re-entry: same key re-added gets fresh score (0.0).
- No-score fallback: when `_ScoreMap` is empty (e.g., fresh replay), kind-priority ordering dominates.
- Log output: evicted entries emit structured log with key, kind, score, reason.
- Integration with `ContextMap.apply()`: after a `ContextMapDistilled` event, `_ScoreMap` has the correct entries (new keys added, deleted keys removed).

### Evaluation extension

Add or extend context-map evaluation cases that distinguish:

- **`budget-pressure-score-based`** — two same-kind entries where one has a lower score due to prior stale tag; evaluate whether the higher-scored entry survives.
- **`kind-protection`** — a low-scored high-priority (dispute) entry outranks a neutral-scored low-priority (constant) entry even when scores would suggest otherwise.
- **`score-convergence`** — repeated helpful tags on one entry drive its score toward +1.0, making it survive budget pressure against a neutral-scored competitor.
- **`score-memory-reset`** — after simulated restart (fresh `_ScoreMap`), kind-priority ordering is restored without score influence.

The evaluation should report:
- Which entries survived budget pressure in each pipeline.
- Score values before and after eviction.
- Whether the kind-protection invariant held.

### Static and repository checks

```text
uv run pytest tests/test_context_map.py -q
uv run pytest -q
uv run ruff check .
uv run ty check src
```

## Implementation phases

1. **Add `_ScoreEntry` and `_ScoreMap`** — pure dataclass and dict-backed score tracker with `upsert`, `apply_tag`, `remove`, `get_score`. No `ContextMap` integration yet.
2. **Replace `_bounded_observations`** with score-aware eviction. Keep the method signature (`list[ContextObservation]`), change the internals to sort by `(kind_priority, score, last_helpful_at)`, then keep the top N that fit the budget. Fall back to current kind-priority-only sort when no score exists (fresh start).
3. **Wire `_ScoreMap.apply_tag` into `refresh()`** — after Cartographer output, before event publication, apply Distiller tags to update scores.
4. **Wire `_ScoreMap.upsert`/`remove` into `ContextMap.apply()`** — when an observation is added or deleted from the projection, update the score tracker.
5. **Add eviction logging** — structured log line per evicted entry with key, kind, score, reason.
6. **Extend evaluation** — add the distinguishing cases to the dataset, verify that the Evictor pipeline selects different entries than the greedy baseline.
7. **Measurement** — run the full evaluation suite against both the current greedy baseline and the new Evictor. Report score convergence, eviction rate, and whether the kind-protection invariant measurably improves map utility.

## Decision required

Approve or reject the two-component Evictor (score tracking + kind-protected eviction sort) as a replacement for the current greedy first-fit bounding. If approved, specify whether score persistence across restarts is required before merging, or whether in-memory scores (reset on restart) are acceptable for the first iteration.