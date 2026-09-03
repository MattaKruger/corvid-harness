# Priority-based Evictor — Implementation Spec

**Status:** Implementation plan
**Date:** 2026-10-10
**Spec:** `docs/20261010-context-map-evictor-design.md`
**Reference:** PEEK Evictor (arXiv:2605.19932v1, §3.2, §4.5)

## Goal

Replace the deterministic greedy-first-fit bounding in `ContextMap._bounded_observations()` with a priority-based Evictor that scores each entry from Distiller tags, sorts entries by `(kind_priority, score, last_helpful_at)`, and keeps the top N entries within the configured token budget.

The Evictor is a pure Python module, not a model stage. It sits between the Cartographer output and event publication, consumes the Distiller tags already produced by the refresh pipeline, and requires zero additional LLM calls.

## Design constraints

- **No new event types.** The Evictor is not persisted. Scores live in memory and reset on restart. `ContextMapDistilled` and `ContextObservation` remain unchanged.
- **No new model calls.** The Evictor is deterministic. Tags are already produced by the Distiller; the Evictor consumes them as a side signal before the token budget is enforced.
- **Kind priority is the primary sort key.** No higher-priority entry (lower `_KIND_PRIORITY` value) may be evicted while any lower-priority entry remains. This is the PEEK section-value hierarchy inverted: higher-value sections (dispute, schema) are protected over lower-value ones (result, constant).
- **Score is the secondary sort key.** Within the same kind, entries sort by ascending score (lowest evicted first).
- **Age is the tertiary sort key.** Equal-scored entries of the same kind: tie-break by `last_helpful_at` ascending (least recently helpful evicted first). Unknown keys (default `0.0`) sort before entries with real timestamps, so they are evicted first — the conservative choice.
- **Replay produces identical content but no scores.** After a full replay from events, all entries have score `0.0` (unproven). The Evictor falls back to kind-only ordering. This is correct — scores are accumulated experience, not durable map content.
- **No Evictor model stage.** The existing Cartographer prompt's instruction "Do not enforce the final token budget; deterministic projection code does that" remains correct and unchanged.

## File map

| File | Responsibility |
| --- | --- |
| `src/corvid_harness/context_map.py` | Add `_ScoreEntry`, `_ScoreMap`, modify `_bounded_observations()`, add score-tracker lifecycle hooks in `apply()` and `refresh()`. |
| `tests/test_context_map.py` | Contract tests for score tracking, tag application, eviction ordering, kind protection, age tie-breaking, score reset on replay, and budget enforcement. |
| `evals/datasets/context-map.yaml` | Add budget-pressure-score-based case that distinguishes greedy from score-based eviction. |
| `docs/20261010-context-map-evictor-design.md` | Design document (written). |

No changes to: `events/`, `evals/context_map_models.py`, `evals/context_map_runner.py`, `config.py`, `agent.py`, `deps.py`.

## Contracts: _ScoreEntry and _ScoreMap

Add these private types to `src/corvid_harness/context_map.py`. No public exports.

```python
import time
from dataclasses import dataclass, field

_TAG_SCORE_DELTA: dict[str, float] = {
    "helpful": 0.2,
    "neutral": 0.0,
    "stale": -0.3,
    "harmful": -0.5,
}
_DECAY_FACTOR = 0.05  # proportional decay per refresh cycle; 0.0 disables
_MIN_SCORE = -1.0
_MAX_SCORE = 1.0


@dataclass
class _ScoreEntry:
    """One active map entry's accumulated utility score and age metadata."""
    score: float = 0.0
    created_at: float = field(default_factory=time.monotonic)
    last_helpful_at: float = field(default_factory=time.monotonic)


class _ScoreMap:
    """Per-key score tracking; not persisted across restarts."""

    def __init__(self) -> None:
        self._entries: dict[str, _ScoreEntry] = {}

    def upsert(self, key: str) -> None:
        """Add or reinitialize a key's score entry."""
        self._entries[key] = _ScoreEntry()

    def decay(self) -> None:
        """Regress all scores toward zero by a fixed fraction per refresh cycle.
        
        Called once per refresh before tag application. An entry that was helpful
        in the past but is no longer relevant gradually fades to neutral (0.0)
        rather than persisting at its historical value forever.
        """
        if _DECAY_FACTOR <= 0:
            return
        for entry in self._entries.values():
            entry.score -= entry.score * _DECAY_FACTOR

    def apply_tag(self, key: str, status: str) -> None:
        """Update score from a Distiller tag; no-op if key is unknown."""
        entry = self._entries.get(key)
        if entry is None:
            return
        delta = _TAG_SCORE_DELTA.get(status, 0.0)
        entry.score = max(_MIN_SCORE, min(_MAX_SCORE, entry.score + delta))
        if status == "helpful":
            entry.last_helpful_at = time.monotonic()

    def remove(self, key: str) -> None:
        """Delete a key's score entry when the observation is removed."""
        self._entries.pop(key, None)

    def get_score(self, key: str, default: float = 0.0) -> float:
        """Return accumulated score or default for unknown/unscored keys."""
        entry = self._entries.get(key)
        return entry.score if entry is not None else default

    def get_last_helpful_at(self, key: str, default: float = 0.0) -> float:
        """Return last_helpful_at or default for unknown keys."""
        entry = self._entries.get(key)
        return entry.last_helpful_at if entry is not None else default

    def clear(self) -> None:
        """Reset all scores; used on replay."""
        self._entries.clear()
```

### Design notes

- `created_at` and `last_helpful_at` use `time.monotonic()` — relative, not absolute time. This is correct for ordering within a single process lifetime. Do not use `time.time()` or `datetime.utcnow()`; monotonic time is immune to clock adjustments and sufficient for relative age ordering.
- `DEFAULT_LAST_HELPFUL_AT = 0.0` ensures that unknown-key entries sort before any entry with a real timestamp. When scores are equal, the unknown entry is evicted first, which is the conservative choice — prefer entries whose age is known.
- `apply_tag` silently ignores unknown keys. This avoids a defensive `if key not in ...` raise in the hot path. Tags for keys that were deleted between Distiller output and Evictor execution are harmless no-ops.

## Modified: `_bounded_observations()`

Replace the current greedy-first-fit sort with a score-aware sort that respects the kind-protection invariant.

```python
def _bounded_observations(self) -> list[ContextObservation]:
    """Sort entries by (kind_priority, score, last_helpful_at) ascending,
    then keep the top N that fit the budget.
    
    Kind priority is the primary key: no entry from a higher-priority kind
    (lower numeric value) is evicted while any lower-priority entry remains.
    Within the same kind, entries with lower accumulated score are evicted
    first. Equal-scored entries break ties by last_helpful_at ascending
    (least recently helpful evicted first). Unknown keys (default 0.0) sort
    before all entries with real timestamps, so they are evicted first,
    which is the conservative choice.
    
    This replaces the former greedy first-fit approach.
    """
    sorted_obs = sorted(
        self._observations.values(),
        key=lambda o: (
            _KIND_PRIORITY[o.kind],
            self._scores.get_score(o.key),
            self._scores.get_last_helpful_at(o.key),  # ascending = oldest first
            o.key,  # stable deterministic tie-breaker
        ),
    )
    kept: list[ContextObservation] = []
    remaining = self.token_budget
    for observation in sorted_obs:
        cost = math.ceil(len(self._render_observation(observation)) / 4)
        if cost <= remaining:
            kept.append(observation)
            remaining -= cost
    return kept
```

### Eviction logging

Add a logging call inside `_bounded_observations()` for each dropped entry. Since the method is called from `apply()` (during event processing) and `render()` (during output), logging only from the `apply()` path (where it's meaningful for debugging) is preferred. Alternative: log inside `_bounded_observations` but only when the entry was previously present — simplest approach is to log in the `apply` method after calling `_bounded_observations`:

```python
async def apply(self, envelope: EventEnvelope) -> None:
    event = envelope.event
    if not isinstance(event, ContextMapDistilled):
        return
    for observation in event.observations:
        if observation.kind == "obsolete":
            self._observations.pop(observation.key, None)
            self._scores.remove(observation.key)
        else:
            self._scores.upsert(observation.key)
            self._observations[observation.key] = observation

    # Before: capture which keys were present before bounding
    prior_keys = set(self._observations.keys())
    self._observations = {
        obs.key: obs for obs in self._bounded_observations()
    }
    evicted = prior_keys - set(self._observations.keys())
    if evicted:
        for key in sorted(evicted):
            obs = event.observations  # not available here for the old value
            # Actually we need prior observations to log kind/score.
            # Better approach: log inside _bounded_observations.
```

... actually, the cleaner approach is to log inside `_bounded_observations()` with a flag or a callback. But the simplest clean approach: add a helper that logs evictions when called from the `apply` path. The `render()` path should not log because it's called per-turn and would repeat the same eviction log.

**Decision:** Add an `_evict()` method that `apply()` calls, and keep `render()` calling `_bounded_observations()` (which does not log). Or, simpler: pass an `evict=False` parameter.

Simplest approach — add a `log_evictions` parameter defaulting to `False`, set to `True` only by `apply()`:

```python
def _bounded_observations(self, log_evictions: bool = False) -> list[ContextObservation]:
    # ... same sort logic as above ...
    if log_evictions and kept:
        evicted = set(self._observations) - {obs.key for obs in kept}
        if evicted:
            for key in sorted(evicted):
                entry = self._scores._entries.get(key)  # noqa: SLF001
                score = entry.score if entry else 0.0
                kind = self._observations[key].kind
                _log.info(
                    "evicted key=%s kind=%s score=%.2f budget=%d",
                    key, kind, score, self.token_budget,
                )
    return kept
```

Then `apply()` passes `log_evictions=True`.

## Lifecycle integration

### In `ContextMap.__init__()`

```python
def __init__(self, bus: EventBus | None = None, token_budget: int = 1024) -> None:
    # ... existing initialization ...
    self._scores: _ScoreMap = _ScoreMap()
```

### In `ContextMap.apply()` — the full revised method

```python
async def apply(self, envelope: EventEnvelope) -> None:
    event = envelope.event
    if not isinstance(event, ContextMapDistilled):
        return
    for observation in event.observations:
        if observation.kind == "obsolete":
            self._observations.pop(observation.key, None)
            self._scores.remove(observation.key)
        else:
            self._scores.upsert(observation.key)
            self._observations[observation.key] = observation

    self._observations = {
        observation.key: observation
        for observation in self._bounded_observations(log_evictions=True)
    }
    self.processed_through_offset = event.processed_through_offset
```

### In `ContextMap.render()`

No change. `render()` already calls `_bounded_observations()` — it just won't pass `log_evictions=True`.

### In `ContextMap.refresh()` — apply Distiller tags

After the Cartographer produces operations, before the event is published, apply decay and then the Distiller's tags to the score map. This is the integration point where scores are updated per refresh cycle.

```python
# Inside refresh(), between cartographer output and publish:
operations = validate_operations(...)
observations = translate_operations(operations)

# --- NEW: Decay all scores, then apply Distiller tags ---
self._scores.decay()
for tag in distiller.output.tags:
    self._scores.apply_tag(tag.key, tag.status)
# --------------------------------------------------------

last_offset = selected[-1][0].offset
event = ContextMapDistilled(...)
```

**Important ordering:** Decay runs first (regresses all scores toward zero), then tags are applied (additive deltas from the Distiller). This means an entry that was helpful in the past but is no longer confirmed decays each refresh cycle, and the Distiller's tags provide positive or negative reinforcement. The `apply()` method calls `_bounded_observations(log_evictions=True)` which reads the fresh post-decay, post-tag scores.

### On replay

Replay calls `apply()` for each `ContextMapDistilled` event in sequence. The `_scores` tracker receives `upsert`/`remove` calls for each event's observations. Since no Distiller tags are applied during replay, all entries have score `0.0` and use `created_at` / `last_helpful_at` from the moment of replay (not the original session).

This means replay produces the same map content as the original session, but the score distribution may differ because:
- All scores are `0.0` (no tag feedback during replay)
- Age timestamps reflect wall-clock time of the replay, not the original session

This is acceptable. The Evictor's kind-priority fallback ensures that replay with all-zero scores still produces a stable, bounded map. Scores are a performance optimization, not a correctness requirement.

## Test plan

Add tests in `tests/test_context_map.py`. Use `FunctionModel` for integration tests that exercise the score-aware eviction through the full refresh pipeline.

### Group 1: _ScoreMap unit tests (new file or same file)

1. **`test_score_map_initializes_at_zero`** — `_ScoreMap().get_score("foo")` returns `0.0` and `get_last_helpful_at("foo")` returns `0.0`.
2. **`test_score_map_upsert_creates_entry`** — After `upsert("foo")`, `get_score("foo") == 0.0` and `last_helpful_at` is positive.
3. **`test_score_map_apply_tag_delta`** — Each tag status produces the correct delta: `helpful` → +0.2, `neutral` → 0.0, `stale` → -0.3, `harmful` → -0.5.
4. **`test_score_map_apply_tag_clamps`** — Consecutive `helpful` tags on a new entry produce `0.2, 0.4, 0.6, 0.8, 1.0, 1.0` (clamped). Consecutive `harmful` tags produce `-0.5, -1.0, -1.0`.
5. **`test_score_map_apply_tag_updates_helpful_timestamp`** — `last_helpful_at` advances after `helpful` but not after `neutral`/`stale`/`harmful`.
6. **`test_score_map_apply_tag_unknown_key_is_noop`** — Calling `apply_tag("nonexistent", "harmful")` does not raise.
7. **`test_score_map_remove_deletes_entry`** — After `remove("foo")`, `get_score("foo")` returns `0.0` (default).
8. **`test_score_map_upsert_reinitializes_entry`** — After `upsert("foo")` → `apply_tag("foo", "helpful")` → `remove("foo")` → `upsert("foo")`, the score is `0.0` (fresh slate, no memory of prior life).
9. **`test_score_map_clear_resets_all`** — After `clear()`, all entries return defaults.
10. **`test_score_map_decay_reduces_positive_score`** — After `upsert("foo")` → `apply_tag("foo", "helpful")` (score=0.2), one `decay()` call produces `0.2 - (0.2 × 0.05) = 0.19`.
11. **`test_score_map_decay_reduces_negative_score_toward_zero`** — After `upsert("foo")` → `apply_tag("foo", "harmful")` (score=-0.5), one `decay()` call produces `-0.5 - (-0.5 × 0.05) = -0.475`.
12. **`test_score_map_decay_on_zero_is_noop`** — `decay()` on a score of 0.0 stays at 0.0.
13. **`test_score_map_multiple_decays_approach_zero`** — After `upsert("foo")` → `apply_tag("foo", "helpful")` (score=0.2), 20 `decay()` calls approach ~0.07; 100 approach ~0.001.
14. **`test_score_map_decay_factor_zero_disables_decay`** — When `_DECAY_FACTOR = 0.0`, `decay()` is a no-op.

### Group 2: Eviction ordering tests

10. **`test_evictor_kind_priority_is_primary_key`** — Two entries, one `dispute` (priority 0) and one `constant` (priority 7), both score 0.0, budget fits only one: the `dispute` entry survives because no higher-priority entry may be evicted while a lower-priority one remains. (Note: this is the inverse of how it sounds — `constant` is lower priority so it's evicted first.)
11. **`test_evictor_score_breaks_ties_within_kind`** — Two `constant` entries, scores -0.5 and 0.0, budget fits only one: the -0.5 entry is evicted.
12. **`test_evictor_age_breaks_ties_within_kind_and_score`** — Two `constant` entries, both score 0.0, different `last_helpful_at`: older entry evicted first.
13. **`test_evictor_key_is_final_tiebreaker`** — Two `constant` entries, both score 0.0, same age (both just created): stable sort by key.
14. **`test_evictor_kind_protection_overrides_score`** — A `constant` entry with score 0.2 (good) and a `dispute` entry with score -0.5 (bad), budget fits only one: the `dispute` survives because its kind priority (0) is higher than `constant` (7). This tests the invariant explicitly.
15. **`test_evictor_budget_enforcement_via_full_pipeline`** — Same as existing `test_projection_greedily_enforces_one_global_budget` but with score-aware eviction: two entries of same kind, one scored -0.3 (stale), budget fits one. The scored-down entry is evicted, not the first-in-key-order one.

### Group 3: Lifecycle tests

16. **`test_evictor_scores_applied_before_event_publication`** — Use `FunctionModel` for a full refresh pipeline. Distiller tags a key as `stale` (-0.3). Cartographer emits no operation for that key. The event still applies the entry, but the score drop causes it to be evicted over a higher-scored neighbor. Assert the published event does not include the stalemated entry.
17. **`test_evictor_decay_applied_before_tags_in_refresh`** — Full refresh pipeline. Entry has prior score 0.2 from a prior session. In this refresh, Distiller does not tag it (neutral/no-op). After `decay()` (0.2 → 0.19) and no tag, the score is 0.19. Budget pressure causes eviction vs a 0.0-scored competitor. Assert the older, decaying entry is evicted.
18. **`test_evictor_helpful_tag_compensates_decay`** — Entry at score 0.2 decays to 0.19, then gets a helpful tag (+0.2) → 0.39. The helpful tag more than compensates for one cycle of decay. Survives budget pressure.
19. **`test_evictor_deleted_entry_removes_score`** — Cartographer emits a `DELETE` for key `foo`. After the event is published and applied, `_scores.get_score("foo")` returns `0.0` (default).
20. **`test_evictor_replay_all_scores_zero`** — Publish two events with known observations. Recreate `ContextMap` and replay. All scores are `0.0` and fallback kind-priority ordering dominates.
21. **`test_evictor_logs_evicted_entries`** — Capture `caplog` during an `apply()` call that triggers eviction. Assert structured log lines contain key, kind, score, and budget.

### Group 4: Integration with existing behavior

22. **`test_projection_orders_by_kind_priority_then_key`** — Must still pass unchanged. Score-aware sorting should produce identical output when all scores are `0.0` and the budget is unlimited.
23. **`test_budget_omitted_entries_do_not_reappear_after_retained_entry_is_removed`** — Must still pass unchanged.
24. **`test_projection_replay_reconstructs_identically`** — Must still pass unchanged.

### Group 5: Evaluation dataset addition

25. **`budget-pressure-score-based`** in `evals/datasets/context-map.yaml` — Two entries of kind `constant`: one tagged `helpful` (score +0.2), one tagged `stale` (score -0.3), budget fits only one. The Evictor pipeline should retain the helpful entry; the monolithic baseline (which has no score awareness) retains whichever comes first in key order. This case measures the differentiating behavior.

## Implementation tasks

### Task 1: Add _ScoreEntry and _ScoreMap

**Files:** `src/corvid_harness/context_map.py`, `tests/test_context_map.py`

Interfaces: `_ScoreEntry` dataclass, `_ScoreMap` class with `upsert`, `apply_tag`, `remove`, `get_score`, `get_last_helpful_at`, `clear`.

- [ ] **Step 1:** Add failing unit tests for `_ScoreMap` (Groups 1 tests).
- [ ] **Step 2:** Run and observe `ImportError` / `AttributeError`.
- [ ] **Step 3:** Implement `_ScoreEntry` and `_ScoreMap` in `context_map.py` (private, no exports).
- [ ] **Step 4:** Re-run and pass all Group 1 tests.

### Task 2: Replace _bounded_observations with score-aware eviction

**Files:** `src/corvid_harness/context_map.py`, `tests/test_context_map.py`

Interfaces: Modified `_bounded_observations()` with `log_evictions` parameter, `_scores` field on `ContextMap`.

- [ ] **Step 1:** Add failing eviction ordering tests (Group 2 tests).
- [ ] **Step 2:** Run and observe failures (existing greedy behavior doesn't match score-aware ordering).
- [ ] **Step 3:** Modify `_bounded_observations()` with the new sort + truncate logic.
- [ ] **Step 4:** Add `_scores = _ScoreMap()` in `__init__()`.
- [ ] **Step 5:** Modify `apply()` to pass `log_evictions=True` and to update `_scores` on upsert/remove.
- [ ] **Step 6:** Re-run Group 2 tests and existing Group 4 tests — all pass.

### Task 3: Wire tag application and decay into refresh

**Files:** `src/corvid_harness/context_map.py`, `tests/test_context_map.py`

Interfaces: Modified `refresh()` to call `_scores.decay()` and apply Distiller tags to `_scores` before event publication.

- [ ] **Step 1:** Add failing lifecycle tests (Group 3: test 16 — scores applied before publication; test 17 — decay before tags; test 18 — helpful tag compensates decay).
- [ ] **Step 2:** Add `_scores.decay()` call in `refresh()` after Cartographer output, before tag application.
- [ ] **Step 3:** Add score-application loop in `refresh()` after decay and `translate_operations()`, before `ContextMapDistilled(...)` construction.
- [ ] **Step 3:** Add `apply_tag` in `apply()` for `upsert` path (already covered by Task 2).
- [ ] **Step 4:** Add DELETE / remove lifecycle test (Group 3, test 17).
- [ ] **Step 5:** Add replay test (Group 3, test 18).
- [ ] **Step 6:** Add eviction logging test (Group 3, test 19) — use `caplog` fixture.
- [ ] **Step 7:** Re-run all tests.

### Task 4: Add evaluation dataset case

**Files:** `evals/datasets/context-map.yaml`

- [ ] **Step 1:** Add `budget-pressure-score-based` case with two same-kind entries, differing scores, budget fits one.
- [ ] **Step 2:** Run both pipelines with `FunctionModel` to verify distinct outcomes.

### Task 5: Verify full suite

- [ ] **Step 1:** Run: `uv run pytest tests/test_context_map.py -q`
- [ ] **Step 2:** Run: `uv run pytest -q`
- [ ] **Step 3:** Run: `uv run ruff check . && uv run ty check src`

## PEEK fidelity checklist

| PEEK principle | Corvid Harness adaptation | Status |
|---|---|---|
| Per-item accumulated scores | `_ScoreMap` with tag-to-delta mapping | Implemented |
| Age-based tie-breaking | `last_helpful_at` ascending | Implemented |
| Section-value hierarchy (inverse) | `_KIND_PRIORITY` as primary sort key; no higher-priority entry evicted while lower-priority exists | Implemented |
| Hard token budget | Existing `token_budget` setting; Evictor enforces it | Implemented |
| Eviction after every cache update | `_bounded_observations(log_evictions=True)` called from `apply()` | Implemented |
| Distiller tags feed scores | Tags applied to `_scores` in `refresh()` before event publication | Implemented |
| No model call for eviction | Pure deterministic Python | Implemented |
| Score persistence across sessions | Deferred (in-memory only) | Explicit deferral in design |
| Temporal score decay | Proportional decay (5%/cycle) toward zero; entries fade without reconfirmation | Implemented |

## Key decisions

1. **`time.monotonic()` not `datetime.utcnow()`.** Relative time is sufficient for within-session ordering, immune to clock adjustments, and simpler.

2. **`log_evictions` parameter on `_bounded_observations()`.** Keeps the eviction log out of `render()` (called per-turn) while keeping it in `apply()` (called per-event). Alternative considered: a separate `_evict_and_log()` method — rejected as over-engineering for one parameter.

3. **Tags applied before event publication inside `refresh()`.** This ordering ensures that `apply()` (which calls `_bounded_observations()`) sees the updated scores. If we applied tags after publication, the eviction decision for the current batch would use pre-tag scores, which is incorrect.

4. **Replay produces all-zero scores.** This is intentional. Score = accumulated experience, not durable content. Replay correctness is determined by map content, not by score values.

5. **`apply_tag` on unknown keys is a no-op.** Defensive. A key might be tagged by the Distiller but then removed by the Cartographer's `DELETE` before the Evictor runs. The `apply_tag` call would then target a key that's already gone from `_scores` (removed in `apply`). No-op is safe.

6. **Tag application uses `distiller.output.tags` directly.** The tags are the Distiller's assessment of the **pre-refresh** map. This is correct per PEEK: the Distiller evaluates the current map and evidence, the Cartographer plans changes, the Evictor scores changes. Tags assess the state before edits, and that's the correct signal for score accumulation — it represents "how useful was this entry for this batch of evidence."

## Completion criteria

- All Group 1–4 tests pass.
- Full test suite passes: `uv run pytest -q`.
- Ruff and pyright pass: `uv run ruff check . && uv run ty check src`.
- The `budget-pressure-score-based` eval case produces different outcomes between monolithic and cartographer pipelines.
- Existing context-map tests (replay, ordering, greedy budget, empty batch, non-distilled event handling) continue to pass without modification.
- Eviction logging appears in structured log output when entries are dropped from the bounded projection.