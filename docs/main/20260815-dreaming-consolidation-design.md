# Dreaming: Offline Memory Consolidation for Corvid Harness

**Status:** Phase 1 landed 2026-08-22. Sections corrected below where the
implementation diverged from this proposal; specs 01 and 02 are superseded (see §6.6).

**Date:** 2026-08-15 (implementation corrections 2026-08-22)

**Source concepts:**
- *MindMemOS: A Portable and Self-Evolving Memory Operating Layer for AI Agents*, arXiv:2608.12428v1, Kaichao Liang et al. — §3.4 Dreaming, §4.2 Dreaming Evaluation, §5.1 Dreaming case study
- *Self-evolving Agents with reflective and memory-augmented abilities* (SAGE), arXiv:2409.00872v2 — §3.2.1 Reflection, §3.2.2 MemorySyntax (Ebbinghaus forgetting curve)

**Related docs:**
- `docs/20260815-mindmemos-memory-layer-spec.md` — original MindMemOS spec (Phases 1 & 2 built)
- `docs/main/20260815-mindmemos-memory-layer-implementation-status.md` — full status and reusability audit
- `src/corvid_harness/blackboard/agent_memory.py` — existing `AgentMemory` projection
- `src/corvid_harness/events/base.py` — event hierarchy
- `src/corvid_harness/context_map.py` — distiller pattern to copy (not re-build)
- `src/corvid_harness/session.py` — `SessionCoordinator.run_turn`, where dreaming attaches

---

## 1. Executive Summary

Consolidation (dreaming) is the largest measured gap in Corvid Harness's memory layer. The MindMemOS paper reports +8pp accuracy improvement and ~20% active memory compression from offline consolidation.

**Reusability audit (every claim checked against codebase):** 5 of 7 components already exist and will be reused directly. The consolidation module itself is new (~200 lines), plus entity extraction (~20 lines), one small event type (~10 lines), and the two LLM prompt templates. No new `AgentMemory` methods, no new hook infrastructure.

---

## 2. What Dreaming Does

Dreaming is an **offline, asynchronous** consolidation pass run after each turn in `SessionCoordinator.run_turn`, immediately after the context-map refresh (§5.7). It:

1. **Selects seeds** — unconsolidated memory add records within a configurable lookback window
2. **Builds entity-centered clusters** — retrieves active memories sharing entity mentions
3. **Detects issues** (LLM pass 1) — conflicts, duplicates, complementary fragments, low-value content, ambiguous relations
4. **Plans actions** (LLM pass 2) — conservative mutation plan: archive, create/merge, link, no-op
5. **Applies the plan** through existing `AgentMemory.write()` and `AgentMemory.supersede()`
6. **Tracks progress** via an offset-based high-water mark (same pattern as `ContextMap.processed_through_offset`)

The paper's case study (§5.1): two memories state conflicting values for the same entity predicate ("Nobuhiro Watsuki is famous for X"). Before dreaming, both are active and the answer model picks the wrong one. After dreaming, the newer record remains active, the older is archived with a provenance `supersedes` link, and retrieval returns only the correct value.

---

## 3. Reuse-First Design Principles

Every component in this design was checked against the codebase with `semble_search` before being added. The rules:

1. **No new method on `AgentMemory`.** `search(MemorySearchRequest(query="", limit=None))` returns all active records — no `list_active` needed.
2. **One new event type: `DreamingCompleted`.** This mirrors the distiller's `ContextMapDistilled` event (§4.2) and makes consolidation observable in the log from day one. Dreaming reuses `MemoryRecorded` (for consolidated records) and `MemorySuperseded` (for archiving) for the actual mutations. If typed relation edges are needed later, add a `MemoryRelation` event then.
3. **No new lifecycle infrastructure.** `SessionCoordinator.run_turn` already runs `context_map.refresh()` after each turn. Dreaming attaches at the same point.
4. **No new projection.** Dreaming is a consumer and producer of events, not a projection. It reads `AgentMemory` (already folded) and writes new events through the bus.
5. **Reuse the offset high-water mark.** `ContextMap.processed_through_offset` tracks which log events have been distilled. Dreaming uses the same pattern, stored on the consolidator object, not on `MemoryRecord`.
6. **Reuse `_overlap()` for entity matching.** `agent_memory.py:268-273` computes word overlap between query and content. The entity overlap check is conceptually the same: intersect entity sets, return Jaccard or binary overlap.

---

## 4. Architecture

### 4.1 Position

```text
SessionCoordinator.run_turn (session.py)   ← existing
  ├── context_map.refresh()                ← existing
  └── consolidator.consolidate()           ← NEW, same post-turn stage
        ├── reads AgentMemory (existing)
        ├── reads records via search() (existing)
        ├── LLM detect → LLM plan entity clusters
        ├── writes via write()/supersede() (existing)
        └── publishes DreamingCompleted, marks the log through it
```

The consolidator is **not** a projection. It does not derive state from events. It reads the already-materialized `AgentMemory` read model, runs LLM calls against entity clusters, and publishes new events through the same `AgentMemory.write()` and `AgentMemory.supersede()` paths that skills use.

### 4.2 What Already Exists (Reused)

| Component | Location | How Dreaming Reuses It |
|---|---|---|
| `AgentMemory._records` | `agent_memory.py:118` | Iterates all records for entity clustering |
| `AgentMemory.search()` | `agent_memory.py:182` | Called with empty query to get all active records by scope |
| `AgentMemory.write()` | `agent_memory.py:125` | Creates consolidated records from merge operations |
| `AgentMemory.supersede()` | `agent_memory.py:162` | Archives conflicting/duplicate records |
| `_overlap()` | `agent_memory.py:268` | Adapted for entity-set overlap scoring |
| `ContextMap.processed_through_offset` | `context_map.py:77` | Same pattern — offset-based dedup of processed records |
| `ContextMap.refresh()` | `context_map.py:124` | Same call pattern — async, fail-open, independent limits |
| Post-turn derived stage | `session.py:283-311` | Existing attachment point; dreaming adds a second async call |
| `UsageLimits` | `pydantic_ai.usage` | Same independent-limits pattern as distiller |
| `DistilledBatch` output validator | `context_map.py:88-96` | Same pattern — output validates against evidence |

### 4.3 What Must Be Built (New)

| Component | Est. Lines | Rationale |
|---|---|---|
| `DreamingConsolidator` class in `consolidation.py` | ~120 | Core orchestrator: select seeds, build clusters, chain LLM calls, apply mutations |
| Entity extraction (`extract_entities()`) | ~20 | Regex for capitalized noun phrases; no NER in codebase |
| `DreamingCompleted` event in `events/base.py` | ~10 | Mirrors `ContextMapDistilled` — makes consolidation observable in the log |
| Issue detection prompt & output schema | ~30 | LLM pass 1 — receives cluster, outputs detected issues |
| Action planning prompt & output schema | ~30 | LLM pass 2 — receives issues + cluster, outputs mutation plan |
| `ConsolidationReport` dataclass | ~10 | Return value for observability (logged, not persisted) |
| **Total new code** | **~220** | |

---

## 5. Design

### 5.1 Consolidation State Tracking

The consolidator uses an **offset-based high-water mark**, identical to `ContextMap.processed_through_offset` (`context_map.py:77`).

```python
@dataclass
class DreamingConsolidator:
    memory: AgentMemory
    bus: EventBus
    processed_through_offset: int = -1  # same pattern as ContextMap
    lookback_records: int = 100  # max records to scan per pass
    max_cluster_size: int = 10  # max records per entity cluster
```

**Why not a field on `MemoryRecord`?** Adding `consolidated: bool` to every record would require either a new event type or repurposing the existing `status` enum — neither is necessary. The offset approach is stateless in the record, survives replay (the consolidator starts at `-1` on restart and re-processes, which is idempotent), and matches the distiller pattern exactly.

**Where the mark lands (correction):** the pass marks the log through the offset of the
`DreamingCompleted` event it publishes, not through the last pending `MemoryRecorded` it
read. A merge publishes its own `MemoryRecorded` *during* the pass, so a mark taken from
the pending set would sit below consolidation's own output and feed it back as a seed on
the next turn — LLM calls spent every turn to rediscover nothing.

**Why re-processing is safe:** Dreaming's mutations are applied through the event log. If the consolidator processes the same cluster twice:
1. First pass: archives M2, writes consolidated M3
2. Second pass: cluster contains M1 (still active), M2 (already archived — excluded by `status == "active"`), M3 (active — no conflict) → no issues detected → no actions

The only cost is unnecessary LLM calls. In practice the pass runs once per turn, so re-processing only happens on restart, which is a cold-start event.

### 5.2 Entity Extraction

No entity extraction exists in the codebase (confirmed by recherche_search). Phase 1 uses a lightweight regex approach.

```python
import re

# Matches capitalized multi-word sequences (candidate entity mentions)
_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")


def extract_entities(text: str) -> frozenset[str]:
    """Extract candidate entity mentions from memory content.
    
    Phase 1: regex for capitalized phrases. No NER model, no embedding.
    False positives are acceptable — the detection LLM validates clusters.
    """
    return frozenset(_ENTITY_PATTERN.findall(text))
```

**Limitations accepted for Phase 1:** Misses lowercase-only entities, single-word proper nouns not capitalized, mixed-case names. The detection LLM validates each cluster before acting, so false positives only waste LLM budget (bounded by `max_cluster_size`). False negatives mean a conflict may survive to the next pass.

### 5.3 Cluster Construction

Uses entity-set overlap. Already-existing `_overlap()` (`agent_memory.py:268-273`) provides the conceptual model — adapted for entity sets rather than query-content overlap.

```python
def _entity_overlap(entities_a: frozenset[str], entities_b: frozenset[str]) -> bool:
    """Binary overlap: do two entity sets share any mention?"""
    return bool(entities_a & entities_b)


def _build_clusters(
    self, pending: list[MemoryRecord], all_active: dict[uuid.UUID, MemoryRecord]
) -> list[list[MemoryRecord]]:
    """Group records by shared entity mentions. Non-overlapping singletons are dropped."""
    seed_entities = {r.memory_id: extract_entities(r.content) for r in pending}
    clusters: list[list[MemoryRecord]] = []
    assigned: set[uuid.UUID] = set()

    for seed in pending:
        if seed.memory_id in assigned:
            continue
        cluster = [seed]
        assigned.add(seed.memory_id)
        seed_ent = seed_entities[seed.memory_id]
        if not seed_ent:
            continue  # singleton with no entities — no cluster to form

        for other_id, other_rec in all_active.items():
            if other_id in assigned or other_id == seed.memory_id:
                continue
            other_ent = seed_entities.get(other_id) or extract_entities(other_rec.content)
            if _entity_overlap(seed_ent, other_ent):
                cluster.append(other_rec)
                assigned.add(other_id)
                if len(cluster) >= self.max_cluster_size:
                    break

        if len(cluster) > 1:
            clusters.append(cluster)

    return clusters
```

**Reused:** `_overlap()` function adapted for entity sets instead of query-content sets. The structure of `seed_entities` as a cache of extraction results avoids re-parsing.

### 5.4 Issue Detection (LLM Pass 1)

One LLM call per cluster. Modelled on `ContextMap._distiller_prompt()` (`context_map.py:211-218`).

```python
def _detection_prompt(self, cluster: list[MemoryRecord]) -> str:
    records_text = "\n".join(
        f"  [{r.memory_id}] kind={r.kind} stable_key={r.stable_key or '(none)'} "
        f"created={r.created_at.isoformat()} content={r.content[:200]}"
        for r in cluster
    )
    return (
        "You are a memory consolidation system. Examine these memory records "
        "that share entity mentions and identify issues.\n\n"
        "Issues to detect:\n"
        "- conflict: same predicate, different values, different timestamps\n"
        "- duplicate: same or semantically equivalent content, different keys\n"
        "- complement: two or more records that together form a complete fact\n"
        "- low_value: ephemeral, redundant, or non-factual content\n"
        "- ambiguous: uncertain entity identity or predicate alignment\n\n"
        f"Cluster ({len(cluster)} records):\n{records_text}\n\n"
        "Output a JSON list of issues with type, affected memory_ids, "
        "and an explanation. If no issues found, output an empty list."
    )
```

**Matches distiller pattern:** The distiller uses `DistilledBatch` as structured output, `_DistillerDeps` to carry evidence constraints, and `@output_validator` to enforce source-event-id citations. Dreaming uses the same pattern: a Pydantic output model and a deps object carrying the cluster's memory ids.

**Both stages are confined to their cluster (added in implementation).** Each output
validator rejects an `affected_memory_ids` entry the stage was not shown, exactly as the
distiller rejects evidence outside the selected batch. Without it, one hallucinated UUID in
a plan archives an unrelated memory — `_apply_actions()` repeats the check so a
retry-exhausted plan cannot reach a foreign record either. The planner's validator also
rejects `consolidated_content` over `AgentMemory.max_record_chars`, turning a hard
`ValueError` from `write()` into a `ModelRetry` the model can act on.

**The budget is per pass, not per call (added in implementation).** One `RunUsage` is
shared by every stage of every cluster, so `UsageLimits(request_limit=4)` really does cap
the pass; the first `UsageLimitExceeded` ends the pass and the remaining clusters wait for
the next turn.

**Key difference:** The detection pass does NOT apply temporal reasoning — it only identifies *that* a relationship exists. Temporal ordering is the planner's responsibility. This keeps detection model-agnostic (any model that can classify relationships works) while allowing the planner to apply different rules (newest-wins, stable-key-wins, user-correction-wins).

### 5.5 Action Planning (LLM Pass 2)

```python
def _planning_prompt(self, cluster: list[MemoryRecord], issues: list[DetectedIssue]) -> str:
    records_text = "\n".join(
        f"  [{r.memory_id}] kind={r.kind} stable_key={r.stable_key or '(none)'} "
        f"created={r.created_at.isoformat()} content={r.content}"
        for r in cluster
    )
    issues_text = "\n".join(
        f"  - [{i.issue_type}] {i.explanation} records={i.affected_memory_ids}" for i in issues
    )
    return (
        "You are a memory consolidation planner. Given detected issues in a "
        "memory cluster, produce a conservative mutation plan.\n\n"
        "Rules:\n"
        "1. When records conflict, the newer timestamp wins (temporal supersede).\n"
        "2. When uncertain about entity identity or temporal order, do NOT archive — "
        "leave as no-op.\n"
        "3. Duplicates: merge into one consolidated record, supersede both originals.\n"
        "4. Complements: merge into one consolidated record, preserving all information.\n"
        "5. Low-value: archive with a note. Originals stay in the log forever.\n"
        "6. Records with a stable_key are explicitly managed by their key lifecycle — "
        "skip them (no-op) unless the conflict is with a non-stable-key record.\n\n"
        f"Cluster ({len(cluster)} records):\n{records_text}\n\n"
        f"Detected issues:\n{issues_text}\n\n"
        "Output a JSON list of actions. Each action specifies the operation, "
        "the affected memory IDs, an optional consolidated content (for create/merge), "
        "and a rationale."
    )
```

**Rule 6 is critical:** Records with `stable_key` are explicitly replaceable by design — a new write with the same key supersedes the old one. Dreaming should not touch them unless the conflict spans a stable-key record and a non-stable-key record.

### 5.6 Mutation Application

Reuses existing `AgentMemory.write()` and `AgentMemory.supersede()` directly. No new code needed beyond the orchestration.

```python
async def _apply_actions(self, actions: list[ConsolidationAction]) -> None:
    for action in actions:
        match action.operation:
            case "archive":
                for mid in action.affected_memory_ids:
                    await self.memory.supersede(mid, status="obsolete")

            case "create" | "merge":
                if not action.consolidated_content:
                    continue
                new_record = await self.memory.write(
                    MemoryWriteRequest(
                        kind="fact",
                        content=action.consolidated_content,
                        stable_key=None,  # merged records are one-offs
                    )
                )
                for mid in action.affected_memory_ids:
                    await self.memory.supersede(mid, superseded_by=new_record.memory_id)

            case "link" | "noop":
                pass  # future: typed relation edges; no-op leaves state unchanged
```

**What `supersede()` does:** Publishes `MemorySuperseded` via the bus. The `AgentMemory.apply()` projection folds it — `status` becomes `"obsolete"`, `superseded_by` points to the consolidated record. The old record stays in the log, replayable forever.

### 5.7 Trigger

Attaches in `SessionCoordinator.run_turn` (`session.py:296-311`), directly after the
context-map refresh:

```python
# Dreaming consolidation — same fail-open pattern.
if self._deps.consolidator is not None and run_model is not None:
    yield DerivedRefreshStarted("dreaming")
    try:
        report = await self._deps.consolidator.consolidate(
            model=run_model,
            session_id=self._session_id,
            usage_limits=UsageLimits(request_limit=MAX_LLM_REQUESTS_PER_PASS),
        )
        if report.actions_taken:
            _log.info("dreaming: %s", report.summary())
    except Exception as error:  # noqa: BLE001 — a failed pass never discards a turn
        _log.exception("dreaming consolidation failed; continuing without it")
        yield DerivedRefreshFailed("dreaming", type(error).__name__)
    else:
        yield DerivedRefreshFinished("dreaming")
```

**Corrected from this proposal.** The original text attached dreaming to `agent.py`'s
`before_run` hook. Post-turn derived work moved to the session coordinator
(`docs/20260821-session-coordinator-design.md`), and `session.py`'s module docstring
records that replay and context-map refresh left `build_agent` with it. Two consequences:

* Consolidation runs **after** the turn, not before it. Memories written during a turn are
  consolidated at the end of that same turn instead of at the start of the next one.
* `DreamingCompleted` is published inside `consolidate()`, not at the call site, so the
  offset the bus assigns it can serve as the high-water mark (§5.1).

The coordinator's `DerivedRefresh*` events carry `Literal["context_map", "dreaming"]`; the
TUI renders the new stage with no change.

**Reused:** the coordinator's post-turn stage, `_session_id`, fail-open try/except,
`UsageLimits`, `_log.exception`.

### 5.8 ConsolidationReport

Observability via two channels:
1. **`DreamingCompleted` event** — compact summary (counts only), published to the event bus for replay and future consumers.
2. **`_log.info()`** — full per-action report for operational debugging.

```python
@dataclass(frozen=True, slots=True)
class ConsolidationAction:
    operation: Literal["archive", "create", "merge", "link", "noop"]
    affected_memory_ids: tuple[uuid.UUID, ...]
    rationale: str


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    records_scanned: int
    clusters_processed: int = 0
    actions_taken: tuple[ConsolidationAction, ...] = ()

    def summary(self) -> str:
        n_archive = sum(1 for a in self.actions_taken if a.operation == "archive")
        n_create = sum(1 for a in self.actions_taken if a.operation in ("create", "merge"))
        return (
            f"scanned {self.records_scanned} records across "
            f"{self.clusters_processed} clusters, took {len(self.actions_taken)} actions "
            f"({n_archive} archive, {n_create} create/merge)"
        )
```

---

## 6. Changes to Existing Code

### 6.1 New file: `src/corvid_harness/consolidation.py`

~420 lines. One flat module, matching `context_map.py` — the repo's other two-stage-LLM
derived component. Contains:
- `extract_entities()` — regex-based entity extraction (reusable by other components)
- `_entity_overlap()` — entity-set intersection check (adapted from `_overlap()`)
- `DetectedIssue`, `DetectionResult`, `ConsolidationAction`, `PlanningResult` — Pydantic LLM
  output schemas; `ConsolidationReport` — frozen dataclass
- `DreamingConsolidator` class — orchestrator with `consolidate()`, `_build_clusters()`,
  `_detect_issues()`, `_plan_actions()`, `_apply_actions()`

**Model placement (correction).** Spec 01 proposed frozen dataclasses for all three types.
The detection and planning types are LLM structured output — validated and serialized at a
boundary — so they are Pydantic, per the repo's split. `ConsolidationReport` never crosses a
serialization boundary and stays a frozen slotted dataclass.

### 6.2 New event: `DreamingCompleted` in `src/corvid_harness/events/base.py`

~10 lines. Mirrors `ContextMapDistilled`:

```python
@register_event
class DreamingCompleted(BaseEvent):
    type: Literal["dreaming_completed"] = "dreaming_completed"
    records_scanned: int = 0
    clusters_processed: int = 0
    actions_taken: int = 0
```

Registered in `events/__init__.py` and `events/base.py`'s `__all__` list. No projection consumes this event yet — it exists for observability and future consumers.

### 6.3 Changes to `src/corvid_harness/deps.py`

Add the consolidator to `Deps`:

```python
@dataclass(frozen=True, slots=True)
class Deps:
    # ... existing fields ...
    consolidator: DreamingConsolidator
```

The proposal made the field optional; nothing ever sets it to `None`, so it is required
like every other projection and `run_turn` needs no guard.

`make_deps()` creates it:

```python
def make_deps(workspace: Path) -> Deps:
    # ... existing setup ...
    consolidator = DreamingConsolidator(
        memory=blackboard.agent_memory,
        bus=bus,
    )
    return Deps(
        # ... existing fields ...
        consolidator=consolidator,
    )
```

### 6.4 Changes to `src/corvid_harness/session.py`

Three changes (`agent.py` is untouched):
1. Import `MAX_LLM_REQUESTS_PER_PASS` from `consolidation`
2. Add the dreaming call after the context-map refresh in `run_turn` (see §5.7)
3. Widen `DerivedRefreshStarted/Finished/Failed.name` to `Literal["context_map", "dreaming"]`

### 6.5 No changes to these files (reuse confirmed)

| File | Why No Change |
|---|---|
| `blackboard/agent_memory.py` | `search()` returns all active records with empty query; `write()`/`supersede()` handle all mutation |
| `blackboard/permissions.py` | Dreaming is a harness component, not a skill — no permission gate needed |
| `agent.py` / `__init__.py` | The coordinator owns post-turn derived work |
| `config.py` | Settings are added with the feature; no new settings in Phase 1 (hardcoded constants are fine) |

### 6.6 Superseded specs

`20260815-dreaming-consolidation-spec-01-dataclasses.md` and
`-spec-02-entity-extraction.md` describe a `consolidation/` package (`models.py`,
`extraction.py`) with a test file each. Superseded: the whole component is one
`consolidation.py` with one test module, matching `context_map.py`. The types and functions
those specs define are otherwise implemented as written, except for the model placement
noted in §6.1 and the entity regex, whose inner character class is `[a-zA-Z]` rather than
`[a-z]` so an internal capital does not split a mention ("The Fairly OddParents" is one
entity, as spec 02's own first test requires).
`-spec-03-dreaming-completed-event.md` is implemented as written.

---

## 7. Testing

### 7.1 Unit Tests (in `tests/test_consolidation.py`)

1. **Entity extraction** — `extract_entities("Nobuhiro Watsuki is famous for The Fairly OddParents")` returns `{"Nobuhiro Watsuki", "The Fairly OddParents"}`
2. **Entity extraction edge cases** — empty string, single word, no capitalized words, mixed case
3. **Entity overlap** — `_entity_overlap({"Alice"}, {"Alice", "Bob"})` returns `True`
4. **Cluster construction** — two records sharing an entity are grouped; no overlap → not grouped
5. **Cluster size cap** — `max_cluster_size` is enforced
6. **High-water mark** — advances only after successful processing; repeated processing is idempotent
7. **Mutation: archive** — calls `supersede()` with correct `memory_id` and `status="obsolete"`
8. **Mutation: merge** — calls `write()` then `supersede()` with `superseded_by` pointing to the new record
9. **Mutation: no-op** — leaves state unchanged
10. **Fail-open per cluster** — an error in one cluster does not prevent processing of subsequent clusters

### 7.2 Integration Tests (in `tests/test_consolidation.py`)

1. **End-to-end conflict resolution** — write two conflicting records, run `consolidate()` with a `FunctionModel` that returns known detection/planning output, verify the older record is archived and the newer remains active
2. **End-to-end duplicate merge** — write two duplicate records, run `consolidate()`, verify one consolidated record exists and both originals are superseded
3. **Idempotency** — running `consolidate()` twice with no new records produces no actions
4. **Budget enforcement** — `consolidate()` with `usage_limits=UsageLimits(request_limit=0)` consumes no requests and performs no actions
5. **Replay** — write conflicting records, run consolidation, restart with a fresh `AgentMemory` over the same log, verify the post-consolidation state is identical

### 7.3 Test Pattern (no live provider required)

As built, `tests/test_consolidation.py` constructs the store, bus, blackboard, and
consolidator directly (no fixtures) and hands `FunctionModel` a handler that dispatches on
the stage marker in the prompt. `TextPart`-carried JSON drives the structured `output_type`
under `FunctionModel`, as in `tests/test_context_map.py`. The sketch below is the original
proposal; the shipped tests follow it.

```python
async def test_dreaming_resolves_simple_conflict():
    settings.database_url = ""
    deps = make_deps(Path("."))
    deps.blackboard.set_session("test")
    m = deps.blackboard.agent_memory

    # Write two conflicting records about the same entity
    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv as build tool"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip as build tool"))

    # Build a FunctionModel that returns known output for both detection and planning
    async def model(messages, info):
        # First call = detection prompt → return conflict
        # Second call = planning prompt → return archive
        return ModelResponse(...)

    consolidator = DreamingConsolidator(memory=m, bus=deps.bus)
    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=4),
    )

    assert len(report.actions_taken) == 1
    assert report.actions_taken[0].operation == "archive"

    # Verify: the older record is archived, newer is active
    hits = await m.search(MemorySearchRequest(query="Alice build tool"))
    assert len(hits) == 1
    assert "pip" in hits[0].memory.content  # newer timestamp wins
    assert hits[0].memory.status == "active"
```

---

## 8. Configuration

No new settings in Phase 1. Hardcoded constants in `DreamingConsolidator`:

```python
LOOKBACK_RECORDS = 100  # seeds to scan per pass (always from newest)
MAX_CLUSTER_SIZE = 10  # safety cap per cluster
MAX_LLM_REQUESTS_PER_PASS = 4  # 2 per cluster, 2 max clusters
MAX_RECORD_CHARS_FOR_LLM = 2000  # truncated to this for prompt context
```

Move to `Settings` when tuning shows that different workspaces need different values.

---

## 9. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Entity extraction false positives | Unrelated records grouped, triggering spurious LLM calls | Detection LLM validates each cluster before acting; cost bounded by `MAX_CLUSTER_SIZE` |
| LLM hallucinates conflicts | Legitimate records archived incorrectly | Conservative planner: when uncertain → no-op. Temporal rule (newer wins) is deterministic. |
| Budget exhaustion mid-pass | Some clusters skipped | One shared `RunUsage` caps the pass; the pass stops on `UsageLimitExceeded` and the next turn processes the remaining records |
| User wanted the archived record | Wrong record archived, | Archival is reversible: the old record exists in the log. A "restore" skill can re-activate it by writing a new `MemoryRecorded` with the old content. |
| Timestamps not comparable across sessions | Events from different sessions have non-comparable `created_at` | Consolidation only clusters records within `workspace` scope. Cross-session consolidation is out of scope for Phase 1. |
| Consolidated records lack provenance | Reader can't tell which sources a merged record came from | `MemorySuperseded.superseded_by` on each source record points to the new record. Future: add typed relation events. |

---

## 10. Open Decisions

1. **Should dreaming produce an event?** **Yes.** The distiller writes `ContextMapDistilled` (§4.2); dreaming follows the same pattern. A `DreamingCompleted` event makes consolidation observable in the log, visible to replay, and available to future consumers (dashboard, analysis) from day one. The event carries the consolidation report summary (records scanned, clusters processed, actions taken) so a projection or query can answer "what did dreaming do last turn?" without grepping log files. The full report (per-action details) stays in `_log.info()`.

   The new event (added in `events/base.py`) mirrors `ContextMapDistilled`: a compact summary, not a full action list.

2. **Should stable-key records be skipped?** Yes for Phase 1. A record with `stable_key` is explicitly lifecycle-managed — a new write with the same key replaces it. Dreaming should not interfere. Only skip when *all* records in the cluster have stable keys.

3. **When should the Ebbinghaus forgetting curve inform dreaming?** Deferred. SAGE's MemorySyntax (§3.2.2) uses retention thresholds `R(I, τ) = e^(-τ/S)` to decide when to promote/discard. This could replace the offset-based lookback with a decay-based selector. Phase 1 uses offset-based lookback; add decay when timing-based selection has a measurable benefit over ordering. This is a high-impact feature with significant tuning complexity — worth investigating for Phase 2.

4. **Should dreaming run on session-scoped records?** No for Phase 1. The consolidator filters to `scope == "workspace"` only.

   **What this means for durability:** consolidation never promotes session knowledge into the workspace. If a valuable fact is written in `scope="session"`, it stays scoped to that conversation. Session→workspace promotion is a separate design question (it requires a deliberate user action or a confidence threshold) and is deferred.

   All records *produced* by consolidation (merged records, archived records) inherit `scope="workspace"` because their source records are workspace-scoped. No new scope is introduced. The consolidator's offset-based high-water mark also uses the workspace event log (it reads `MemoryRecorded` events scoped to the workspace key), so session events are transparent to it.

---

## 11. Definition of Done

1. `src/corvid_harness/consolidation.py` exists with `DreamingConsolidator`, `extract_entities()`, `_entity_overlap()`, and the two LLM prompt templates
2. `DreamingCompleted` event is registered in `src/corvid_harness/events/base.py` and exported from `events/__init__.py`
3. All mutations reuse `AgentMemory.write()` and `AgentMemory.supersede()` — no other new event types
4. The consolidator runs in `SessionCoordinator.run_turn` alongside the context-map refresh
5. All tests pass with a `FunctionModel` — no live provider required
6. A failed cluster does not abort the pass; a failed pass does not abort the primary turn
7. Running consolidation twice with no new records produces zero new actions (idempotent)
8. Replay after consolidation reproduces identical `AgentMemory` state. Verified in-memory
   (`test_replay_reproduces_the_post_consolidation_state`); the SQL variant is not covered,
   since it needs a live Postgres and exercises the same projection contract
9. Full suite, ruff, and `ty check src` pass (548 passed, 5 skipped; no new lint or type
   findings)
