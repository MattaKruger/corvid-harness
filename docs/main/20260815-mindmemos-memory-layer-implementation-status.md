# MindMemOS Memory Layer: Implementation Status

**Date:** 2026-08-15 (updated after reading SAGE paper and rechecking every claim)

**Source concept:** *MindMemOS: A Portable and Self-Evolving Memory Operating Layer for AI Agents*, arXiv:2608.12428v1, Kaichao Liang et al.

**Related:** SAGE — *Self-evolving Agents with reflective and memory-augmented abilities*, arXiv:2409.00872v2, Xuechen Liang et al.

---

## Executive Summary

Corvid Harness's memory layer has two of nine planned features built (Phases 1 & 2 in the spec). Seven remain deferred or blocked. The next highest-impact feature by measured gain is **consolidation (dreaming)** — offline conflict detection and memory compaction — which the paper measures at +8pp accuracy and ~20% active memory compression.

This document records what exists, what is missing, and what must be true before each deferred piece can be built. Every claim about something "new" has been checked against the codebase with `semble_search` to confirm it doesn't already exist.

---

## 1. What Exists: Phases 1 & 2 (Complete)

### Phase 1 — Records & Projection

Built 2026-08-15. Source: `src/corvid_harness/blackboard/agent_memory.py`, `src/corvid_harness/events/base.py`.

- `MemoryRecord` and `MemoryHit` frozen dataclasses with kind, scope, stable-key, validity window, provenance
- `MemoryRecorded` and `MemorySuperseded` events registered in the event hierarchy
- `AgentMemory` projection: `apply()` folds events into an in-memory read model, rebuilds from log
- Deterministic replay: in-memory and SQL (PostgreSQL/SQLite) produce identical state (tested)
- Stable-key insert-and-supersede lifecycle
- Kind-based priority ranking: `correction` > `constraint` > `decision` > `preference` > `procedure` > `fact` > `result` > `episode`
- Scope filtering: `workspace` (durable, cross-session) | `session` (per-conversation)
- `valid_at` temporal filtering
- Bounded payloads: 800-char limit enforced before publish
- 16 unit tests in `tests/test_agent_memory.py`
- SQL replay equality test: `test_sql_agent_memory_rebuilds_the_same_state_as_in_memory`

### Phase 2 — Skill-Facing Read & Write

Built 2026-08-15. Source: `src/corvid_harness/blackboard/permissions.py`.

- `agent_memory` permission key in `_KNOWN_REPOS`
- `SkillBlackboard._view` exposes `ctx.blackboard.agent_memory` through the same gate pattern as `memory` and `state`
- `_can_write` gate closures: a read-only grant closes write methods, both raise `PermissionError`
- Integration tests (3 in `test_skills.py`, 3 in `test_blackboard.py`)
- Companion infrastructure: `--session <name>` flag for named durable conversations, `docs/20260815-trying-the-memory-layer.md` walkthrough, `docs/20260815-memory-scope-and-provenance.md` covering three loose ends

### What Phase 2 deliberately does NOT do

- No automatic writes (no hook distills conversation into memory)
- No prompt injection (memory is read on request only)
- No consolidation (no conflict detection or compaction)
- No feedback handling (no correction pathway)
- No trajectory analysis (no scan of the event log for patterns)
- No skill evolution

---

## 2. What Is Missing: Seven Deferred Features

### 2.1 Consolidation (Dreaming) — Deferred

**Spec trigger:** "The projection accumulates duplicates or contradictions that stable keys do not catch."

**Paper reference:** MindMemOS §3.4, §4.2, §5.1. Measured gain: +8pp accuracy, ~20% AMCR.

**What must be built:**

| Component | Description | Already exists? | Action |
|---|---|---|---|
| Entity extraction | Identify entity mentions in memory records. No entity graph or NER exists. | No — checked via recherche_search, no `extract_entities`, `_ENTITY`, `MENTIONS`, or `noun_phrase` in codebase | **Build.** Lightweight regex for Phase 1 |
| Cluster construction | Group records by shared entity into neighborhoods. | No entity extraction exists to cluster on | **Build.** Entity-set overlap |
| Issue detection (LLM pass 1) | Per cluster: identify conflicts, duplicates, complementary fragments, low-value, ambiguous. | No LLM pass exists that reads memory records for consolidation | **Build.** Pattern: context-map distiller's single-pass extraction prompt |
| Action planning (LLM pass 2) | Convert detected issues into a mutation plan. | No planning pass exists | **Build.** Pattern: distiller output validation |
| Mutation application | Apply the plan through standard write/supersede. | **Yes** — `AgentMemory.write()` and `AgentMemory.supersede()` exist and publish events | **Reuse** directly |
| Consolidation tracking | Mark processed records to prevent re-processing. | Offset-based high-water mark exists in `ContextMap.processed_through_offset` — same pattern works for dreaming | **Reuse** the offset pattern |
| Async trigger | Invoke consolidation decoupled from agent turn. | `before_run` hook pattern exists in `agent.py:256-261` where `context_map.refresh()` is called | **Reuse** the hook — add dreaming alongside the distiller in the same `before_run` |
| Entity matching | Overlap between record entities and query entities. | `_overlap()` (`agent_memory.py:268-273`) does word-overlap scoring for search — conceptually reusable | **Reuse** adapted for entity sets rather than query words |

**Entity extraction scope:** The paper uses `MENTIONS` edges in a memory graph. For Phase 1 of dreaming, a lightweight alternative extracts capitalized phrases via regex — not a full NER pipeline. The cluster is then any two records whose entity sets overlap.

**Key constraint:** Dreaming must be conservative. When entity identity, temporal order, or relational structure is uncertain, prefer a non-destructive link or no-op over archival.

**No new method on AgentMemory needed.** `search(MemorySearchRequest(limit=None))` with an empty query already returns all active records. The dreaming design doc must not add a `list_active` method.

**Exit criteria:**
1. A consolidation pass runs in the `before_run` hook without blocking the agent turn
2. Conflicting records (same predicate, different values, different timestamps) are detected and one is archived with a provenance edge via `MemorySuperseded`
3. Duplicate records (same content, different keys) are merged via `write()` + `supersede()`
4. Consolidated records are not re-processed (high-water mark advances)
5. A failed consolidation leaves the log and projection unchanged
6. Tests verify conflict resolution, duplicate merge, and the high-water mark

---

### 2.2 Model-Backed Extraction — Deferred

**Spec trigger:** "Explicit writes prove too sparse to be useful."

**Paper reference:** MindMemOS §3.1 (MindVanilla's recall-aware extraction).

**What must be built:**

- An extraction component that reads conversation events and distills them into `MemoryRecorded` events
- Evidence citation: `source_event_ids` populated with the event IDs of the evidence batch
- `method: "extracted"` propagation through `MemoryWriteRequest` → `MemoryRecorded` → `MemoryRecord`
- Independent usage limits separate from the primary run
- Fail-open semantics

**Already exists or can be reused:**
- **Pattern to copy:** The context-map distiller (`src/corvid_harness/context_map.py`) — selected evidence, structured output, cited source event IDs, independent limits, fail open, high-water mark
- **`source_event_ids` on `MemoryRecorded`** — field exists (always empty); extraction would populate it
- **`method` on `MemoryRecorded`** — field exists (default `"explicit"`); extraction sets it to `"extracted"`
- **`MemoryWriteRequest`** — does NOT carry `source_event_ids` or `method`; these must be added
- **`MemoryRecord`** — does NOT expose `method`; must be added for filtering

**Reusability count:** 2 of 5 components exist as unused fields. `MemoryWriteRequest` and `MemoryRecord` need schema updates.

**Exit criteria:**
1. A skill or hook triggers extraction over a window of conversation events
2. Output is a list of `MemoryWriteRequest`s with populated `source_event_ids` and `method="extracted"`
3. The extraction component has its own `UsageLimits` independent of the primary run
4. A failed extraction does not abort the primary run
5. SQL replay preserves `source_event_ids` and `method`

---

### 2.3 Automatic Injection — Deferred

**Spec trigger:** "Retrieval precision measured on real sessions."

**Already exists or can be reused:**
- **Injection hook:** `_context_map_hooks().inject` at `agent.py:263+` — proven pattern that strips prior marked blocks and re-anchors. **Reuse** this single hook with an additional block, not a second loop.
- **Stable anchor:** `agent.py:243-248` — `_last_user_prompt_index()` targets the last `UserPromptPart`, not `messages[-1]`. **Reuse**.
- **Token budget:** `ContextMap.token_budget` — the mechanism exists. A parallel `memory_token_budget` setting is needed.

**What must be built:**
- A memory rendering block that selects and formats active records
- A separate `memory_token_budget` setting
- An additional block in the `inject` hook (in order: context map first, then memory)

**Reusability count:** 3 of 4 components exist. Only the memory-specific rendering and budget setting are new.

**Exit criteria:**
1. A bounded, ranked set of active memory records is injected into the prompt alongside the context map
2. The injection uses the same one-hook pattern (not a second rewriting loop)
3. Memory content is delimited as user-role data, not system instructions
4. The context-map token budget and the memory token budget are independent
5. A retrieval failure does not produce an empty prompt (fail open)

---

### 2.4 Feedback Mechanism — Deferred

**Paper reference:** MindMemOS §3.5 (explicit and implicit feedback with persistence-scope classification).

**Already exists or can be reused:**
- **Stable-key supersedence:** `AgentMemory.write()` with a `stable_key` automatically supersedes the prior record. An explicit feedback "correct that" write already works end-to-end.
- **`MemorySuperseded` event:** exists, can record the replacement.

**What must be built:**
- `MemoryFeedbackRecorded` event (deferred from spec §5.2)
- Explicit feedback: a tool or skill that accepts a correction and produces a supersede + optionally a new record
- Implicit feedback: detection of user corrections to the agent mid-conversation
- Persistence-scope classification: `task-temporary`, `scenario-specific`, or `long-term`. Task-temporary must never be stored as durable memory.

**Reusability count:** The write path exists. The detection and classification are new.

**Exit criteria:**
1. A user can explicitly correct a stored memory
2. The correction produces a `MemorySuperseded` event and optionally a new `MemoryRecorded`
3. Persistence-scope classification exists and task-temporary corrections are not stored
4. Implicit feedback detects corrections from natural conversation (bonus)

---

### 2.5 Trajectory Analysis — Deferred

**Spec trigger:** "Something consumes it."

**Already exists or can be reused:**
- **Raw events:** `SessionStarted`, `ToolCalled`, `ToolReturned`, `AssistantResponded` — all in the log, ready to be folded
- **Projection pattern:** `SessionState`, `RunControl`, `ContextMap` all derive from the event log

**What must be built:**
- A `TrajectorySummary` projection
- An outcome/success signal — no component currently determines whether a turn or task succeeded

**Reusability count:** The data exists. The projection is new.

**Exit criteria:**
1. A `TrajectorySummary` projection builds a bounded summary of tool calls and outcomes from the event log
2. The summary is bounded (configurable max events/chars)
3. An outcome signal exists (success/failure per turn or per task)

---

### 2.6 Skill Evolution Proposals — Blocked

**Spec blocker:** "No proposal may be adopted without measurement, and there is nothing here that measures a skill."

**Paper reference:** MindMemOS §3.7 (MindSkillEvolve). Hand-written seed skill scored 48.0% vs no-skill 51.3%.

**Already exists or can be reused:**
- **Trajectory data:** The event log carries every tool call and return — can feed skill analysis
- **`evaluation/` directory:** Provides the reporting shape (Recall@k, MRR, nDCG) but not agent-run scoring

**What must be built (in order):**
1. An agent-task evaluator — fixed task set with automatic verification against golden artifacts
2. A proposal generator — analyses execution trajectories and produces skill edits
3. An adoption gate — hash-checked, reviewable, revertable skill application with human approval

**Exit criteria:**
1. An evaluator exists that can score an agent run against a fixed task set
2. A proposal generator produces skill edits from execution trajectories
3. Skill proposals are hash-checked, reviewable, and require human approval
4. A regression in the evaluator score blocks auto-adoption

---

### 2.7 Schema Evolution (MindMemEvolve) — Not Planned

**Paper reference:** MindMemOS §3.6. Requires a labelled QA training set this repo does not have. Not actionable.

---

## 3. Reusability Summary

| # | Feature | Components That Reuse Existing Code | Components Built From Scratch |
|---|---|---|---|
| 1 | Records & projection (Phase 1) | — (was the base) | — |
| 2 | Skill read/write (Phase 2) | — (was the base) | — |
| 3 | **Consolidation (dreaming)** | `write()`, `supersede()`, `search()`, high-water mark pattern, `before_run` hook, `_overlap()` adapted | Entity extraction (regex), cluster construction, LLM detection pass, LLM planning pass, `consolidation.py` module |
| 4 | Model-backed extraction | Context-map distiller pattern, `source_event_ids` field, `method` field | Extraction component, `MemoryWriteRequest` schema update, `MemoryRecord` schema update |
| 5 | Automatic injection | `inject` hook, `_last_user_prompt_index()`, `ContextMap.token_budget` pattern | Memory rendering block, `memory_token_budget` setting |
| 6 | Feedback mechanism | `write()` with stable-key supersedence, `MemorySuperseded` event | Detection, classification, feedback event |
| 7 | Trajectory analysis | Raw events in log, projection pattern (`SessionState`, `RunControl`) | `TrajectorySummary` projection, outcome signal |
| 8 | Skill evolution | Event log trajectory data, `evaluation/` reporting shape | Evaluator, proposal generator, adoption gate |
| 9 | Schema evolution | — | Nothing (not planned) |

## 4. Build Order (Highest Impact First)

1. **Consolidation (dreaming)** — +8pp accuracy measured, 5 of 7 components reuse existing infrastructure
2. Model-backed extraction — unlocks automated memory filling
3. Automatic injection — makes memory visible to the model without explicit skill calls
4. Trajectory analysis — needed before skill evolution
5. Feedback — depends on extraction for implicit mode
6. Skill evolution — blocked on evaluator
