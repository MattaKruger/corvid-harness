# MindMemOS-Inspired Memory Layer for Corvid Harness

**Status:** Proposed implementation specification

**Date:** 2026-08-15 (revised 2026-08-15 after reading the source paper and rechecking every
repository claim against source)

**Purpose:** Preserve the design decisions, repository facts, interfaces, risks, and
implementation sequence needed to continue this work in a later session.

**Source concept:** *MindMemOS: A Portable and Self-Evolving Memory Operating Layer for AI
Agents*, arXiv:2608.12428v1, Kaichao Liang et al. Section 2 below summarises what the paper
actually specifies, drawn from the indexed corpus via `RetrievalService`. This document is a
Corvid Harness-specific design; it does not claim the paper's implementation details match this
repository.

---

## 1. Executive summary

Corvid Harness already has the substrate a MindMemOS-like layer needs: an append-only event log as
the source of truth, bus publication and replay, derived projections (`SessionState`,
`RunControl`, blackboard state, `ContextMap`), a workspace-scoped bounded context map, a
skill registry with manifests and permitted blackboard views, tool-call and tool-result
events, a separate retrieval service over the indexed arXiv corpus, and optional durable SQL
event storage.

The current context map is not a memory layer. It is a bounded, event-derived workspace
orientation projection, and the memory layer should sit beside it without touching its
invariants.

The target is a closed improvement loop:

```text
execution and durable writes
        |
        v
trajectory capture and memory extraction
        |
        v
structured memory + evidence links
        |
        v
task-relevant retrieval and context assembly
        |
        v
agent execution and tool use
        |
        v
outcome/feedback analysis
        |
        +----> memory refinement
        |
        +----> skill improvement proposal -> review/version/rollback
```

Only the first two boxes are in scope now. Section 8 states what is deferred and what
triggers each deferred piece. The first implementation must not introduce autonomous skill
mutation, hidden memory writes, a second event stream, or a graph database before the simple
event-sourced version has been measured.

---

## 2. What the paper actually specifies

The design decisions below are supposed to be traceable to the paper, so this section records
it accurately rather than in one line.

**Layering.** MindMemOS decouples agent integration, memory algorithms, and memory structure
(§2.1). The structure layer holds modelling, storage, and skills; the algorithm layer holds
the lifecycle; the agent layer exposes it through a service abstraction over HTTP, SDK, CLI,
and plugins, so memory optimises independently of the application runtime.

**The representation is three-dimensional: entity, property, time** (§2.2). Each record binds
an entity, a property of that entity, and a temporal reference for *when the information
held*. The graph carries semantic relations between entities and temporal relations between
successive records of the same entity–property pair. The paper says that reference covers when
information is valid, observed, *or* recorded; narrowing it to valid time is a Corvid Harness
decision, and it is load-bearing (see §5.1).

**Two write policies, not one.** MindVanilla (§3.1) is schema-free: turn-aware chunking, then
recall-aware extraction that pulls related active memories by content hash, entity overlap,
and BM25 fused with weighted reciprocal rank fusion, then a deterministic safety gate mapping
each candidate to Add, Reinforce, Update, Merge, or Skip. The extractor receives an envelope
separating extractable evidence from context; only the former may support new content.
MindSchema (§3.2) is schema-guided: episode segmentation, generation against a
scenario-adaptive schema, entity fusion, graph merge. MindVanilla is the closer model for
phase one here.

**Compact search** (§3.3) pairs an LLM controller that plans iterative retrieval with an inner
tool layer combining BM25 and dense matching under RRF, traversing the graph forward (entity
then properties) and in reverse (property records then their entities).

**Dreaming** (§3.4) is offline consolidation. It selects unconsolidated records in a lookback
window, builds entity-centred clusters, runs a detect-then-act pair of LLM calls (issue groups
covering conflict, duplication, complementary fragments, low-value content, ambiguous
relations; then a conservative mutation plan), and applies the plan through the normal write
interface. When identity or temporal order is uncertain the planner prefers a non-destructive
update or link over archival.

**Feedback** (§3.5) has explicit and implicit modes, and it classifies each corrective signal
by persistence scope: task-temporary, scenario-specific, or long-term. Task-temporary signals
may correct an existing memory but are never stored as a new durable one.

**Two separate evolution mechanisms.** MindMemEvolve (§3.6) evolves the *schema* with an
LLM-guided evolutionary search against a labelled QA training set. MindSkillEvolve (§3.7)
evolves *skills* from real execution trajectories, batching analyses and converting a plan
into deterministic edits that produce a new version, in unsupervised and score-supervised
variants.

### 2.1 The measured results, because three decisions below depend on them

| Benchmark | Result |
|---|---|
| LOCOMO, overall QA accuracy | MindSchema 94.03, EverOS 93.05, Zep 85.22, MindVanilla 87.60, MemOS 80.76 |
| MemoryAgentBench FactConsolidation, gpt-4o-mini | MindVanilla 0.377 → 0.459 with dreaming, 20.4% of active memories archived |
| Same, gpt-5-mini | 0.545 → 0.585, 22.5% archived |
| SpreadsheetBench-Verified (400 tasks), success rate | No-skill 51.3±0.8 · **Init-skill 48.0±1.4** · Unsup 55.3 · Sup 57.2 |
| Same, token cost | No-skill 10.4M agent tokens, Init-skill 16.9M |

Two rows drive decisions in this document. Dreaming is where the largest measured gain comes
from, so consolidation is the next thing to build rather than the last (§8). And a static,
unevolved skill made the agent *worse* than no skill at all while costing 63% more tokens,
which is why no self-authored skill may be adopted without a measurement gate (§8). Note which
row that is: the regression belongs to the hand-written seed skill, while both *evolved*
variants beat no-skill, and the unsupervised one does it from execution traces alone.

---

## 3. Goals and non-goals

### 3.1 Goals

1. A portable memory service boundary reachable through `Deps` and `SkillContext`.
2. The event log stays the sole durable source of truth for memory state transitions.
3. Typed records with provenance, not raw text or bare embeddings.
4. Task-oriented retrieval within a bounded context budget.
5. All projections rebuild deterministically from persisted events.
6. Agent-lifecycle memory work fails open: a hook-driven extraction or injection failure never
   aborts the primary run. A memory call a skill made itself fails loud to that skill — a
   silent empty result there is a wrong answer wearing a success.
7. Identical behaviour under the in-memory and SQL-backed event stores.

### 3.2 Non-goals

No background daemon, no automatic skill mutation, no second event hierarchy, no graph
database, no full transcripts in memory records, no embeddings on every operation, no decay or
reinforcement learning, no cross-workspace sharing, no cloud synchronisation, no change to
provider configuration, and no redefinition of the arXiv corpus as agent memory. Model output
is never treated as instructions.

---

## 4. Repository constraints (rechecked 2026-08-15)

Recheck these against source before coding if the repository has moved.

### 4.1 Composition root

Active package `src/corvid_harness/`, Python 3.14. Project skills live in
`<workspace>/corvid-harness/skills/`; bundled system skills in
`src/corvid_harness/skills/system_skills/`. `Deps` (`deps.py:29`) is the single injection seam,
a frozen slotted dataclass carrying `workspace`, `bus`, `state`, `tool_policy`,
`run_control`, `skills`, `blackboard`, `context_map`, and `retrieval`. `make_deps`
(`deps.py:52`) is the one composition root. A memory projection and facade become new fields
there. Do not add a second construction path.

### 4.2 Event spine

`BaseEvent` and the registry are in `events/base.py:30-80`. Events are frozen Pydantic models
with `type`, `event_id`, timezone-aware `timestamp`, `session_id`, and `workspace_key`.
`EventEnvelope.offset` is assigned by the store (`events/base.py:43`). The bus
(`events/bus.py:34-103`) is the only write boundary: it stamps unscoped events with the
resolved workspace key, rejects a mismatched workspace, appends, and dispatches subscribers
under one lock. The in-memory store (`events/store.py:15-39`) starts offsets at 0 and replays
`offset >= from_offset`. SQL storage is selected by `DATABASE_URL`; projections stay in memory
and rebuild from the log. New memory events use the existing registry.

### 4.3 Existing projections

`SessionState` (`events/projections.py:17-37`) records session start, tool-call count, latest
assistant output, and `last_offset`. The context map (`context_map.py:69-241`) is a
deterministic projection over `ContextMapDistilled` events, designed in
`docs/superpowers/specs/2026-08-10-context-map-design.md`. Its evidence is successful
non-empty `ToolReturned`, `StateAppended`, `FactSet`, and `SummarySet`; it excludes prompts,
assistant responses, tool arguments, failed results, `MemoryWritten`, and its own events.
Refresh is bounded to one distiller call per primary run over at most 50 events or 20,000
rendered characters, output bounded to 1,024 approximate tokens, rendered as user-role
`<context-map>` data and never as system instructions. A failed refresh leaves the last good
map in place.

### 4.4 Skills and permissions

`SkillManifest` and frontmatter parsing are in `skills/manifest.py:42-176`. Required fields
are `name` and `description`; `type` defaults to `skill`; `auto_invokable` defaults to true.
`SkillRegistry` (`skills/registry.py:70-261`) discovers system skills before project skills
with first-wins collisions, resolves canonical names and frontmatter aliases, builds
pydantic-ai tools, and serves knowledge skills separately. `SkillContext`
(`skills/context.py:50-100`) is a frozen adapter carrying workspace, bus, session state,
registry, run identity, arguments, a permitted blackboard view, and `RetrievalService`.

**Manifest permissions are enforced.** `registry.py:218` builds
`SkillPermissions.from_mapping` from the manifest and passes it into the `SkillContext`;
`SkillBlackboard._view` (`blackboard/permissions.py:101-106`) raises `PermissionError` on a read
the skill was not granted, and returns a gate-closed `replace()` copy of the repo when the
grant is `read`, so the `Writer` methods raise too. Unknown, missing, or invalid resolves to
`none`. Memory reads and writes must go through the same permitted-view pattern rather than
inventing a second one.

The write half of that was wired on 2026-08-15 as part of this work. Before then `_can_write`
defaulted to `True` on the facade's repos and nothing in `src/` ever set it — only
`tests/test_blackboard.py` did, by hand — so a skill declaring `memory: read` could write.
Two docstrings asserted the opposite. The lesson for this feature is in the exit criteria
below: Phase 2 tests an unpermitted **write**, not only an unpermitted read, because testing
only the read side is how that gap survived.

### 4.4.1 The existing `memory` repo, and why this is not it

`Blackboard.memory` is already a `MemoryRepo` (`blackboard/memory.py`): a session-scoped,
latest-wins key/value store projected from `MemoryWritten`, with `read`, `write`, and
`list_keys`. It owns the permission key `memory`, and `_KNOWN_REPOS`
(`blackboard/permissions.py:38`) is a closed frozenset, so a new repo key needs an edit there.

The two are not the same thing and should not be merged. `MemoryRepo` is a scratchpad: one
value per key per session, no history, no provenance, no supersession, no cross-session scope,
and a read model that a skill uses to stash a string between tool calls. This layer is
typed, workspace-scoped, provenance-linked, and keeps superseded records. Widening
`MemoryRepo` to carry all of that would change the meaning of every existing `MemoryWritten`
event and give one class two lifecycles.

The decision: a separate projection and a separate facade, gated by a new `agent_memory`
grant key added to `_KNOWN_REPOS`, exposed as `ctx.blackboard.agent_memory` through the same
`_view` helper. `MemoryWritten` and `MemoryRepo` keep their current meaning untouched. Revisit
only if the scratchpad turns out to have no users once this lands.

### 4.5 Retrieval

`RetrievalService` (`retrieval.py:27-75`) is an agent-independent service over the arXiv
corpus supporting `bm25`, `dense`, and `hybrid`, `top_k` defaulting to 10, results carrying
paper-level provenance and matched passages. It must not be silently redefined as workspace
memory. Corpus documents and agent memories have different ownership and lifecycle; a memory
component may call it when explicitly asked, and the results must stay distinguishable in
metadata.

### 4.6 Live risk

None open. `tests/test_vespa.py::test_search_parses_the_grouping_tree_into_papers` failed with
`NameError: PaperResult` (with matching ruff F401/F821) until 2026-08-15; the test imported
`SearchHit` where it used `PaperResult`, and the import was corrected. The suite, ruff, and
pyrefly are all clean, so a green result may now be quoted without a caveat.

Two further items previously recorded here are resolved and have been removed. The capability API is
not in dispute: `Capability` subclasses `AbstractCapability` in the installed pydantic-ai, so
`agent.py:276` typing the capability list as `AbstractCapability` and `skills/capability.py:26`
constructing a `Capability` are both correct. The runtime-budget conflict is gone:
`.env.example:30` now sets `MAX_REQUEST_LIMIT=50`, matching the `config.py:51` default. Memory
extraction still needs usage limits independent of the primary run, for the ordinary reason
that an optional side task should not spend the run's budget.

---

## 5. Architecture

```text
+------------------------------------------------------------------+
| Agent integration                                                 |
| Deps, SkillContext, memory facade, context assembly               |
+------------------------------------------------------------------+
| Memory algorithms                                                 |
| write, retrieve, refine, trajectory analysis, proposals           |
+------------------------------------------------------------------+
| Memory structures                                                 |
| typed records, links, scopes, provenance, versions                |
+------------------------------------------------------------------+
| Event and persistence substrate                                   |
| EventBus, EventStore/SqlEventStore, projections, replay           |
+------------------------------------------------------------------+
```

In scope now: one object, `AgentMemory` (`blackboard/agent_memory.py`), a read model rebuilt
from memory events plus the write path that feeds it.

```python
@dataclass
class AgentMemory:
    async def write(self, request: MemoryWriteRequest) -> MemoryRecord: ...
    async def supersede(
        self, memory_id: UUID, *, superseded_by=None, status="superseded"
    ) -> None: ...
    async def search(self, request: MemorySearchRequest) -> list[MemoryHit]: ...
    async def apply(self, envelope: EventEnvelope) -> None: ...
```

It publishes through `EventBus` and mutates the read model only in `apply`. `get(memory_id)`
is absent: nothing in Phase 1 or 2, the tests, or the definition of done reads a record by ID.
Ranking lives in `search()` rather than a separate `MemoryRetriever` class; a retriever seam
justified by "an embedding index could slot in behind it" is the speculation this document
rejects everywhere else. Split it when an embedding index actually arrives. A SQL-backed
memory repository is deferred; the log is enough until replay size or query latency is a
measured problem.

**This was specified as two objects, `MemoryService` and `MemoryProjection`, and built as
one.** The reason is Phase 2's permitted view: `SkillBlackboard._view` closes a `_can_write`
gate on the object it hands the skill, so a `write` living on a different object than the read
model would need a second permission mechanism — exactly what §4.4 forbids. `MemoryRepo` and
`StateRepo` are both shaped this way (write publishes, `apply` folds, readers query one dict),
so the collapse also stops memory from being the one repo with its own structure. The
projection is not indexed by stable key, scope, or kind either: `search` scans one dict, and
four indexes to maintain at conversation-sized volumes is the over-building this document
rejects elsewhere. It does not track a replay offset, because nothing reads one.

### 5.1 Data model

```python
@dataclass(frozen=True, slots=True)
class MemoryRecord:
    memory_id: UUID
    stable_key: str | None
    scope: Literal["workspace", "session"]
    scope_key: str
    kind: MemoryKind
    content: str
    valid_from: datetime | None
    valid_to: datetime | None
    source_event_ids: tuple[UUID, ...]
    status: Literal["active", "superseded", "obsolete"]
    superseded_by: UUID | None
    created_at: datetime
```

A frozen slotted dataclass, not a Pydantic model, per the repo's split. What is persisted and
validated is the *event*; `MemoryRecord` is a read model the projection assembles from events
already validated at the bus boundary, handed to callers in-process, and embedded in nothing.
(`ContextObservation` is Pydantic because it rides inside `ContextMapDistilled`; this does
not.) The same applies to `MemoryHit`.

Kinds: `fact`, `preference`, `decision`, `procedure`, `constraint`, `episode`, `correction`,
`result`. Context-map kinds (`dispute`, `schema`, `architecture`, and the rest) stay
context-map kinds; do not merge the two enumerations without a migration design.

**Which "session".** The word names two different identities in this repo, and `scope_key`
holds the second. Events carry `session_id = ctx.run_id` (`agent.py:63-64`), which changes on
every turn; the blackboard's session is a per-process conversation id generated once
(`__init__.py:52`, `tui.py:149`, and set on the repos by `facade.py:20-22`), and
`blackboard/memory.py:5-8` already documents the split. A session-scoped memory keyed by
`run_id` would be unreadable on the next turn, so `scope_key` holds the conversation id for
`scope="session"` and the workspace key for `scope="workspace"`. It cannot be derived from the
event's own `session_id`, which is why it is an explicit field on `MemoryRecorded` (§5.2).

Replay consequence: `EventBus.replay()` (`bus.py:67-86`) filters by workspace only, so every
past conversation's `MemoryRecorded` reaches the projection. It keeps them — dropping them
would make the projection depend on which process is replaying, and §13 requires two stores to
rebuild identical state. Session-scoped records from other conversations are retained in the
index and excluded at query time by the `scope_key` filter.

`valid_from`/`valid_to` are the paper's time dimension, and they are the reason to bother with
supersession at all. `created_at` records when the fact was written down; validity records
when it held. Without the second, a supersession chain is tidy but unanswerable, and "what was
true in June" degrades to "what did we most recently write". LOCOMO scores Temporal as its own
reasoning category for this reason. Both are nullable, because plenty of facts have no
meaningful validity window.

They earn their place in Phase 1 only because something reads them: `MemorySearchRequest`
carries `valid_at: datetime | None`, and when it is set a record is a candidate when
`valid_at` falls inside its interval, with an open end treated as unbounded. Without that
filter these two fields would be exactly the speculative addition the next paragraph rejects.

Deliberately absent: `confidence` (a model's self-report is not a truth signal and nothing
ranks on it), `tags` (nothing ranks on it), `subject`/`predicate`/`object` (until the retriever
traverses relations, `kind` plus `stable_key` carries the same weight), and `version` plus
`supersedes` (`status` and `superseded_by` already express supersession; three encodings of one
fact is two too many). Add each back when a component reads it.

Rules: `content` is bounded and large payloads belong in the blackboard; `stable_key` is
required for replaceable workspace facts and optional for episodes; a correction creates a new
record and marks the old one superseded rather than mutating history.

**`source_event_ids` is empty in Phases 1 and 2, and that is expected.** An explicit write has
no event id to cite: `SkillContext` (`skills/context.py:50-65`) carries no envelope, and the
`ToolCalled` event published by the hook at `agent.py:77-88` is never surfaced to the skill.
The field is non-empty only for extracted memories, which arrive with model-backed extraction
(§8) and cite the evidence batch they were distilled from, the way the context-map distiller
already does. Goal 3.1.3 and §13's "provenance-aware" mean the field exists, is on the event,
and survives replay — not that Phase 1 populates it. Do not invent a synthetic source id to
make it look filled.

```python
@dataclass(frozen=True, slots=True)
class MemoryHit:
    memory: MemoryRecord
    score: float
```

`rank` is list position and `match_reason` was a free-form string no component read. Add the
latter back when something displays it. The prompt assembler may omit IDs from visible
context, but the service response and logs retain them.

### 5.2 Events

Add to `events/base.py` via `@register_event`, alongside the existing `MemoryWritten`
(`events/base.py:117-120`, `key`/`payload`), whose meaning stays intact.

* **`MemoryRecorded`** — **one event per accepted record**, not a batch. Its payload must be an
  exact superset of the record's log-derived fields, or the projection cannot rebuild:
  `memory_id`, `stable_key`, `scope`, `scope_key`, `kind`, `content`, `valid_from`,
  `valid_to`, `source_event_ids`, and the write method label. `created_at` comes from
  `BaseEvent.timestamp`; `status` and `superseded_by` are derived from `MemorySuperseded`.
  Nothing on the record may be absent from this list.
* **`MemorySuperseded`** — a correction, obsolescence, or replacement relation. It never
  deletes the prior record from history.

One event per record is the Phase 1 answer to the batching question, on replay simplicity:
a batch event makes every record's identity depend on its position inside a payload. Batch
when publication volume is a measured problem, preserving per-record IDs.

`MemoryRetrieved` is **not** part of phase one. Publishing read traffic into the authoritative
log contradicts the spine's own rule that events are the source of truth and not a bulk
transport, and nothing yet consumes it. Log retrievals with `_log`, and add the event when
trajectory analysis needs the correlation.

`MemoryFeedbackRecorded` is likewise deferred, for the same reason: recording feedback that no
component acts on is a schema, not a feature. When feedback is built, the piece to carry over
from the paper is the persistence-scope classification (task-temporary, scenario-specific,
long-term). That classification is what stops a one-off correction like "use tabs in this
file" from being stored as a permanent preference, and it is the cheap part of the paper's
§3.5.

### 5.3 Write lifecycle

Phase-one sources are explicit writes only: a skill or tool calling `MemoryService.write`, and
explicit user corrections. Assistant responses are not durable memory, prompts are not ingested
by default, and failed tool results are not facts.

The merge is deterministic:

1. A new stable key inserts an active record.
2. An existing stable key keeps the historical record and creates a superseding one.
3. Explicit obsolescence publishes a supersession and marks the prior record inactive.
4. Apply scope boundaries and rebuild indexes.

There is no "validate source membership" step in Phase 1. That check belongs to extraction,
where a distiller output is validated against the evidence batch it was given (the context map
does exactly this at `context_map.py:88-96`); an explicit write has no batch to validate
against. The record carries no log offset either — `EventEnvelope.offset` lives on the
envelope, never on the event (`events/base.py:42-51`), and the projection has no reason to
copy it onto the read model.

No semantic deduplication. Stable keys and explicit corrections cover the same-key conflict.
They do not cover the different-key, same-fact conflict, which is exactly what dreaming exists
for, and that gap is named in §8 rather than papered over.

### 5.4 Retrieval and ranking

Candidates are filtered by `scope`/`scope_key`, `status == "active"`, and the optional
`valid_at` window. Ranking over what survives is deterministic and total:

1. Exact `stable_key` match.
2. Kind priority, as an explicit table mirroring the context map's `_KIND_PRIORITY`
   (`context_map.py:27-36`): `correction` 0, `constraint` 1, `decision` 2, `preference` 3,
   `procedure` 4, `fact` 5, `result` 6, `episode` 7. Corrections and constraints outrank the
   facts they qualify, so a truncated context never keeps a fact while dropping the constraint
   that limits it.
3. Lexical overlap with the query.
4. `created_at`, newest first.
5. `memory_id`, to terminate the sort. Records published in one batch share a timestamp, and
   §10 asks for a determinism test that would otherwise be checking dict iteration order.

Results are capped at `MEMORY_MAX_HITS`. Phase 1 and 2 return hits to a caller that asked for
them; nothing is injected into a prompt, so no context budget is consumed and no budget
setting is needed. Prompt assembly is specified with automatic injection in §8.

---

## 6. Security and trust

Memory content is model-derived and may contain untrusted text.

1. Memory content is data, never system-prompt content.
2. Delimit injected content, and keep the static guidance that embedded instructions are
   ignored.
3. Preserve provenance so any memory traces back to events.
4. Memory records grant no permissions and alter no tool policy.
5. Respect workspace scoping at both the bus and the query layer.
6. Treat retrieved corpus passages as untrusted data with separate provenance.
7. Bound every model input, output, event payload, and log line.
8. Record no secrets from tool arguments or provider configuration.
9. Never claim a memory was persisted unless publication succeeded.
10. On a conflict, retain the historical evidence and mark it rather than overwriting silently.

Memory access runs through the permitted-view pattern the blackboard uses (§4.4), so a skill
without the grant gets a `PermissionError` rather than a quiet empty result — on writes as
well as reads, which is the half that was unwired until this work.

---

## 7. Failure behaviour

A failed memory write publishes nothing, leaves the projection untouched, and surfaces the
error to its caller. A failed retrieval a hook asked for continues without memory context and
preserves the context map; one a skill asked for raises.

A projection failure during replay is not merely a failed startup. `EventBus.replay()` latches
its error (`bus.py:71-77`), so every later run in that process raises
`RuntimeError("previous event replay failed")` too. A memory projection that throws on a
malformed record therefore bricks the process, not just the first run — which is the right
posture for a corrupt log and the wrong one for a single bad payload. Validate memory event
payloads at the bus boundary where they are constructed, so replay has nothing left to reject.
The log stays intact and a rebuild command can come later.

Agent-lifecycle memory work carries usage limits independent of the primary run.

---

## 8. Implementation

### Phase 1 — records and projection (built 2026-08-15)

Add `MemoryRecord` and `MemoryHit`, the `MemoryRecorded` and `MemorySuperseded` events, and
`AgentMemory` subscribed on the `Blackboard` that `make_deps()` builds. Support deterministic
replay, stable-key replacement, supersession, scope and validity filtering, and bounded
payloads.

Exit: in-memory and SQL event serialisation and replay tests pass; no prompt changes. **Met**
— `tests/test_agent_memory.py` (16 tests) and
`tests/test_storage.py::test_sql_agent_memory_rebuilds_the_same_state_as_in_memory`. Nothing
reaches the model: `AgentMemory` is on `Blackboard` but has no `SkillBlackboard` property and
no prompt block, so Phase 1 is invisible to a run until Phase 2 exposes it.

### Phase 2 — explicit read and write (built 2026-08-15)

Add the memory facade to `SkillContext` behind a permitted view matching §4.4: a new
`agent_memory` key in `_KNOWN_REPOS`, reached through the same `_view` helper. Publish only
through `EventBus`.

Exit: a test skill writes and reads scoped memory; an unpermitted read raises; **an unpermitted
write raises**; a failed write leaves the projection unchanged. The write case is not optional
— an exit criterion covering only reads is how the blackboard's own write gate stayed unwired
(§4.4). **Met** — `tests/test_skills.py::test_skill_writes_agent_memory_when_granted`,
`::test_skill_agent_memory_write_is_refused_on_a_read_grant`,
`::test_skill_agent_memory_read_is_refused_without_a_grant`, and
`tests/test_blackboard.py::test_agent_memory_read_only_view_reads_but_cannot_write`.

Built as specified, with one addition the plan implied but did not name: `AgentMemory` gained
`_can_write`, since `_view` closes that gate and the class did not have one. No new field on
`SkillContext` — the facade is reached at `ctx.blackboard.agent_memory`, through the
`SkillBlackboard` the context already carries.

A grant on `memory` does not open `agent_memory`. They are separate keys over separate
projections (§4.4.1), and a skill that wants both declares both.

Phases 1 and 2 are the work. Everything below waits for a trigger.

### Deferred, with triggers

**Consolidation (dreaming).** Trigger: the projection accumulates duplicates or contradictions
that stable keys do not catch. This is the paper's largest measured gain (§2.1), so it is the
next thing to build after Phase 2 rather than the last. The shape to copy is entity-clustered
detect-then-act with conservative mutations through the normal write path.

**Model-backed extraction.** Trigger: explicit writes prove too sparse to be useful. Build it
as a separate bounded component in the mould of the context-map distiller: selected evidence
only, cited source event IDs, structured output, independent limits, fail open. A valid empty
output advances the high-water mark; a failure does not.

**Automatic injection.** Trigger: retrieval precision measured on real sessions. Until then
memory is read on request. Four constraints apply when it lands, recorded here so they are not
rediscovered:

*One injection hook, not two.* The context map is injected by `_context_map_hooks().inject`
(`agent.py:189-248`), which strips prior marked blocks from every message and re-anchors a
single copy. Two independent strip-and-re-anchor loops would compete for the same anchor and
double the surface for the failure below. Render both blocks inside that one hook, in order
(context map, then memory), under one marker at one anchor.

*That is a deliberate deviation from CLAUDE.md and must be stated in the diff that makes it.*
The canonical-examples section says of that rewriting loop: "Do not copy … as a general
pattern; it is a specific idempotent-reinjection fix for one prompt block." Rendering a second
block inside it generalises exactly what that line forbids generalising. The reason to do it
anyway is that the alternative — a second loop — is worse on the failure mode the first loop
exists to prevent.

*The anchor is settled.* Injection targets the last `ModelRequest` carrying a `UserPromptPart`
(`agent.py:172-186`), never `messages[-1]`. After a tool call `messages[-1]` is the tool-return
request, which holds no user prompt, so appending there makes the injected block the newest
user turn and the model answers the block instead of the question. That was an observed
failure, not a hypothetical.

*The assembler* sorts deterministically, omits what does not fit, keeps no hidden overflow,
marks injected text with private metadata, removes prior marked injections before adding the
current snapshot, places content as user-role data, and takes its own token budget setting
separate from `context_map_token_budget`. Trusted static guidance stays separate from
model-derived memory, and corrections and constraints need stricter handling than facts.

**Trajectory analysis.** Trigger: something consumes it. The existing `SessionStarted`,
`ToolCalled`, `ToolReturned`, and `AssistantResponded` events already carry most of a
trajectory, so this is a projection over the log rather than new capture. `TrajectorySummary`
would be bounded and derived, never authoritative.

**Skill-evolution proposals. Blocked, not merely deferred.** A skill this harness writes for
itself can be net-negative: in the paper a hand-written seed skill scored 48.0% against
no-skill's 51.3% while burning 63% more agent tokens. So no proposal may be adopted without
measurement, and there is nothing here that measures a skill.

What the block actually needs is narrower than "an evaluator". The paper's unsupervised
variant "uses only execution traces" and still reaches 55.3%; score supervision adds 1.9 more,
to 57.2%. Most of the gain therefore needs *trajectories*, which this repo's log already
carries, and only the last slice needs per-task scores. The hard dependency is the adoption
gate, not the proposal generator.

Nothing in the repo provides that gate. `evaluation/` is an IR harness: `queries.jsonl` and
`qrels.jsonl` against the arXiv corpus, reporting Recall@k, MRR, and nDCG at paper level. It
scores ranking profiles, not agent runs, and no reshaping of it produces a task outcome. An
agent-task evaluator would be new work modelled on SpreadsheetBench-Verified's shape: a fixed
task set with automatic verification against golden artifacts. `evaluation/` is precedent for
the reporting shape only. Build the evaluator first, then proposals, with hash-checked,
reviewable, reversible application and human approval.

**Schema evolution (MindMemEvolve), semantic deduplication, graph traversal, embedding-backed
memory retrieval, cloud synchronisation.** No trigger yet. MindMemEvolve in particular needs a
labelled QA training set this repo does not have.

---

## 9. Configuration

```text
MEMORY_MAX_RECORD_CHARS=800
MEMORY_MAX_HITS=8
```

Two settings, because two are read. Flags configuring behaviour that does not exist are added
with the behaviour. The extractor, when it lands, uses the runtime-selected model the way the
context-map distiller already does (`RunContext.model` with its own usage limits), not a
separate provider configuration.

---

## 10. Testing

Follow the repo policy: mirror `src/` in `tests/`, test public behaviour, assert on the event
log where the behaviour is event-sourced, use `FunctionModel` and never `TestModel`.

Unit: record validation and bounds; event serialisation, deserialisation, and registry lookup;
stable-key insert and replacement; supersession and obsolescence; deterministic ordering under
equal timestamps; `valid_at` filtering; scope isolation, including session-scoped records from
another conversation surviving replay and staying out of results; replay reconstruction.

Integration: `make_deps()` constructs exactly one memory projection and service; SQL-backed
replay rebuilds the same state as in-memory; a skill reaches memory only through
`SkillContext`; an unpermitted read raises; an unpermitted write raises; a hook-driven memory
failure does not fail the primary run.

Three candidates were cut as tests of unchanged behaviour, which the repo policy forbids:
read-your-writes on `publish()` and workspace scoping are `EventBus` guarantees already covered
by `tests/test_events.py` and `bus.py:56-62`, and "corpus results stay distinguishable from
memory hits" tests a combined component Phases 1 and 2 do not build.

```bash
uv run pytest -q
uv run ruff check .
pyrefly check
```

No live provider credentials. The known `tests/test_vespa.py` failure (§4.6) must be reported
rather than glossed when quoting a suite result.

---

## 11. Observability and portability

Log the operation type, workspace and scope, source offset range and event count, records
produced or superseded, retrieval mode and hit count, and failure class. No secrets, no metrics
subsystem until log evidence names a specific gap.

The cloud-edge split in the paper is worth keeping as a boundary and not as code. The local
client owns event collection, scope enforcement, memory reads, and skill resolution, and works
with no network. A future remote service would own versioned storage, offline consolidation,
and signed proposals. Remote data never merges into a workspace without provenance, scope, and
conflict handling. Nothing remote belongs in phase one.

---

## 12. Open decisions

1. Which scopes beyond `workspace` and `session`? Do not add `user` or `skill` persistence
   until ownership and privacy are defined.
2. How does a trajectory determine success with no evaluator? The same question that blocks
   skill evolution (§8). `evaluation/` does not answer it — it scores retrieval, not runs.
3. What retention policy applies to event and memory payloads? Do not add deletion semantics
   before audit and replay requirements are specified.

---

## 13. Definition of done for Phases 1 and 2 (met 2026-08-15)

Every item below holds, with one qualification. The hook-driven half of the fifth item has
nothing to test yet: extraction and injection are the only lifecycle-driven memory work and
both are deferred, so no hook touches memory today. The skill-facing half is covered, and a
skill's own memory call fails loud rather than swallowing.

* A typed memory record is written through the event bus.
* The memory projection rebuilds identically from in-memory and SQL-backed logs.
* Memory reads are scope-filtered, bounded, and carry the provenance field through replay
  (empty in these phases, by §5.1).
* A skill reaches the facade through `SkillContext` without importing framework internals, and
  an unpermitted read or write raises.
* A hook-driven memory failure leaves the primary run intact; a skill's own memory call fails
  loud to the skill.
* Context-map behaviour is unchanged and still separately bounded.
* Focused tests, the full suite, ruff, and pyrefly have been run, with the known Vespa failure
  reported rather than absorbed.

---

## 14. Conclusion

MindMemOS is inspiration for a layered memory subsystem, not a reason to replace Corvid Harness's
event-sourced context map. The evolution is additive:

```text
existing event log
    + existing projections
    + existing context map
    + existing skill registry
    + typed memory projection
    + bounded deterministic retrieval
    → later: consolidation, extraction, trajectory analysis, reviewed skill proposals
```

The event log stays authoritative. The context map stays a compact orientation projection.
Memory records add scoped, provenance-linked knowledge with a validity window. Everything past
that waits for a measurement or an evaluator.
