# Draft Design: Paper-Memory Subsystem

**Status:** Phase 1 and Phase 2 implemented — see §12. Phases 3 and 4 remain deferred.  
**Date:** 2026-08-15 (Phase 2 appended 2026-08-16)  
**Scope:** Curated memories about papers indexed in Vespa  
**Explicitly out of scope:** Skill creation and implementation changes

## 1. Summary

The harness already has two distinct capabilities:

1. Vespa-backed retrieval of paper chunks, grouped into paper-level results with matched passages.
2. A durable, typed `AgentMemory` layer for small workspace- or session-scoped records.

This document proposes a paper-memory subsystem as a domain layer for **curated knowledge about indexed papers**. It should not duplicate the paper corpus, embeddings, or Vespa's retrieval role. Its purpose is to make selected research findings, topic maps, design pointers, and open research questions durable and discoverable when particular harness features or research topics are relevant.

The recommended direction is incremental:

- Initially use the existing durable memory infrastructure with a strict paper-memory key/content convention.
- Add a typed `PaperMemoryService` when structured paper IDs, topics, and paper-specific lookup become real requirements.
- Add first-class paper-memory events and projections only when structured replay, auditing, or filtering justifies the duplicated lifecycle machinery.
- Consider a Vespa projection only if the paper-memory set becomes large enough that local projection search is inadequate.

### 1.1 System boundary and information flow

This diagram shows the intended separation between paper retrieval and curated paper memory. Vespa remains the source of paper and passage evidence; the paper-memory layer stores only compact interpretations and pointers.

```mermaid
flowchart TD
    A[User research question] --> B[Research workflow]
    B --> C[RetrievalService]
    C --> D[Vespa index]
    D --> E[PaperResult with matched passages]
    E --> B
    B --> F{Worth retaining?}
    F -- No --> G[Use result transiently]
    F -- Yes --> H[Curated paper-memory record]
    H --> I[AgentMemory initially]
    I --> J[Future PaperMemoryService]
    J --> K[Structured paper-memory projection]
    K --> B

    D -. stores .-> D1[Paper chunks and embeddings]
    I -. does not store .-> D1
```

### 1.2 Memory lookup and later evidence retrieval

A paper memory is a routing aid, not a substitute for reading the source paper. A future task can retrieve a compact memory first and then use its versioned paper IDs to constrain a Vespa query.

```mermaid
flowchart TD
    A[Harness workflow] --> B[Paper memory lookup]
    B --> C[Memory with paper identifiers]
    C --> D[Build focused paper query]
    D --> E[Vespa retrieval]
    E --> F[Paper results and passages]
    F --> G[Compare evidence with memory]
    G --> H[Write refined memory]
    H --> I[Supersede prior memory]
    I --> B
```

## 2. Design goals

The subsystem should:

- retain compact, stable research knowledge rather than whole papers;
- point back to exact indexed papers and versions;
- make memories useful for concrete harness features and research questions;
- support replacement and correction without erasing history;
- distinguish corpus orientation, topic maps, harness design pointers, paper anchors, and open questions;
- preserve the existing separation between Vespa retrieval and durable memory;
- remain useful when Vespa is unavailable, while allowing a memory to trigger a later Vespa lookup;
- keep paper-derived claims distinguishable from Corvid Harness design decisions.

The subsystem should not:

- copy chunks, abstracts, embeddings, or the corpus into the event log;
- replace Vespa semantic, BM25, or hybrid retrieval;
- treat a retrieved passage as an automatically accepted design decision;
- create an independent general-purpose memory store without a measured need;
- introduce fields that no reader or query path uses.

## 3. Current implementation and verified boundaries

### 3.1 Vespa retrieval

`src/corvid_harness/retrieval.py:27-72` defines `RetrievalService`. It delegates query execution to a `VespaIndex`, maps `bm25`, `dense`, and `hybrid` modes to the index, embeds non-BM25 queries, and returns `PaperResult` values.

`src/corvid_harness/vespa/models.py:62-69` defines `QueryFilters` with category and paper-ID filters. `PaperResult` at `src/corvid_harness/vespa/models.py:113-168` represents paper-level results containing matched `SearchHit` passages.

This establishes the retrieval boundary: Vespa is the source for paper discovery and passage evidence.

### 3.2 Paper identity

`src/corvid_harness/documents/models.py:26-55` defines `PaperMetadata` with separate `paper_id` and integer `version`. Its `versioned_id` property produces identifiers such as `2301.01234v2`.

`src/corvid_harness/vespa/models.py:29-59` derives chunk document IDs from paper ID, version, and ordinal. `PaperResult.versioned_id` at `src/corvid_harness/vespa/models.py:124-134` provides the corresponding paper-level identifier.

Paper memories should use versioned identifiers when their claim depends on a specific paper version.

### 3.3 Existing generic durable memory

`src/corvid_harness/blackboard/agent_memory.py:47-97` defines `MemoryRecord`, `MemoryWriteRequest`, and `MemorySearchRequest`. The current record supports:

- `stable_key`;
- `scope` (`workspace` or `session`);
- typed `kind`;
- bounded `content`;
- validity windows;
- source event IDs;
- active, superseded, and obsolete status.

`AgentMemory.write()` at `src/corvid_harness/blackboard/agent_memory.py:125-160` publishes a record and supersedes active records with the same stable key. `search()` at lines 182-210 filters active records by scope and validity and ranks by exact stable-key match, kind priority, word overlap, recency, and ID.

The configured defaults are passed through `src/corvid_harness/deps.py:91-95`; the blackboard constructs `AgentMemory` with the configured record-character and hit limits.

### 3.4 Memory permissions and separation

`src/corvid_harness/blackboard/facade.py:11-37` constructs separate `memory` and `agent_memory` repositories. The former is the session scratchpad; the latter is the typed, supersedable layer.

`src/corvid_harness/blackboard/permissions.py:36-77` treats `agent_memory` as a separate permission from `memory`. The permitted facade exposes it at lines 112-114. A paper-memory capability should preserve this separation rather than silently using the scratchpad.

### 3.5 Event and storage boundary

`src/corvid_harness/events/base.py:134-187` defines the existing generic `MemoryRecorded` and `MemorySuperseded` events. The event-log SQL representation in `src/corvid_harness/storage/models.py:29-37` stores event type, ID, session, timestamp, and JSON payload. This is sufficient to persist a small paper-memory projection without creating a paper-specific database table in the first phase.

The corpus lifecycle events at `src/corvid_harness/events/base.py:245-299` are status signals for ingestion. They are not a paper-memory store.

### 3.6 Existing corpus boundary

The retrieval handover explicitly says the context map must not store paper chunks, embeddings, or maintain a corpus index, and that it may retain only small summaries such as an active corpus snapshot or embedding model (`docs/handover/vespa-handover.md:380-400`). Paper memory should follow the same boundary.

## 4. What a paper memory is

### 4.1 Record lifecycle

The generic implementation already gives paper memories a useful lifecycle: a stable key identifies the conceptual record, a new write supersedes the active prior record, and historical records remain available to the event-derived projection.

```mermaid
stateDiagram-v2
    [*] --> Active: write new stable key
    Active --> Active: write replacement
    Active --> Superseded: replacement published
    Active --> Obsolete: explicit obsolescence
    Superseded --> [*]
    Obsolete --> [*]

    note right of Active
        The current record is returned
        by normal active-memory search.
    end note

    note right of Superseded
        History is retained, but the
        record is excluded from active search.
    end note
```

A paper memory is a compact, curated record that connects a research claim or design lead to one or more exact paper identifiers and a future use condition.

Example:

> Papers `2409.00872v2`, `2605.11325v4`, and `2605.19952v1` are relevant to the choice between atomic facts, structured beliefs, and reflective memory in an agent-memory design. Revisit them when changing memory schemas or retrieval policy.

The record is a pointer and synthesis, not a copy of the papers. A later research workflow can use the IDs to issue a Vespa query with `QueryFilters.paper_ids` or search for a broader topic.

## 5. Memory categories and key conventions

Use a separate namespace from ordinary harness memories:

```text
papers.corpus.scope
papers.corpus.coverage-limits
papers.topic.agent-memory
papers.topic.rag-retrieval
papers.topic.agent-context
papers.harness.memory-design
papers.harness.search-design
papers.harness.context-design
papers.harness.evidence-design
paper.2605.19952.rethinking-memory
research.memory.atomic-vs-structured
```

Recommended categories:

| Category | Purpose | Example use |
|---|---|---|
| Corpus orientation | Describe what the indexed corpus appears to cover and how Vespa results should be interpreted | Before broad corpus exploration |
| Topic map | Point to a small set of representative papers for a research area | When a question concerns agent memory or RAG |
| Harness feature map | Connect papers to a concrete Corvid Harness feature | When changing memory, search, context, or evidence handling |
| Paper anchor | Preserve one especially reusable paper-level finding | When a paper has influenced a design direction |
| Research question | Preserve an unresolved comparison or investigation | When designing experiments or revisiting a schema |

A stable key identifies a conceptual record. A new record with the same key should supersede the prior active record rather than create an uncontrolled duplicate.

## 6. Proposed data model

### 6.1 Minimum model for the first phase

Use the existing generic model with a convention such as:

```text
stable_key: papers.harness.memory-design
kind: fact
content: Relevant indexed papers: arXiv:2409.00872v2, 2605.11325v4, 2605.19952v1. Use when designing durable memory schemas, reflection, belief structure, or memory retrieval. These are research leads, not settled Corvid Harness decisions.
```

This works now because the current `MemoryRecord` already has stable-key replacement, bounded text, workspace scope, and deterministic lookup.

### 6.2 Typed paper-memory model for a later phase

When structured queries are needed, introduce a domain-facing model:

```python
@dataclass(frozen=True, slots=True)
class PaperMemoryWriteRequest:
    stable_key: str
    kind: MemoryKind
    content: str
    paper_ids: tuple[str, ...]
    topic_keys: tuple[str, ...] = ()
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    source_event_ids: tuple[UUID, ...] = ()
```

The corresponding read model could contain:

```python
@dataclass(frozen=True, slots=True)
class PaperMemoryRecord:
    memory_id: UUID
    stable_key: str
    paper_ids: tuple[str, ...]
    topic_keys: tuple[str, ...]
    kind: MemoryKind
    content: str
    scope: MemoryScope
    status: Literal["active", "superseded", "obsolete"]
    superseded_by: UUID | None
    source_event_ids: tuple[UUID, ...]
    valid_from: datetime | None
    valid_to: datetime | None
    created_at: datetime
```

This model deliberately excludes confidence, free-form tags, abstracts, embeddings, citation graphs, and per-paper relevance scores until a component consumes them.

## 7. Options

### Option A: Existing `AgentMemory` with conventions

Store paper IDs and use conditions in bounded content, with `papers.*`, `paper.*`, and `research.*` stable keys.

```mermaid
flowchart LR
    A[Paper-memory write] --> B[MemoryWriteRequest]
    B --> C[AgentMemory.write]
    C --> D[MemoryRecorded event]
    D --> E[AgentMemory.apply]
    E --> F[Active MemoryRecord]
    C --> G{Existing stable key?}
    G -- Yes --> H[MemorySuperseded event]
    H --> E
    G -- No --> F
```

**Pros:** no schema change; uses current persistence, replay, permissions, supersession, and search; low risk.  
**Cons:** paper IDs and topics are unstructured text; no direct paper-ID or topic filtering; no validation against Vespa; local search is lexical word overlap rather than semantic retrieval.

**Fit:** recommended immediately for the first small memory set.

### Option B: Typed `PaperMemoryService` over existing persistence

Expose a paper-specific API that accepts structured `paper_ids` and `topic_keys`, while adapting to or extending the generic memory persistence.

```mermaid
flowchart TD
    A[PaperMemoryService] --> B[Validate versioned paper IDs]
    B --> C[Write durable paper-memory record]
    C --> D[Generic event log and projection]
    D --> E[Lookup by stable key]
    D --> F[Lookup by paper ID]
    D --> G[Lookup by topic key]
    E --> H[Research workflow]
    F --> H
    G --> H
    H --> I[RetrievalService]
    I --> J[Vespa evidence]
```

Potential reads:

```text
search(query)
search(topic_key)
search(paper_id)
get_by_key(stable_key)
```

**Pros:** explicit domain boundary; structured paper references; generic memory remains reusable; can reuse event-log and supersession semantics.  
**Cons:** requires deciding how structured fields are persisted and replayed; adds a projection and API surface.

**Fit:** recommended next implementation stage after repeated paper-memory use demonstrates the need.

### Option C: First-class paper-memory events and projection

Add events such as `PaperMemoryRecorded` and `PaperMemorySuperseded`, carrying structured paper IDs and topics, with a dedicated projection.

```mermaid
flowchart LR
    A[PaperMemoryRecorded] --> B[Event log]
    C[PaperMemorySuperseded] --> B
    B --> D[PaperMemoryProjection]
    D --> E[Active paper memories]
    D --> F[Historical memory versions]
    E --> G[Paper ID and topic queries]
```

**Pros:** structured data survives replay; audit and export are clear; queries by paper and topic are direct.  
**Cons:** duplicates much of the generic memory lifecycle; requires event, replay, storage, permission, and test changes; premature if the set remains small.

**Fit:** use when paper-specific queries, auditing, or independent lifecycle semantics are requirements.

### Option D: Separate Vespa `paper_memory` schema

Index paper-memory records in Vespa with metadata and embeddings.

```mermaid
flowchart TD
    A[Authoritative paper-memory events] --> B[Projection or feed builder]
    B --> C[Vespa paper_memory schema]
    C --> D[Semantic paper-memory search]
    D --> E[Research workflow]
    A --> F[Replay and rebuild]
    F --> B
    G[Paper corpus in Vespa] --> H[Passage retrieval]
    H --> E
    C -. must not replace .-> G
```

**Pros:** semantic search and metadata filters at scale; can support large collections.  
**Cons:** introduces a second feed and ranking path; requires consistency between event log and Vespa; turns Vespa into a projection rather than the memory authority; unnecessary for a small set.

**Fit:** defer until local projection search is measured to be insufficient.

## 8. Recommended approach

### 8.1 Staged adoption

The recommended path deliberately adds structure only when a concrete reader needs it.

```mermaid
gantt
    title Paper-memory subsystem adoption
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
    section Current
    Existing AgentMemory conventions :done, conventions, 2026-08-15, 1d
    section Triggered by need
    Typed PaperMemoryService :service, after conventions, 7d
    First-class events and projection :events, after service, 10d
    Vespa paper_memory projection :vespa, after events, 14d
```

The durations are planning placeholders, not implementation commitments.

### Phase 1: Conventions, no subsystem code

Create the initial small set through the existing durable memory path:

- `papers.corpus.scope`
- `papers.corpus.coverage-limits`
- `papers.topic.agent-memory`
- `papers.topic.rag-retrieval`
- `papers.topic.agent-context`
- `papers.harness.memory-design`
- `papers.harness.search-design`
- `papers.harness.context-design`
- `papers.harness.evidence-design`
- `research.memory.atomic-vs-structured`

Use workspace scope, concise content, exact versioned arXiv IDs where relevant, and explicit wording that research findings are not automatically Corvid Harness decisions.

### Phase 2: Typed service seam

Add a `PaperMemoryService` only after a concrete caller needs structured paper-ID or topic lookup. Keep it behind the existing dependency-injection boundary in `src/corvid_harness/deps.py`, rather than constructing it in a skill.

The service should:

- validate basic paper-ID shape and version representation;
- write through the durable event path;
- preserve stable-key supersession;
- offer paper-ID and topic lookup;
- optionally call `RetrievalService` to enrich or inspect a referenced paper, but never copy full passages into memory by default.

### Phase 3: First-class persistence if justified

If the adapter cannot preserve structured metadata through replay cleanly, add paper-specific event payload fields or events. Add focused tests for:

- write and replay equivalence;
- same-key supersession;
- paper-ID lookup;
- topic lookup;
- workspace/session boundaries;
- validity windows;
- malformed or unversioned identifiers;
- Vespa-unavailable behavior.

The existing SQL event store can persist the events through its generic JSON payload at `src/corvid_harness/storage/models.py:29-37`; a separate SQL table is not initially necessary.

### Phase 4: Vespa projection only after measurement

Add a Vespa-backed projection only if the number of paper memories, query latency, or semantic discovery requirements exceed the local projection. The event log should remain authoritative; Vespa should be rebuildable from paper-memory events.

## 9. Provenance and trust

A paper memory should preserve at least:

- versioned paper IDs;
- a concise synthesis;
- why the memory is useful;
- the relevant harness feature or research question;
- source event IDs when the memory is extracted from an event batch.

The current generic model already has `source_event_ids`, but explicit writes may leave it empty by design. Do not invent synthetic provenance. A paper ID is source attribution to the corpus; it is not evidence that the memory's synthesis is correct.

A future extraction workflow should validate that cited paper IDs belong to the evidence it was given before writing a memory. An explicit user- or agent-authored paper memory does not have the same evidence-batch validation path.

## 10. Open questions

1. Should paper memories be authored only explicitly, or may a later workflow extract them from research sessions?
2. Should paper IDs be required for every `papers.*` record, or may corpus orientation memories remain corpus-level summaries?
3. Should topic keys be a controlled vocabulary, or remain stable-key namespaces until topic lookup is implemented?
4. Should a paper-memory record point to one version only, or support a deliberate family of versions?
5. What is the threshold at which lexical local lookup is inadequate and Vespa projection search is justified?
6. Should paper-memory permissions be distinct from generic `agent_memory`, or should a paper-memory service be granted through the same permission boundary?
7. How should conflicting paper memories be represented when different papers support incompatible design directions?

## 11. Decision proposal

Adopt **Option A now** and reserve **Option B** as the intended subsystem boundary. Do not add paper-specific events, a second database, or a Vespa memory schema yet.

This approach gives the harness useful durable research pointers immediately while preserving the existing architecture:

```text
Vespa: paper and passage retrieval
        ↓
Research workflow: interpretation and selection
        ↓
AgentMemory now / PaperMemoryService later
        ↓
Small durable paper-memory records
```

The implementation boundary should be revisited when one of these concrete needs appears:

- query memories directly by paper ID;
- query memories by topic key;
- audit or export structured paper references;
- validate cited papers automatically;
- scale beyond the current bounded local projection;
- ingest memories from research-session evidence with provenance.

## 12. Phase 2 as built (2026-08-16)

`PaperMemoryService` (`src/corvid_harness/blackboard/paper_memory.py`) and the `paper_memory`
skill (`src/corvid_harness/skills/system_skills/paper_memory/`).

### What triggered it

Not volume. The log held exactly one `papers.*` record when this was built
(`papers.harness.test_time_tuning`, behind `docs/20250110-ttt-embed-design-exploration.md`)
out of 9 `memory_recorded` events. What fired were two of §11's triggers, both created by
adding a recall step to the head of `paper_to_implementation` (`SKILL.md` step 1): querying by
paper ID, and querying by topic key. Both are things word overlap cannot do — an id is a
single token a lexical score cannot separate from a near-miss, and `AgentMemory.search`
truncates at `memory_max_hits`, so a namespace listing can come back silently short.

The service exists to make that recall step answerable. Without it the step would call
`remember`, get an unranked eight-record sample of the whole workspace, and tell the model
nothing about whether this paper has been read before.

### The three decisions

**Structured fields are derived, not stored.** `MemoryRecorded` is unchanged and no migration
was needed. `write()` renders validated ids into content as `arXiv:<id> — <content>`, and the
read path parses them back out with `_RENDERED_ID`. Topic keys come from the stable key's
segments. This is §8.3's condition met rather than escalated: the adapter *does* preserve
structured metadata through replay, so no paper-specific event fields were added.

The cost is that the write path is load-bearing for the read path. A record written straight
through `remember` under a `papers.*` key is still found by namespace and topic, but its ids
are found only if the prose happens to spell them in the canonical form. That is why step 7 of
the workflow now says to pass `paper_ids` rather than only writing them into the sentence.

**The service writes, with validation.** A `stable_key` outside `papers.` and an unversioned
or malformed arXiv id are both rejected before anything is published. `AgentMemory.write`
still owns the char limit, the `MemoryRecorded` publish, and stable-key supersession — the
service adds validation and rendering and delegates the rest.

**§10.6 answered: no separate permission.** `SkillBlackboard.paper_memory` resolves through
`_view("agent_memory", "paper_memory")`, so the existing `agent_memory` grant covers both.
These are the same records in the same event stream; a manifest that could write them through
one name and not the other would be claiming a boundary that does not exist.

### Deviations from this document

- **§6.2's flat `PaperMemoryRecord`** duplicated all thirteen `MemoryRecord` fields. It was
  written before the derive-from-content decision. As built the record wraps a `MemoryRecord`
  and carries `paper_ids` and `topic_keys` beside it.
- **§8.2's `deps.py` field.** The service reaches skills through `Blackboard`, which is where
  the permission gate lives. A `Deps` field would have needed a second gate for no gain; §8.2's
  actual constraint, "rather than constructing it in a skill", is met.
- **§8.2's optional `RetrievalService` call.** Skipped. Nothing checks that a cited paper is in
  the corpus. `CorpusManifest` (`documents/manifest.py`) is the upgrade path if a lead citing an
  uningested paper turns out to be a real failure rather than a legitimate forward reference.
- **§7's `search(query)`.** Not exposed. `remember` already ranks by word overlap, and two
  lexical search surfaces over the same records would be one too many.

### Amended after the first live run (2026-08-16)

Topic matching was segment equality, which is what the manifest asks for and not what a model
supplies. The end-to-end pass sent `test-time optimisation query embeddings retrieval` and got
nothing back for a paper held under `papers.harness.test_time_tuning`, then wrote a second
record beside the first. `_topic_matches` now takes one shared word as a match, which costs an
occasional lead the caller reads and discards, against silently losing one. §10.3 stays open —
this makes the namespace forgiving, not controlled.

### Still open

§10's other six questions are untouched. The one this build brushes against is §10.2 (must
every `papers.*` record cite a paper): as built, no — `paper_ids` defaults to empty, so a
corpus-orientation memory remains a corpus-level summary. Phase 3 and Phase 4 stay deferred on
their original terms; one paper memory is not scale.
