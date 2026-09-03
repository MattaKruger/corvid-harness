# arXiv → Vespa Embedding Work: Harness Handover

## Purpose

This document hands off the current design boundary for adding an arXiv-to-Vespa semantic retrieval pipeline to `corvid-harness`.

The repository currently provides the agent runtime. It does **not** yet provide arXiv acquisition, document parsing, embeddings, Vespa indexing, retrieval, or evaluation.

## Current implementation boundary

Implemented in the current harness:

- PydanticAI agent construction through `build_agent(deps)`.
- Generic filesystem and shell capabilities from `pydantic-ai-harness`.
- An append-only event log and ordered event projections.
- Blackboard memory and durable-state repositories.
- Deferred, progressively disclosed skills.
- Optional sub-agent delegation.
- Workspace context-map distillation and bounded reinjection.
- In-memory or SQL-backed event persistence.

Not implemented:

- arXiv acquisition.
- PDF or LaTeX parsing.
- Document/chunk repositories.
- Embedding generation.
- Vespa schema or deployment.
- Vespa feeding.
- Vector or lexical retrieval.
- Retrieval evaluation.
- Document-specific persistence.

The future storage boundary is explicitly identified in `docs/20260809-feature-2-blackboard-postgres.md:39-41`: document sources, chunks, context maps, and embeddings need separate storage seams. The approved context-map design excludes semantic or cross-corpus retrieval and embeddings at `docs/superpowers/specs/2026-08-10-context-map-design.md:31-37`.

## Architectural fit

Add the arXiv/Vespa pipeline as domain infrastructure around the existing harness. Do not embed it into the event spine or make the current `ContextMap` a retrieval index.

The current composition path is:

```text
make_deps(workspace)
        ↓
Deps
        ↓
build_agent(deps)
        ↓
Agent[Deps, str]
```

`Deps` is the single dependency-injection seam at `src/corvid_harness/deps.py:27-47`. New document, embedding, and Vespa services should be assembled there rather than constructed inside tools or skills.

A likely future shape is:

```text
make_deps(workspace)
        ↓
Deps(
    event bus,
    blackboard,
    document repository,
    embedding service,
    Vespa client,
    ingestion configuration,
)
        ↓
build_agent(deps)
        ↓
skills / retrieval tools
```

The agent should not directly own ingestion loops, parser implementations, or Vespa HTTP calls. Those belong behind focused services and repositories.

## Recommended domain decomposition

### 1. Corpus manifest

Record the intended arXiv snapshot and processing state:

```text
paper ID
paper version
title
authors
categories
submission date
source URL
 download status
parser status
embedding status
Vespa feed status
```

Use stable versioned identifiers such as `2301.01234v2`. A corpus manifest can initially be JSONL or database-backed. Do not encode bulk corpus state as one large event payload.

Suggested future module:

```text
src/corvid_harness/documents/manifest.py
```

### 2. Document source repository

Own downloaded artifacts and parser outputs:

```text
arXiv metadata
source tarball
PDF
raw text
parser output
parse diagnostics
```

Suggested interface:

```python
class DocumentSourceRepo(Protocol):
    async def upsert_source(...): ...
    async def get_source(...): ...
    async def record_parse_result(...): ...
```

The existing architecture states that future document sources and chunks should use stable source identifiers and be persisted separately from event payloads in `docs/20260809-feature-2-blackboard-postgres.md:126-135`.

### 3. Parser and normalizer

Keep parsing independent from Vespa and embeddings. A practical fallback chain is:

```text
LaTeX source
    ↓ if unavailable or parsing fails
PDF extraction
    ↓ if extraction fails
metadata-only document
```

Produce a normalized internal model containing:

```text
paper_id
version
title
abstract
authors
categories
sections
references
parser name and version
```

Record parsing failures as structured diagnostics rather than silently omitting papers.

Suggested modules:

```text
src/corvid_harness/documents/models.py
src/corvid_harness/documents/parsers/
src/corvid_harness/documents/normalization.py
```

### 4. Chunk repository and chunker

Chunking is the transformation between parsed documents and embeddings. A chunk record should include:

```text
chunk_id
paper_id
version
ordinal
title
abstract
section_path
text
token_count
parser_version
chunking_version
```

Start with section-aware chunks. A useful embedding input template is:

```text
Title: ...
Section: ...
Content: ...
```

Version chunking configuration because changing boundaries invalidates embeddings and Vespa documents.

Suggested module:

```text
src/corvid_harness/documents/chunking.py
```

## Embedding service

The current repository has no embedding abstraction. The rewrite design already identifies the need to consolidate embedding stacks behind one `Embedder` interface at `docs/20260808-harness-rewrite-on-pydantic-ai.md:263-270`.

Proposed interface:

```python
class Embedder(Protocol):
    model_name: str
    dimension: int

    async def embed_documents(self, texts: Sequence[str]) -> list[Embedding]: ...
    async def embed_query(self, text: str) -> Embedding: ...
```

Embedding provenance should include:

```text
model name and revision
dimension
normalization flag
input-template version
created timestamp
```

Do not store vectors in `MemoryRepo`, durable agent state, or ordinary event payloads. Embeddings are bulk data and should be owned by a document/embedding repository.

Suggested modules:

```text
src/corvid_harness/embeddings/base.py
src/corvid_harness/embeddings/providers.py
src/corvid_harness/embeddings/repository.py
```

## Vespa integration

Put Vespa behind a client or index interface:

```python
class VespaIndex(Protocol):
    async def feed_chunks(self, chunks: Sequence[IndexedChunk]) -> FeedReport: ...

    async def search(
        self,
        query: str,
        *,
        embedding: Sequence[float] | None = None,
        filters: QueryFilters | None = None,
        top_k: int = 20,
    ) -> list[SearchHit]: ...
```

Implemented layout:

```text
src/corvid_harness/vespa/
    client.py           VespaIndex protocol + HttpVespaIndex (feed + query)
    models.py           IndexedChunk / SearchHit / PaperResult / FeedReport
    deploy.py           zips app/ and POSTs it to the config server
    app/
        services.xml
        hosts.xml
        schemas/
            paper_chunk.sd
```

Ranking profiles live inside `paper_chunk.sd` as `rank-profile` blocks. An earlier draft of
this document put them in a sibling `ranking/hybrid_profile.sd`; Vespa has no such file.

The initial Vespa document should represent one chunk. Paper-level grouping can happen in result aggregation.

The schema should support:

- `paper_id`.
- `version`.
- `chunk_id`.
- `title`.
- `abstract`.
- `authors`.
- `categories`.
- `section_path`.
- `chunk_text`.
- Publication date.
- Filterable attributes.
- An embedding tensor.
- Summary fields.

## Event-log integration

The event log should record lifecycle and status signals, not documents or vectors.

Suitable future events include:

```text
CorpusSnapshotCreated
DocumentDiscovered
DocumentDownloaded
DocumentParsed
ChunkingCompleted
EmbeddingCompleted
VespaFeedCompleted
VespaFeedFailed
RetrievalEvaluated
```

Events should contain small identifiers and status metadata:

```text
paper_id
version
chunking_version
embedding_model
count
status
error summary
artifact location
```

`EventBus.publish` is the only event write path. It appends to the store and dispatches the envelope to projections under a lock, as implemented in `src/corvid_harness/events/bus.py:49-65`.

Bulk document content and embeddings must remain in their focused repositories. Publish only small signals through the event log so ingestion remains observable and resumable without making the log a bulk data store.

## Skills and agent-facing operations

Project-local skills are discovered under:

```text
<workspace>/corvid-harness/skills/
```

`SkillRegistry` discovers `*/SKILL.md` deterministically with system-first, project-second precedence at `src/corvid_harness/skills/registry.py:70-111`.

The skill catalog is deferred until the model calls:

```text
load_capability("skills")
```

This is implemented by `src/corvid_harness/skills/capability.py:73-92`.

`search_papers` ships as a **system** skill rather than a project-local one, because it is
wired to a service on `Deps` and travels with the code that owns it:

```text
src/corvid_harness/skills/system_skills/search_papers/
    SKILL.md
    skill.py
```

Project-local skills still live under `<workspace>/corvid-harness/skills/`. An earlier draft of
this document printed that path with stray spaces (`de v erino/`) and then a second broken
variant while trying to correct itself; neither is a path.

`ingest_arxiv` was considered and left out: ingestion is a terminal command
(`corvid-harness-ingest`), and giving the model a tool that downloads a few hundred PDFs is a
budget hazard with no matching benefit. `evaluate_retrieval` is likewise a script
(`evaluation/run.py`), not a tool.

Skills should be thin agent-facing adapters. Deterministic ingestion, parsing, embedding, feeding, and evaluation should remain callable as ordinary Python services independently of the agent.

## Delegation fit

The bundled `delegate_task` skill can delegate isolated analysis to personas such as `researcher`, `planner`, `code-reviewer`, `diagnoser`, and `summarizer`.

It runs a separate minimal PydanticAI agent and returns structured `status`, `summary`, and `artifacts`; see `src/corvid_harness/skills/system_skills/delegate_task/skill.py:49-52` and `:162-170`.

Good delegation boundaries:

- Researcher: compare arXiv acquisition and parsing options.
- Planner: design ingestion state transitions.
- Code-reviewer: review Vespa schemas and ranking profiles.
- Diagnoser: investigate parser or feed failures.
- Summarizer: compress evaluation reports.

The delegated agent does not currently receive the primary agent's full harness capabilities. It should initially support analysis and review, not act as the ingestion engine.

## Context-map relationship

`ContextMap` is a workspace-orientation mechanism, not a paper retrieval system. It selects bounded evidence from the event log, distills observations, persists `ContextMapDistilled`, and reinjects a bounded `<context-map>` block before a primary run.

Its evidence is capped at 50 events and 20,000 characters in `src/corvid_harness/context_map.py:37-39`, and its output is capped at 32 unique observations in `src/corvid_harness/context_map.py:51-61`.

Do not use it for:

- storing paper chunks;
- storing embeddings;
- semantic retrieval;
- maintaining a corpus index;
- replacing Vespa.

A valid relationship is:

```text
Vespa search results
        ↓
agent/tool result
        ↓
small event or blackboard summary
        ↓
ContextMap may distill workspace-level facts
```

For example, it may remember the active corpus snapshot, embedding model, or last feed failure. It should not retain the retrieved corpus itself.

## Proposed end-to-end architecture

```text
                    arXiv API / dataset
                              ↓
                       Corpus manifest
                              ↓
                    Source repository
                    PDF / LaTeX / metadata
                              ↓
                    Parser + normalizer
                              ↓
                      Chunk repository
                              ↓
                          Embedder
                              ↓
                      Vespa feed client
                              ↓
                 Vespa: ANN + BM25 + ranking
                              ↓
                     Retrieval service
                              ↓
                       Agent skill / API

Every lifecycle transition publishes small status events through EventBus.
```

## Suggested implementation phases

### Phase 1: Service seams and local models

Add document, embedding, and Vespa interfaces without adding agent tools:

```text
src/corvid_harness/documents/models.py
src/corvid_harness/documents/manifest.py
src/corvid_harness/documents/repository.py
src/corvid_harness/embeddings/base.py
src/corvid_harness/vespa/client.py
```

Use in-memory implementations and focused tests first.

### Phase 2: Corpus acquisition

Implement:

- arXiv metadata retrieval;
- fixed corpus manifests;
- source download and cache;
- retry and failure recording;
- version policy.

Start with metadata and abstracts if full-text acquisition is not stable.

### Phase 3: Parsing and chunking

Implement LaTeX parsing, PDF fallback, normalization, section-aware chunking, chunk versioning, and parser-quality reports.

### Phase 4: Embedding and feed

Implement one embedding provider, an embedding cache, batch generation, the Vespa schema, feed batching, idempotent document IDs, and feed-status events.

A stable document ID can be based on:

```text
paper_id + version + chunk_id
```

### Phase 5: Retrieval

Implement dense nearest-neighbor retrieval, BM25, hybrid ranking, paper-level grouping, metadata filters, and result provenance.

Expose retrieval through a service before adding a `search_papers` skill.

### Phase 6: Evaluation

Add fixed benchmark artifacts such as:

```text
evaluation/queries.jsonl
evaluation/qrels.jsonl
evaluation/run_dense.jsonl
evaluation/run_bm25.jsonl
evaluation/run_hybrid.jsonl
```

Measure Recall@k, MRR, nDCG, paper-level success, chunk-level success, latency, feed throughput, and index/resource size.

### Phase 7: Agent integration

Add bounded skills such as:

```text
ingest_arxiv
search_papers
inspect_paper
evaluate_retrieval
```

Use the existing deferred skill mechanism so the base prompt does not expose every schema on every run.

## First concrete experiment

The smallest experiment aligned with the current harness is:

```text
1. Retrieve a fixed set of arXiv metadata and abstracts.
2. Store them in a domain repository, not the event log.
3. Create one chunk per abstract.
4. Generate embeddings.
5. Feed chunks into Vespa.
6. Compare BM25, dense, and hybrid retrieval.
7. Expose search through one project-local skill.
8. Publish only ingestion and search status events.
```

This avoids prematurely solving PDF parsing, full-text chunking, background orchestration, and complex sub-agent behavior.

## Constraints for the next session

1. Do not put embeddings in blackboard memory or event payloads.
2. Do not make `ContextMap` the retrieval index.
3. Use `Deps` for service injection.
4. Keep Vespa behind a client/repository interface.
5. Keep ingestion deterministic and independently runnable from the agent.
6. Use skills only as agent-facing adapters.
7. Version parsing, chunking, and embedding configurations.
8. Make corpus snapshots reproducible.
9. Publish small lifecycle events through `EventBus`.
10. Start with abstracts before full-text parsing if scope needs control.

## Suggested next-session objective

> Design and implement the domain seams for an arXiv abstract-to-Vespa pipeline in `src/corvid_harness`, using `Deps` for injection, separate repositories for documents and embeddings, a Vespa client abstraction, and small event-log status signals without modifying the existing context-map semantics.
