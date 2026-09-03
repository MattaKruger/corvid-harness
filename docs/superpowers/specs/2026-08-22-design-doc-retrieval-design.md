# Design-Doc Retrieval: the `docs/` corpus through the arXiv pipeline

**Date:** 2026-08-22
**Status:** Phase 1 landed 2026-08-22 (branch `design-doc-retrieval`). Phase 2 not started.
**Scope:** Phase 1 (working retrieval) and Phase 2 (evaluation), specified separately
**Supersedes:** nothing

Hybrid BM25 + dense retrieval over this repository's 67 markdown design documents, served
to the agent mid-session and to a human by hand, with decision lineage derived from
filenames. It reuses the existing arXiv retrieval pipeline by parameterising the corpus
rather than duplicating the stack.

This document will itself be ingested by the system it specifies.

## What exists and where it stops

The retrieval pipeline is complete and pointed at arXiv papers.

* `documents/` fetches from the arXiv Atom API, downloads PDFs, extracts with
  `pymupdf4llm`, and chunks section-aware at 2400 characters with 200 of overlap
  (`documents/chunking.py:20-31`).
* `embeddings/base.py:24-40` is the one `Embedder` seam, with a deliberate
  document/query split, served by a host-external vLLM process
  (`config.py:72-74`) at 1024 dimensions (`config.py:76-80`).
* `vespa/app/schemas/paper_chunk.sd` declares one document type with `bm25`, `dense`, and
  `hybrid` rank profiles, the hybrid weights at 0.4/0.6 and marked as calibration points
  (`paper_chunk.sd:102-111`).
* `retrieval.py:27-72` is `RetrievalService`, forty lines owning two decisions: which rank
  profile a mode maps to, and whether a query needs a vector. `mode="bm25"` skips
  `embed_query` entirely (`retrieval.py:69-70`).
* `retrieval_evaluation/` runs a snapshot-bound benchmark with pooled candidates and a
  human labelling packet.
* `search_papers` and `read_paper` are formatting adapters over the service.

Where it stops: every identity and metadata assumption is paper-shaped.
`_DOCUMENT_TYPE = "paper_chunk"` is a module constant read in three places
(`vespa/client.py:33`, used by `_document_url`, `build_query_body`, and
`document_count`), the grouping clause keys on `paper_id`, and `PaperResult.from_group`
reads that field name off the response. Nothing in the pipeline can address a second
corpus.

## Corpus facts

67 markdown files, 133,840 words, 1.08 MB, roughly 180k tokens. Largest single document
6,034 words. At the existing chunk size that is approximately 350-400 chunks, so the index
is trivial and one ingest run is a few hundred embedding calls.

No document carries YAML frontmatter; every one opens with an H1. Filenames carry both a
date and a topic slug, and the slugs cluster: 7 `context-map-*`, 4
`dreaming-consolidation-*`, 4 `history-compaction-*`, 3 `fast-probe-*`, 2 `ttt-embed-*`.
136 lines across the corpus mention supersession, replacement, or deprecation in prose.

## Decision 1 — a second schema, and the existing service parameterised

**Rejected: docs into `paper_chunk` tagged `categories=["design-doc"]`.** It needs no new
schema and `QueryFilters.categories` already exists, so it is the cheapest option
available. It is wrong on correctness, not on taste: an unfiltered `search_papers` would
return design documents mixed into the paper corpus that the research harness measures
against, and `retrieval_evaluation`'s snapshots would straddle two corpora with one
fingerprint.

**Rejected: a parallel stack.** A `DocRetrievalService`, `vespa/doc_client.py`, and
`docs_evaluation/` carries zero risk to the arXiv path and roughly 600 lines of near-copy.
This repository's stated policy is one seam and one path, and `RetrievalService`'s two
decisions are already corpus-neutral.

**Chosen: a `CorpusSpec` threaded as a defaulted argument.** One new file,
`vespa/corpus.py`:

```python
@dataclass(frozen=True, slots=True)
class CorpusSpec[R]:
    document_type: str   # "paper_chunk" | "design_doc"
    id_field: str        # "paper_id" | "doc_id"
    result: type[R]      # PaperResult | DocResult
```

Two module constants, `PAPERS` and `DESIGN_DOCS`. A frozen slotted dataclass because it is
in-process wiring that crosses no serialization boundary, per this repository's split
between validated records and wiring values. PEP 695 generic, so
`RetrievalService[PaperResult]` and `RetrievalService[DocResult]` are distinct types rather
than a union.

Threaded as `corpus: CorpusSpec = PAPERS` at three sites, so every existing call site and
test is unchanged:

* `HttpVespaIndex(base_url, *, corpus=PAPERS)` replaces the three `_DOCUMENT_TYPE` reads.
* `build_query_body(..., corpus=PAPERS)` for the `select ... from` clause and the
  `group(...)` key.
* `VespaIndex` becomes `VespaIndex[R]` and `RetrievalService` becomes
  `RetrievalService[R]`, both unchanged in body.

`Deps` gains `doc_retrieval: RetrievalService[DocResult]` alongside `retrieval`, assembled
in `make_deps` and lazy on the same grounds already stated there (`deps.py:100-101`).

**Two embedder instances, not one.** `VllmEmbedder._QUERY_INSTRUCTION`
(`embeddings/vllm.py:24-27`) reads "Given a research question, retrieve passages from
scientific papers that answer it". Qwen3-Embedding is instruction-aware, which is the whole
reason that constant exists, so sending design-document queries through a
scientific-paper instruction costs retrieval quality for no benefit. `VllmEmbedder` gains
`query_instruction: str = _QUERY_INSTRUCTION`, and `make_deps` builds a second instance with
a design-document instruction. Same model, same width, same server; different task prefix.

Only the query side is affected. `embed_documents` sends raw text, so this changes no stored
vector and invalidates nothing. `INPUT_TEMPLATE_VERSION` is consumed by the evaluation
snapshot fingerprint (`retrieval_evaluation/snapshot.py:14,55`), which will need to record
the per-instance instruction in Phase 2.
`SkillContext` gains the matching field (`skills/context.py:65`).

Roughly 25 lines changed in existing code, no public renames, and no re-index of the arXiv
corpus. One private rename: `_paper_groups` (`vespa/client.py:130`) becomes `_result_groups`,
one call site. Its body already matches on the `grouplist:` prefix rather than
`grouplist:paper_id`, so only the name and docstring move.

**Two result models, not one.** Papers carry authors, categories, and a version; documents
carry topic, date, and lineage. One model serving both means a `dict[str, Any]` crossing an
internal boundary, which this repository forbids. Both expose
`from_group(group, *, rank_profile, id_field)`, which is the contract `CorpusSpec.result`
is typed against.

`QueryFilters` gets a `clauses() -> tuple[str, ...]` method, and `DocFilters` its own, so
`_filter_clause` joins fragments and stops knowing field names. `DocFilters` carries
`topic_slug` and `include_superseded`, which is where lineage pays off at query time.

## Decision 2 — lineage from filenames

Two separate signals, because they answer different questions and only one of them can be
derived honestly from a filename.

**`topic_slug` clusters related documents.** The first two hyphen-separated tokens after the
date prefix. `context-map-cartographer-design`, `context-map-evictor-design`, and
`context-map-fifo-evidence-cap-followup` all yield `context-map`; `ttt-embed-design` and
`ttt-embed-design-exploration` both yield `ttt-embed`. No role-suffix stoplist and no
parsing of document kind, because supersession no longer depends on the slug.

**`superseded` comes from a declaration, not a heuristic.** These documents already carry a
structured convention in their headers:

```
**Status:** Superseded 2026-08-21
**Superseded by:** `docs/superpowers/plans/2026-08-20-context-map-cartographer-implementation.md`
**Supersedes:** The duplicate-call portions of `docs/20260809-control-plane.md`
```

A document is superseded when it carries a `**Superseded by:**` header line, or when another
document's `**Supersedes:**` line names its path. Anchored to the header-field form at the
start of a line, which is what separates the real declarations from the several dozen
incidental uses of the word inside code samples in
`20260815-mindmemos-memory-layer-spec.md`.

This is stated metadata rather than inference, so it is exact where it fires. Ingest reads
declarations in one pass and assigns flags in a second; 67 files makes that free.

**Rejected: YAML frontmatter on all 67.** Exact and deterministic, at the cost of touching
every artifact in `docs/` and a graph that silently rots whenever a new document omits it.
The header-field convention above already provides the same information where it matters,
without the diff.

**Rejected: marking every document in a cluster except the newest as superseded.** This was
the original decision and it is wrong. A design document and its implementation plan share a
topic and a date and neither supersedes the other, so cluster position would flag roughly
half the corpus falsely.

**Rejected: an offline LLM pass writing a lineage graph.** Catches supersession stated in
running prose rather than in a header, at the cost of being inferred, going stale, and
needing a re-run trigger.

**Known miss.** Supersession stated only in body prose is not detected.
`20260816-ttt-embed-design.md` says "This document supersedes it" in a paragraph rather than
a header field, so `20250110-ttt-embed-design-exploration.md` will not be flagged. Accepted:
`topic_slug` still clusters the two together and `doc_date` orders them, so the reader sees
both and their dates.

## Schema

`vespa/app/schemas/design_doc.sd`, mirroring `paper_chunk.sd` with the same three rank
profiles. `deploy.py:package()` zips all of `app/`, so the new file needs no deploy change.
One added line in the `<documents>` clause of `services.xml:17-19`.

Fields, with the arXiv schema's indexing choices unless noted:

| field | type | indexing |
|---|---|---|
| `chunk_id` | string | summary, attribute |
| `doc_id` | string | summary, attribute, fast-search |
| `ordinal` | int | summary, attribute |
| `title` | string | summary, index, enable-bm25 |
| `rel_path` | string | summary, attribute |
| `topic_slug` | string | summary, attribute, fast-search |
| `doc_date` | long | summary, attribute (epoch seconds, as `published` is) |
| `superseded` | bool | summary, attribute |
| `section_path` | string | summary, index, enable-bm25 |
| `chunk_text` | string | summary, index, enable-bm25 |
| `parser_version` | string | summary, attribute |
| `chunking_version` | string | summary, attribute |
| `embedding` | tensor<float>(x[1024]) | attribute, index, angular, hnsw |

Three deliberate deltas from `paper_chunk.sd`:

1. **`section_path` is indexed with BM25 and joins the `default` fieldset.** A markdown
   header path ("Event-spine invariants > Projections") is query-matching text; a paper's
   "3.2 Method" is not, which is why it is attribute-only there.
2. **No `version` field.** Documents have no versions, so `group(doc_id)` is genuinely
   unique and the collapse caveat recorded at `vespa/models.py:158-160` does not carry
   over.
3. **The lineage fields**, which have no analogue in the paper schema.

Hybrid weights start at the same 0.4/0.6 with the same comment that they are calibration
points. There is no measurement for this corpus and inventing one would be worse than
inheriting a documented guess.

**Content cluster wart.** The new document type joins `content id="papers"`
(`services.xml:15`), so a cluster named "papers" will hold design documents. Renaming the
cluster is destructive in Vespa and would cost a full re-ingest of the arXiv corpus,
including its embedding calls. Not worth it. Recorded here rather than fixed.

## Ingest and lineage derivation

**No new markdown parser.** `parsing.py:52` already exposes `split_sections(markdown) ->
list[Section]`, a general heading splitter that tracks nesting into `Method > Training` paths,
plus `drop_shared_root` for stripping a title heading every section shares. It is public and
generically named because `pymupdf4llm` emits markdown, so the paper path has been parsing
markdown headings all along. Writing a second one would reimplement tested code.

Two of its constants are tuned for papers and would silently damage design documents:

* `_MIN_SECTION_CHARS = 120` (`parsing.py:40`) drops any section shorter than that. A design
  document's `## Decision` section is frequently two lines, and dropping the decision from a
  decision record is the worst failure this feature could have.
* `_EXCLUDED` (`parsing.py:35-37`) drops `references`, `bibliography`, `acknowledgements`, and
  `appendix` sections, which retrieve badly in papers and carry real content here.

So `split_sections` gains `min_chars: int = _MIN_SECTION_CHARS` and
`exclude: re.Pattern[str] | None = _EXCLUDED`. Defaults preserve the paper path exactly. The
document path passes `min_chars=1, exclude=None`.

`ParsedDocument` is **not** reused. Its `paper_id`/`version` fields would have to be filled
with a document path and a zero, and its `degraded`/`diagnostic` machinery exists because PDF
extraction fails in interesting ways. Reading a local markdown file does not: the worst case
is a file with no headings, which `split_sections` already emits as one `Front Matter`
section. The document chunker consumes `list[Section]` directly and there is no wrapper model.

* **`documents/design_docs.py`** — `DocChunk`, `DesignDocMetadata` (`doc_id` from the path
  stem, `title` from the H1, `doc_date` and `topic_slug` from the filename, `rel_path`,
  `superseded`), the supersession scan, `chunk_design_doc`, `doc_embedding_input`, and both
  `DOC_PARSER_VERSION` and `DOC_CHUNKING_VERSION`. The two version constants are separate
  from `PARSER_VERSION`/`CHUNKING_VERSION` so bumping the PDF path does not invalidate
  document vectors, or the reverse.
* **`documents/ingest_docs.py`** plus a `corvid-harness-ingest-docs` entry point, separate from
  `ingest.py` rather than branching it: no fetch, no download, no PDF extraction.

**Its own `embedding_input`, duplicating a one-line function.** Not laziness: the template
is part of the embedding contract and is versioned under `DOC_CHUNKING_VERSION`, so sharing
it would mean a change to one corpus's contract invalidating the other's stored vectors.

**No manifest.** `CorpusManifest` exists for resumability across network fetches and
expensive PDF extraction. Walking 67 local files costs seconds. A `ponytail:` comment names
the ceiling: content-hash skipping once the corpus outgrows a few hundred files.

**One gap closed without disturbing the paper corpus.** `_split` breaks on `\n\n`
(`documents/chunking.py:50`), which cuts inside fenced code blocks. These documents are full
of them. Phase 1 adds `_split(text, *, fences: bool = False)`, and the document chunker is
the only caller passing `True`. Defaulted off, so paper chunk boundaries do not move,
`CHUNKING_VERSION` is not bumped, and the arXiv corpus is not re-ingested. A test asserts a
document chunk never carries an unbalanced fence.

A flag with two real callers, not a speculative one. The alternative was duplicating twenty
lines of splitter into `design_docs.py`, which buys nothing here: unlike `embedding_input`,
`_split` is not part of a per-corpus versioned contract.

## Events

The existing event family is reused. No new event types, one hierarchy, one registry.

`DocumentsParsed(parser="markdown", ...)`, `ChunksEmbedded`, `VespaFeedCompleted`, and
`VespaFeedFailed` fit their existing payloads as-is (`events/base.py:279-306`).
`DocumentsFetched` is skipped; there is no fetch step. `CorpusSnapshotCreated` is skipped
for ingest; its `paper_count` field belongs to the evaluation harness.

One change: a `corpus: str = "papers"` field on those four events. Two ingest runs currently
publish indistinguishable events, and a log that cannot answer which corpus was fed is a
degraded log. The default keeps replay of existing logs valid.

## Skills

**One skill.** `search_docs(query, mode, topic, include_superseded, top_k)`, a formatting
adapter as thin as `search_papers/skill.py`, rendering title, date, `rel_path`, a superseded
marker, and two passages per document.

**No `read_doc`.** `read_paper` earns its place because a PDF is not a readable workspace
file. A markdown document is, and the framework `FileSystem` capability already reads it.
`search_docs` returns `rel_path` and its render tells the model to read that path.

## Evaluation (Phase 2)

`retrieval_evaluation` is paper-named (`RankedPaper`, `paper_count`) and
`retrieval_evaluation/snapshot.py:18` hardcodes the `paper_chunk.sd` path for its
fingerprint. Threading `CorpusSpec` through it requires a rename across the package, so it
is a separate phase rather than bundled into the working system.

An argument for doing it, which inverts the expected order: the arXiv corpus still has no
qrels (`docs/handover/2026-08-14-retrieval-pipeline-state.md:59-73`), so the harness has
never produced a real number for papers either. The repository owner is the domain expert
on these design documents. Labelling 20 document queries is an evening; labelling 20 arXiv
IR queries is not. The docs corpus is the cheaper place to earn the harness's first
measurement, and once it exists the 0.4/0.6 hybrid weights stop being a guess for both
corpora.

## Assumptions and limitations

1. **Two host services for a mid-session query.** The agent consuming `search_docs` needs
   Vespa up (`compose.yaml:25`) and the host vLLM process up (`config.py:72-74`), the
   latter started by hand outside this project. A catalog-plus-grep design needing neither
   was considered and not chosen; this is the accepted cost of hybrid retrieval.
2. **Corpus size sits where dense retrieval helps least.** At roughly 180k tokens this
   corpus falls in the small bucket of arXiv:2506.05690's scaling analysis, where flat RAG
   is strongest and the dense advantage over BM25 is thinnest. Phase 2 is what would
   measure whether the dense half earns its infrastructure.
3. **Global questions remain unserved.** "What did we decide about the event bus across all
   documents" is query-focused summarization, which arXiv:2404.16130 shows chunk-similarity
   retrieval structurally cannot answer. The superseded flag narrows the candidate set; it
   does not synthesize across one.
4. **Lineage is a filename convention.** A document named outside the `YYYYMMDD-slug` or
   `YYYY-MM-DD-slug` pattern clusters alone and is never marked superseded. Both patterns
   are present in `docs/` today and both are handled.
5. **No staleness detection.** The index reflects the last ingest run. Nothing notices a
   document edited afterwards. Re-running ingest is the fix, and it takes seconds plus
   embedding calls.

## Verification

Unit tests, none needing Vespa running, which is what `build_query_body` was split out for:

* Paper YQL byte-identical under the defaulted `corpus` argument. This is the regression
  that matters.
* Document YQL for all three rank profiles, including the `DocFilters` clauses.
* `DocResult.from_group` against a captured grouping payload.
* Markdown headers to `Section`, including nested header paths.
* Lineage clustering asserted against the real `docs/` filenames.
* A chunk never carries an unbalanced code fence.

`search_docs` driven through `agent.override(model=FunctionModel(...))`, never `TestModel`.
Ingest asserts on the published event sequence, since the behaviour is event-sourced.

Then `uv run ruff check .` clean, `uv run ty check src` at zero, and the real path: Vespa
up, host vLLM up, `python -m corvid_harness.vespa.deploy`, `corvid-harness-ingest-docs`, and a TUI
turn where the agent answers a design question by calling `search_docs`.

## Phasing

**Phase 1 — working retrieval.** `vespa/corpus.py`, the three threaded call sites,
`design_doc.sd`, the `services.xml` line, the `fences` flag on the renamed `split_text`, the
`min_chars`/`exclude` parameters on `split_sections`, the `query_instruction` parameter on
`VllmEmbedder`, `documents/design_docs.py`, `documents/ingest_docs.py`, the four event
`corpus` fields, `Deps`/`SkillContext`/`make_deps` wiring, and the `search_docs` skill.

**Phase 2 — measurement.** `CorpusSpec` through `retrieval_evaluation`, the
`RankedPaper`/`paper_count` rename, 20 labelled document queries, and the first real
BM25-versus-dense-versus-hybrid number this harness has produced.


## Phase 1 as landed

Implemented on branch `design-doc-retrieval` against the plan in
`docs/superpowers/plans/2026-08-22-design-doc-retrieval.md`. Verified against live Vespa
(1089 paper chunks untouched, 1220 design-doc chunks fed) and a live vLLM serving
`mlx-community/Qwen3-Embedding-0.6B-8bit` at 1024 dimensions.

Four things this document got wrong, corrected in the implementation:

1. **`split_sections` was already the markdown parser.** `parsing.py:52` splits markdown into
   nested heading paths, because `pymupdf4llm` emits markdown. It gained `min_chars` and
   `exclude` parameters instead of a second parser existing. `documents/markdown.py` was never
   written.
2. **The embedder cannot be shared.** `VllmEmbedder`'s query instruction names the retrieval
   task and Qwen3-Embedding is instruction-aware, so the two corpora need two instances.
3. **Supersession from cluster position was wrong** and is now read from a document's own
   header declaration, with fenced code blocks stripped first. This document quotes the
   convention as an example, and without the strip it flagged itself as superseded.
4. **`doc_id` cannot be the filename stem.** `superpowers/plans/` and `superpowers/specs/`
   each hold `2026-08-20-context-map-eval-dataset.md`; keyed on the stem they shared one Vespa
   document id and one silently overwrote the other. `doc_id` is now the path under the docs
   root with `/` replaced by `--`.

Two defects surfaced only by feeding the real corpus:

* One chunk carried an ANSI escape (`0x1B`) from a document that pasted terminal output.
  Vespa rejects it as "Could not parse field 'chunk_text' of type string", naming neither the
  document nor the character. `documents/chunking.py` still has the narrower
  `U+FFFE`/`U+FFFF`-only guard on the paper path, which is a latent instance of the same bug.
* `rel_path` was absolute, writing the ingesting machine's home directory into the index. The
  existing test passed only because it used a relative root.

Corrected expectation: **1220 chunks from 69 documents**, not the 350-450 estimated. `min_chars=1`
keeps every heading-delimited section, and these documents are heavily sectioned. The index is
still trivial at that size.

Measured behaviour, no qrels yet, so this is inspection rather than evaluation. On
"why is there only one agent-construction path" hybrid returns `docs/20260809-control-plane.md`
carrying the sentence "One agent-construction path, one control flow". On `EventBus.publish`
bm25 returns `docs/diagrams.md` §"Event-Sourced Spine — the single write path". Lineage:
`topic_slug="context-map"` clusters eight documents and `include_superseded=False` drops exactly
`20260820-context-map-fifo-evidence-cap-followup`. The 0.4/0.6 hybrid weights remain unmeasured
guesses inherited from `paper_chunk.sd`.
