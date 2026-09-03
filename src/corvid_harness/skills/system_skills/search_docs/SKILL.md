---
name: search_docs
description: >-
  Searches this repository's own design documents and returns matching documents with
  titles, dates, file paths, and the passages that matched. Use this before deriving an
  architectural decision from scratch — the decision is often already written down. Read
  a returned path with the filesystem tools for the full document.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    query:
      type: string
      description: A natural-language question about this system's design or architecture.
    mode:
      type: string
      enum: [hybrid, dense, bm25]
      description: >-
        Ranking strategy. `hybrid` (default) combines lexical and semantic scoring,
        `dense` is embedding-only, `bm25` is keyword-only. Use `bm25` for an exact
        identifier such as a class, field, or event name.
    topic:
      type: string
      description: >-
        Restrict to one topic cluster, e.g. "context-map", "history-compaction",
        "session-coordinator". A topic is the first two words of a document's filename
        after its date prefix.
    include_superseded:
      type: boolean
      description: >-
        Include documents that declare themselves superseded (default true). Set false
        when you only want decisions that are still current.
    top_k:
      type: integer
      description: Number of documents to return (default 5).
  required: [query]
entrypoint: {module: skill, function: execute}
permissions: {memory: read_write, state: read}
---

Retrieval over the repository's `docs/` tree from a local Vespa index. The corpus is a
fixed snapshot of the last `corvid-harness-ingest-docs` run, so a document written since then is
absent until ingest runs again.
