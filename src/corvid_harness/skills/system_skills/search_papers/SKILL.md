---
name: search_papers
description: >-
  Searches the indexed arXiv corpus and returns matching papers with titles, authors,
  and the passages that matched. Use this for questions about published research the
  workspace has ingested — it retrieves from a local Vespa index, not from the web.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    query:
      type: string
      description: A natural-language research question or topic.
    mode:
      type: string
      enum: [hybrid, dense, bm25]
      description: >-
        Ranking strategy. `hybrid` (default) combines lexical and semantic scoring,
        `dense` is embedding-only, `bm25` is keyword-only. Use `bm25` when the query
        is an exact term or an author name.
    categories:
      type: array
      items: {type: string}
      description: Restrict to arXiv categories, e.g. ["cs.IR", "cs.CL"].
    paper_ids:
      type: array
      items: {type: string}
      description: >-
        Restrict the search to specific papers by versioned arXiv id, e.g.
        ["2409.00872v2"]. Use this to put a question to one paper whose outline you have
        already read with `read_paper`.
    top_k:
      type: integer
      description: Number of papers to return (default 5).
  required: [query]
entrypoint: {module: skill, function: execute}
permissions: {memory: read_write, state: read}
---

# Skill: Search Papers (System)

## Purpose

Retrieve from the local arXiv corpus indexed by `corvid-harness-ingest`. Chunks are ranked by
the selected profile and grouped to papers, so a result is a paper plus the passages that
earned its rank.

## When to use

- A question about what published work says on a topic.
- Finding the paper that introduced a method or a term.
- Checking whether the corpus covers an area before reasoning about it.
- Interrogating one paper you have already outlined with `read_paper`: pass its versioned id
  as `paper_ids` and ask where a specific idea lives in it.

## When not to use

- The corpus is a fixed snapshot of whatever was ingested. It is not the live arXiv, and
  it is not the web.
- Questions about this workspace's own code or history — the context map and the event log
  cover those.

## Output

One block per paper: title, authors, arXiv id and categories, relevance, and the
best-matching passages with their section paths. Papers are named by title; the arXiv id is
supporting detail, never the identifier a reader is left with.

## Notes

An empty result means the corpus does not cover the query, not that no such work exists.
Say so plainly rather than inferring absence of evidence from an empty index.
