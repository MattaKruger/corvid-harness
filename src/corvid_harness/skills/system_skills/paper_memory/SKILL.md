---
name: paper_memory
description: >-
  Look up what this workspace already concluded about a paper, by versioned arXiv id or by
  topic, and record a new lead. Paper memories are compact pointers back into the indexed
  corpus, durable for the workspace. Call it with no arguments to list every lead held.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    paper_ids:
      type: array
      items: {type: string}
      description: >-
        Versioned arXiv ids, e.g. ["2608.12569v1"]. With `content`, these are the papers the
        new lead cites. Without it, they filter the lookup to leads citing those papers.
    topic:
      type: string
      description: >-
        A stable-key segment such as `harness` or `memory-design`, or a phrase describing
        the area. Filters the lookup to leads sharing a word with it. Omit it to see
        everything held, which is the reliable check when you are not sure of the wording.
    content:
      type: string
      description: >-
        The lead, in one or two sentences: the mechanism, and the condition under which it
        becomes relevant again. Omit to look up without writing anything.
    stable_key:
      type: string
      description: >-
        Required when writing. Must start with `papers.`, e.g. `papers.harness.memory-design`.
        A later write with the same key supersedes this one instead of duplicating it.
    kind:
      type: string
      enum: [correction, constraint, decision, preference, procedure, fact, result, episode]
      description: What sort of record this is. Default `fact`.
  required: []
entrypoint: {module: skill, function: execute}
permissions: {agent_memory: read_write}
---

# Skill: Paper Memory (System)

## Purpose

Curated knowledge *about* papers in the corpus, as opposed to the papers themselves. A record
is a pointer and a synthesis: which versioned ids matter, what the mechanism is, and when it
becomes relevant again. The paper stays in Vespa; `search_papers` and `read_paper` are how you
read it.

## When to use

- Before researching a topic, to find out whether a lead already exists. This is cheaper than
  a corpus search and it tells you what was already concluded.
- After carrying a paper through `paper_to_implementation`, to record the lead.
- To find every paper this workspace has connected to a harness feature: pass the feature as
  `topic`.

## When not to use

- To recall anything that is not about a paper. `remember` covers general workspace memory,
  and it ranks by word overlap against a query.
- To store passages, abstracts, or the paper's own text. A record is bounded at 800
  characters; evidence belongs in the corpus.

## Output

One block per lead: the stable key, the papers it cites, and its content. A lookup that
matches nothing says so.

## Notes

A lead says what a paper claims. It never says this repo has adopted it — a retrieved passage
is evidence, and a design decision is a decision.

Ids must be versioned (`2608.12569v1`, exactly as `read_paper` echoes them back). A claim
about a paper is a claim about a version.
