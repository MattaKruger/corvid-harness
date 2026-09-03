---
name: read_paper
description: >-
  Read the full text of a paper already in the local arXiv corpus, section by section. Call
  it with a paper id alone for the outline: every section path with its size, plus the title
  and abstract. Call it again with `section` to read one of them. Use it after search_papers
  has named a paper worth reading properly.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    paper_id:
      type: string
      description: >-
        An arXiv id, versioned (`2409.00872v2`) or bare (`2409.00872`). A bare id resolves to
        the version held in the corpus, and the reply always states which version it read.
    section:
      type: string
      description: >-
        A section path copied from the outline. Omit it for the outline. An exact path wins;
        otherwise the value is matched as a case-insensitive suffix, so `3.1 Memory` reaches
        `3 Method > 3.1 Memory`.
  required: [paper_id]
entrypoint: {module: skill, function: execute}
---

# Skill: Read Paper (System)

## Purpose

Read a paper the corpus already holds. `search_papers` finds papers and shows the passages
that matched; this reads the paper itself, from the parsed text `corvid-harness-ingest` cached on
disk. It needs no index and no network, so it works when Vespa is down.

## How to use it

Call it twice. The first call takes a paper id alone and returns the outline: the title, the
abstract, and every section path with its character count. The second call adds `section` and
returns that section's text.

Read two or three sections, not the whole paper. Papers in this corpus run 12,000 to 203,000
characters; the outline plus the sections that carry the mechanism is about 5,000.

## Reading the outline

The character counts are the parse-quality signal. A paper whose sections are evenly sized
parsed well. One section holding most of the text means the heading detection failed on that
PDF, and the outline is not a reliable map of it. Fall back to `search_papers` with
`paper_ids` set to this paper and let the index find the passage.

## Output

Section paths are printed with the paper's own title prefix removed, because the extractor
leaves it on every path. A repeated path is suffixed `(2)`, `(3)`. Pass back exactly what the
outline printed.

A section over 8,000 characters is truncated with a marker saying so. Use `search_papers` with
`paper_ids` to reach the rest.

## Notes

The corpus is a fixed snapshot. A paper that is not in it cannot be read here, and no amount
of retrying will fetch it.
