---
name: paper_to_implementation
description: >-
  The procedure for carrying a paper from the indexed corpus through to a dated design doc in
  this workspace: check what is already known, locate it, outline it, read the mechanism, test
  it against this codebase, record the lead, write the doc, stop.
version: "1.1"
type: knowledge
---

# Paper to implementation

A paper becomes a change here the same way every other feature did: a dated design doc in
`docs/`, a human decision, then code. This is the procedure for the first half. It ends at the
doc.

One rule runs through all of it. **A retrieved passage is evidence, and a design decision is a
decision.** Nothing below turns a paper's claim into this repo's position. The doc you write
says what a paper claims and what adopting it would cost here.

## 1. Check what is already known

`paper_memory` with no arguments. The namespace is small and the listing is not truncated, so
reading all of it is the one check that cannot miss a lead through wording. Narrow with
`paper_ids` when you already have a versioned id, or with `topic` once you know how the
existing keys are worded.

A hit means someone has carried this paper or this topic through the procedure already. Read
what it says before spending a corpus search and two `read_paper` calls on ground already
covered. The right move is usually to refine the existing lead rather than write a second one
beside it, and sometimes it is to stop and report what is held.

No hit means nothing is recorded, which says nothing about whether the corpus covers it.

## 2. Locate the paper

`search_papers` with the topic. Read the matched passages, not just the titles.

If nothing relevant comes back, say so and stop. The corpus is a fixed snapshot of what was
ingested, so an empty result is a coverage gap and not evidence that no such work exists.
Vector ranking always returns its nearest documents, so low scores across the board mean the
same thing as an empty result.

## 3. Pin the identity

Record the versioned id `read_paper` echoes back, `2409.00872v2` rather than `2409.00872`. A
claim about a paper is a claim about a version, and v1 and v2 of the same paper can disagree
about the thing you are quoting.

## 4. Outline it

`read_paper(paper_id)`. You get the abstract and every section path with its size.

Decide from that list which two or three sections carry the mechanism. Skip related work and
evaluation unless the question is about them.

Read the character counts as a parse-quality signal. Evenly sized sections parsed well. One
section holding most of the text means heading detection failed on that PDF and the outline is
not a reliable map of it; use `search_papers` with `paper_ids` set to this paper instead and
let the index find the passage.

## 5. Read the mechanism

`read_paper(paper_id, section=...)` for each section you chose, passing back exactly the path
the outline printed.

For anything the outline did not localise, `search_papers` with `paper_ids` set to this paper.
The outline tells you what a paper contains; a filtered query tells you where a specific idea
lives in it. Use both.

## 6. Test it against this workspace

This is the step that decides whether the idea survives, and it is the one worth spending time
on.

Read the code the idea would touch. Read the workspace's own `CLAUDE.md` and `AGENTS.md`, not
a remembered version of some other project's conventions. Then state plainly what the paper
assumes that this codebase does not provide: a component it needs, a scale it was measured at,
a guarantee it relies on, a cost it never had to pay.

An idea that needs three new subsystems to be worth anything here is a finding. Write it down
as one.

## 7. Record the lead

`paper_memory` with `stable_key` in the `papers.harness.<feature>` namespace, `paper_ids` set
to the versioned ids, and `content` carrying two things: one sentence on the mechanism, and the
condition under which this becomes relevant again.

Pass the ids as `paper_ids` rather than only writing them into the sentence. That is what makes
the record findable at step 1 by a future pass that has an id but not your wording.

The stable key is what makes a later pass over the same paper supersede this record instead of
accumulating beside it. If step 1 found an existing lead, reuse its key.

## 8. Write the design doc

`docs/YYYYMMDD-<idea>.md`, in the shape this repo already uses: what exists and where it stops,
the decision, what was rejected and why, what is still open, a verification plan.

Cite file paths with line numbers for every claim about this codebase, and versioned arXiv ids
for every claim about the paper. A claim with neither is a guess, and it will read like one.

## 9. Stop

The human decides. Do not start implementing, and do not treat writing the doc as approval to
write the code.
