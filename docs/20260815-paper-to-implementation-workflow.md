# Paper to implementation — carrying an indexed paper through to a proposal

The ask: a path from a paper sitting in the Vespa index to a change in this workspace. The
corpus holds 87 papers and the harness can edit code, and nothing joins the two. Everything
after "here are five papers" is improvised per session.

Almost all of it already exists. What is missing is one tool, one frontmatter field, and a
written-down procedure. This doc records the design. Nothing here is built.

---

## 1. What exists, and where it stops

Discovery works. `search_papers` (`skills/system_skills/search_papers/skill.py:50`) is a
formatting adapter over `RetrievalService.search` (`retrieval.py:48`): chunks are ranked by
`bm25`, `dense`, or `hybrid`, grouped to papers by Vespa, and rendered as a title, authors,
and the two passages that earned the rank.

That is the whole surface. Three gaps sit between it and an implementation.

**1.1 — No way to read a paper.** `CorpusManifest.read_parsed` (`documents/manifest.py:159`)
returns the full `ParsedDocument` for any paper that reached the `parsed` stage, cached at
`<workspace>/corvid-harness/corpus/parsed/<versioned_id>.json`. Its only callers are
`documents/ingest.py:172` and `:194`, both inside the resume check. Nothing above the
pipeline reads it. The agent can see two 400-char passages from a paper and cannot see the
method section they came from.

**1.2 — No way to question one paper.** `QueryFilters.paper_ids` (`vespa/models.py:68`) is
implemented end to end; `_filter_clauses` (`vespa/client.py:65-67`) turns it into a YQL
`paper_id contains` disjunction. The `search_papers` manifest never exposes it
(`search_papers/SKILL.md:9-29` declares `query`, `mode`, `categories`, `top_k`), and
`skill.py:66-68` builds `QueryFilters` from categories alone. So "what does *this* paper say
about eviction" is not expressible, even though the index answers it.

The plumbing is complete in one id space only, and it is not the one the model holds. The
schema stores the bare id in `paper_id` with the version beside it in an int field
(`vespa/app/schemas/paper_chunk.sd:9-19`), while every id the model has seen is versioned:
`search_papers` renders `arXiv:2605.19337v1` and `read_paper` requires that form. Measured
against the live index, `paper_id contains "2605.19337v1"` matches 0 chunks and
`"2605.19337"` matches 149. Exposing the parameter is therefore not sufficient on its own;
see §4.3.

**1.3 — No procedure.** No skill, prompt block, or doc tells the model how to get from a
passage to a proposal. The steps are obvious to a person and reinvented every session.

## 2. Two findings that shape the design

**2.1 — `type: knowledge` has never been used.** The manifest parser branches on it
(`skills/manifest.py:126`), the registry keeps knowledge skills out of `build_tools()` and
lists them separately in `catalog_text()` (`skills/registry.py:251-253`), and `read_skill`
serves the body (`skills/capability.py:52`). Feature 4d shipped the lot and closed the
feature. A repo-wide grep for `type: knowledge` finds this doc's own examples and no
manifest. The mechanism is built, tested, and idle.

**2.2 — Delegated `repo_read` is unreachable.** `_DEFAULT_PERSONA_MAXIMUMS` is an empty
mapping (`skills/delegation.py:100`), so `policy_for_persona` returns
`persona_maximum=context_only` for every name. `resolve_effective_profile`
(`skills/delegation.py:348-365`) takes `min(persona_maximum, runtime_ceiling)` and then
*denies* any persona or caller asking for more. No bundled persona declares
`capability_profile`, and one that did would be blocked. The `delegated_repo` tool surface
is unreachable in the current wiring. Consequence for this design in §6.

## 3. What "implementation" means here

Every feature in this repo landed the same way: a dated design doc in `docs/`, a human
decision, then code. The workflow terminates at the doc.

```
paper_memory (recall)  →  search_papers  →  read_paper  →  map against the workspace
      →  paper_memory (papers.harness.<feature>)
      →  docs/YYYYMMDD-<idea>.md
      →  human decides
```

Writing the code afterwards is ordinary work, driven by the same `FileSystem` and `Shell`
capabilities as any other task. Putting it inside the workflow would mean the agent judging
for itself that it understood a paper correctly, which is the judgement the design doc
exists to put in front of a person.

## 4. Decision

Encode the procedure as prose, add the one capability that is genuinely missing, and expose
the filter that already works.

### 4.1 `paper_to_implementation` — a knowledge skill

A single `SKILL.md` with `type: knowledge`, discovered from
`skills/system_skills/paper_to_implementation/`. No `skill.py`, no `execute`, no tool schema.
The body is the procedure (§5); `read_skill("paper_to_implementation")` serves it verbatim.

This is the first real consumer of 4d (§2.1). It costs one file and no runtime code, and it
inherits the whole path already built for it: the catalog lists it under "Knowledge skills
(call `read_skill(name)` to load)", `SKILL_USAGE_INSTRUCTIONS` already tells the model
knowledge skills are not tools, and the `read_skill` call is logged as an ordinary
`ToolCalled`/`ToolReturned` pair.

### 4.2 `read_paper` — one new callable skill

```
read_paper(paper_id, section=None)
```

Without `section`: the outline. Every section path with its character count, plus the title,
the abstract, and `ParsedDocument.diagnostic` when one is set. With `section`: that section's
text, capped.

The two-step shape is deliberately the one `read_skill` already establishes: a listing that
names the addressable parts, then a call that fetches one. It is progressive disclosure
applied to a paper, for the same reason it is applied to skills: the whole thing does not fit.
Measured across all 87 papers, one runs 12k to 203k characters over 3 to 107 sections, median
57k over 26.

Implementation reads the two things ingestion already wrote:

```python
manifest = CorpusManifest(corpus_root(ctx.workspace)).load()
entry = manifest.get(key)  # PaperMetadata: title, abstract, categories
raw = manifest.read_parsed(key)  # ParsedDocument: sections
```

reusing `documents/ingest.py:57`, `documents/manifest.py:99`, and `documents/manifest.py:159`.
Both are needed: `ParsedDocument` carries no title or abstract (`documents/models.py:68-86`),
those live on the manifest entry's `PaperMetadata`. No embedder, no Vespa, no network. The
skill keeps working while the index is down, which matters because the paper on disk is the
evidence and the index is only how it was found.

A paper with no cached parse returns a plain string naming the gap and pointing at
`search_papers` with `paper_ids`, in the same register as the unreachable-index message at
`search_papers/skill.py:73-79`. An unreadable paper is an answer, not a crash.

**Section paths need stripping at render time.** `drop_shared_root`
(`documents/parsing.py:84`) removes the shared title prefix only when every section path
contains `" > "` (`documents/parsing.py:91-93`). Most papers open with a bare `# Title`
heading that emits a title-only section, which trips the guard, so the prefix survives on
every other path. It trips on 85 of the 87 papers in the corpus, and 53 of those have a
single shared root a renderer can strip. In `2409.00872v2` all 36 paths begin
`SAGE: Self-evolving Agents with Reflective and Memoryaugmented Abilities > `. An outline of
36 lines each carrying that prefix is unreadable. `read_paper` strips the common prefix when
it renders, and every path it accepts or prints is the stripped one.

Fixing the parser instead is the wrong repair. `section_path` feeds `embedding_input`
(`documents/chunking.py:40`), so changing it changes what was embedded, and the 87 papers in
the index would need re-parsing and re-embedding to stay consistent with their own
provenance fields. A renderer-side strip costs nothing and touches no stored data.

**A section is capped at 8,000 characters**, truncated with a marker that names the cut and
points at `search_papers` with `paper_ids` for the rest. The cap is a module constant with a
justifying comment, following `_PASSAGE_CHARS = 400` at `search_papers/skill.py:28`. It fires
on 68 of 2,560 sections, so 97.3% of reads are unaffected, and it exists because the largest
single section in the corpus is 96,562 characters (`2605.15721v1`), roughly 24k tokens in one
tool return. `_MAX_PAYLOAD = 2000` (`events/base.py:27`) does not cover this: it truncates
what reaches the event log, and the model still receives the whole section.

**A section is addressed by exact path first, then case-insensitive suffix match on the
stripped path.** A suffix matching more than one section returns the matching paths and reads
nothing, in the outline's own format, so the model already knows how to pick. Ordinals were
measured and rejected: only 1,087 of 2,560 section leaves carry a numeric label, so `"3.1"` is
unavailable in more than half the corpus. Suffix collisions occur in 11 of 87 papers and are
parser noise rather than real headings (`}` six times in `2605.01920v1`, `Base prompt:` ten
times in `2605.10516v1`).

**The rendered paths are the address space, so a repeat is suffixed ` (2)`, ` (3)`.** Stripping
the shared root makes paths collide: 85 sections across 8 papers end up sharing a path with
another section. Exact-path addressing alone leaves every one of them unreachable by any
argument, because the ambiguity reply lists candidates whose every entry is itself ambiguous.
The disambiguator is what makes the outline usable as a menu, and it was verified by resolving
all 107 printed paths of `2605.19337v1` against the live corpus, each to exactly one section.

**A bare `paper_id` resolves against the manifest, and the output states the version read.**
`load()` already keys every entry by versioned id (`documents/manifest.py:86`), so resolution
is a scan of a dict that is in memory anyway; two versions of one paper return the list and
read nothing, the same shape as an ambiguous suffix. No paper in the corpus currently has more
than one version. §5 step 2's requirement is met by the tool echoing what it read, which is
what makes the claim traceable, rather than by rejecting the input a model will supply most
often.

**The description is the search index.** If `20260815-progressive-skill-discovery.md` lands,
`read_paper` is reachable only through `search_tools`, so its description has to match a query
composed from the task: "read the full text of a paper already in the local arXiv corpus,
section by section", not "read the parsed-document cache".

### 4.3 `paper_ids` on `search_papers`

Add the property to the manifest's `parameters` block and pass it through the existing
`QueryFilters` construction at `search_papers/skill.py:66-68`. The client-side plumbing is
already there (§1.2). This is what turns corpus search into interrogation of one paper: read
the outline, then ask the index which passages in *this* paper bear on a specific question,
rather than reading four sections to find out.

**The version is stripped where the id enters the skill.** A versioned id passed through
unchanged matches nothing (§1.2), and the versioned form is the only one the model holds, so
the two id spaces have to meet somewhere. They meet at the skill boundary, which is already
where a model-supplied argument is coerced, rather than in `_filter_clause` — the Vespa
layer's contract is bare ids and `tests/test_vespa.py:86` pins it. The version is dropped and
not filtered on: the corpus holds one version per paper, and a hit renders its own versioned
id, so a scoped search that crossed versions would say so in its own output. Adding `version`
to the YQL clause is the upgrade path if a second version is ever ingested.

`read_paper` and filtered `search_papers` answer different questions and both are needed.
The outline says what a paper contains; the filtered query says where a specific idea lives
in it.

### 4.4 The baton is `paper_memory`

The output of the extraction step is one `AgentMemory` record under a stable key in the
`papers.harness.<feature>` namespace. This is the convention
`20260815-paper-memory-subsystem-draft.md` §5 recommends, and stable-key supersession
(`blackboard/agent_memory.py:157-159`) gives the revision behaviour for free: a second pass
over the same paper replaces the earlier lead instead of accumulating beside it.

**Amended 2026-08-16.** As first written this step used `remember` and the section argued that
the draft's Phase 2 trigger — "a concrete caller needs structured paper-ID or topic lookup" —
did not fire, because the workflow only wrote a record and read it back through the same
lexical search every other memory uses. What changed is the recall step now at the head of the
procedure (§5 step 1). Asking "do we already hold a lead on `2608.12569v1`" is exact-id lookup,
and asking "what have we connected to the memory subsystem" is a namespace listing. Word
overlap serves neither: an id is one token that a lexical score cannot distinguish from a
near-miss, and `remember` truncates at `memory_max_hits` (`config.py:61`), so a listing can come
back silently short.

Both steps now run through `PaperMemoryService` (`blackboard/paper_memory.py`) and the
`paper_memory` skill. Structured fields are derived, not stored — `MemoryRecorded` is unchanged
and the ids are parsed back out of the content the service itself rendered them into. The
service is gated by the existing `agent_memory` grant rather than a key of its own, because it
reads and writes the same records in the same stream.

## 5. The procedure the knowledge skill encodes

The body of `paper_to_implementation/SKILL.md`, in outline:

1. **Check what is already known.** `paper_memory` with the feature as `topic`, or the
   versioned id as `paper_ids`. A hit means the procedure has already been run over this
   ground; refine that lead rather than writing a second one beside it. No hit says nothing
   about corpus coverage.
2. **Locate the paper.** `search_papers` with the topic. If the corpus does not cover it, say
   so and stop; an empty result is a coverage gap, not evidence of absence.
3. **Pin the identity.** Record the versioned id `read_paper` echoes back (`2409.00872v2`). A
   claim about a paper is a claim about a version.
4. **Outline it.** `read_paper(paper_id)`. Decide from the section list which two or three
   sections carry the mechanism. Skip related work and evaluation unless the question is
   about them. Character counts that pile into one section mean the parse failed structurally
   (§8); fall back to `search_papers` with `paper_ids`.
5. **Read the mechanism.** `read_paper(paper_id, section=...)` per chosen section, and
   `search_papers` with `paper_ids` for anything the outline did not localise.
6. **Test it against this workspace.** Read the code the idea would touch and the workspace's
   own `CLAUDE.md`/`AGENTS.md`. State plainly what the paper assumes that this codebase does
   not provide. This is the step that decides whether the idea survives contact.
7. **Record the lead.** `paper_memory` with a `papers.harness.<feature>` stable key: the
   versioned ids as `paper_ids`, one sentence on the mechanism, and the condition under which
   it becomes relevant again.
8. **Write the design doc.** `docs/YYYYMMDD-<idea>.md`, in the house shape: what exists and
   where it stops, the decision, what was rejected, what is open, a verification plan.
9. **Stop.** The human decides. Do not begin implementing.

One standing rule runs through it: **a retrieved passage is evidence, and a design decision
is a decision.** The paper-memory draft names this as a non-goal in its §2 ("treat a
retrieved passage as an automatically accepted design decision") and it holds here. A record
written at step 6 says what a paper claims, marked as a research lead, and never that this
repo has adopted it.

The procedure reads the *current workspace's* conventions files rather than hardcoding
corvid-harness's. The corpus and the harness travel together, and a workflow that only works in one
repo is a workflow with a hidden dependency on this one.

## 6. Rejected

**A callable orchestrator, `paper_to_plan(paper_id, feature)`.** One tool call in, a design
doc out. It buries steps 3 through 7 in Python, and those steps are judgement: which sections
carry the mechanism, what the paper assumes, whether it survives contact with the code. A
skill that decides them in a loop produces a document nobody should trust. The main agent
also stops seeing the intermediate state, so a wrong reading of the paper surfaces only in
the finished doc.

**Staged skills with memory as the baton** (`extract_paper_mechanism` → `map_to_codebase` →
`draft_design`, each writing a record a later stage reads). Three manifests, three tool
schemas, and a key convention to keep consistent, to make resumable a procedure that is eight
steps of prose. Resumability across sessions is real but unmeasured; step 6 already leaves a
durable record, which is the part worth resuming from.

**A new event family (`PaperStudied`, `MechanismExtracted`).** Every step is already a tool
call on the log through the existing hooks, and the memory write publishes `MemoryRecorded`.
A parallel event family would restate what `ToolCalled`/`ToolReturned` records, against
CLAUDE.md's rule that events are the source of truth and not a bulk transport.

**Loading a whole paper into context.** 12k to 203k characters, median 57k, measured (§4.2).
The outline plus two sections is roughly 5k.

**A `PaperMemoryService`, or a second Vespa schema for memories.** The paper-memory draft
defers both in its §11 and names the triggers. ~~None of them fire here.~~ **Amended
2026-08-16:** two of them fire once the procedure opens with a recall step (§4.4) — "query
memories directly by paper ID" and "query memories by topic key" — so the service was built.
The Vespa schema stays deferred; §11's remaining triggers are about scale, and one paper
memory is not scale.

**Delegating the mapping step to `delegate_task`.** Blocked in the current wiring (§2.2, §7),
and unnecessary: the main agent holds `FileSystem` and `Shell` already. Context isolation is
the only thing delegation buys, and `read_paper`'s bounded returns are what keep the context
manageable.

**Fixing `drop_shared_root`.** Correct in isolation, and it invalidates the embeddings of
87 papers (§4.2).

## 7. The delegation gap, found here ~~and not fixed here~~ and closed after

`_DEFAULT_PERSONA_MAXIMUMS = {}` (`skills/delegation.py:100`) plus the denial in
`resolve_effective_profile` (`skills/delegation.py:348-365`) makes `repo_read` unreachable
for every persona, so `build_repo_read_tools` and everything in `skills/delegated_repo.py`
are currently dead. Either the mapping is a policy table that was never populated or the
denial should be a clamp; deciding that is its own change with its own tests, and this
workflow does not need it resolved.

Related: `README.md:22-23` says `delegate_task` "spawns a plain `Agent` with no tools of its
own". True in effect, wrong in reason. The tools exist and the policy withholds them.

**Closed 2026-08-16.** The fork was already answered by the tests.
`test_caller_escalation_is_denied` asserts a request above policy is "rejected rather than
silently downgraded", and CLAUDE.md makes permissions safe-by-default, so the denial stays a
denial. The mapping was the unpopulated half. `code-reviewer` and `diagnoser` now carry
`repo_read` as their trusted maximum; `researcher` and `summarizer` bind themselves to the
supplied context in their own persona bodies, and `planner` decomposes rather than
investigates, so all three stay `context_only`. A persona absent from the table still falls
back to `context_only`, which is why it is a grant table and not a deny list.

Nothing else needed changing: `delegation.py:250` already attached `build_repo_read_tools()`
for any non-`context_only` profile, and `delegate_task/SKILL.md` already exposed
`access: [context_only, repo_read]`. Every other policy test builds `DelegationPolicy` by
hand, which is how the suite stayed green while no caller could reach the profile — the new
tests go through `policy_for_persona`, so emptying the table fails them. `README.md` is
corrected.

## 8. Questions that were open, and how they resolved

Each was settled against the corpus rather than argued. The mechanical ones are folded into
§4.2; the two below needed more than a sentence.

**Degraded parses are the wrong thing to guard.** `ParsedDocument.degraded` is
`diagnostic is not None` (`documents/models.py:84-86`), and no paper in the corpus has a
diagnostic. That branch has never fired. What does happen is structural failure the parser
does not notice: `2605.15721v1` holds 56% of its text in one 96k section, and `2608.12138v1`
holds 91% in one of three. So `read_paper` prints `diagnostic` when it is set, because that
costs one line, and adds no special-casing beyond it. The per-section character counts already
in the outline are the honest signal. A model reading "3 sections, one holding 91% of the
text" can see the parse is useless without being told.

**The agent writes the design doc.** The workflow stops before implementation, which makes the
doc the whole deliverable; handing back a brief moves the terminus to a summary in the chat,
which is the improvised state §1 exists to end. A file in `docs/` is reviewable, diffable, and
rejectable in one place. There is no permission question, because the main agent holds
`FileSystem` and no skill writes the file (`docs` in `SkillPermissions` resolves to `none`
regardless, `blackboard/permissions.py:36-38`). The control is §5 step 8 and the standing rule
above it: the doc records what a paper claims and what adopting it would cost here, never that
the change is approved.

One question turned out not to be one. `20260815-progressive-skill-discovery.md` §4.3 keeps
knowledge skills in `catalog_text()` precisely because `read_skill(name)` needs a listing to
name a target, so `paper_to_implementation` stays visible under either design. Its live
consequence for `read_paper` is the description rule in §4.2.

## 9. Verification plan

- A manifest entry plus a `ParsedDocument` fixture written to a `tmp_path` corpus root,
  driving `read_paper` through: outline, one section by exact path, one by suffix, a suffix
  matching two sections, a section over the 8k cap, a bare `paper_id`, and an unknown paper.
  The outline assertion pins the common-prefix strip (§4.2) with a fixture whose paths all
  share a title root.
- A `FunctionModel` run under `agent.override` calling `search_papers` with `paper_ids`,
  asserting the `QueryFilters` reaching a fake `RetrievalService` carries them. Reverting the
  manifest change fails it.
- `read_skill("paper_to_implementation")` returns the manifest body, and the skill produces
  no callable tool (it must not appear in `registry.build_tools()`).
- Driven once end to end through the REPL against a real paper in the corpus, checking the
  event sequence: `read_skill`, `paper_memory`, `search_papers`, `read_paper` ×n,
  `paper_memory`, then the file write.
- `uv run pytest -q`, `uv run ruff check .`, `uv run ty check src`, all at zero.

### The end-to-end pass, run 2026-08-16

Driven through `run_repl` against the production log, the live Vespa index and the local
embedder. The sequence came back in order: `load_capability`, `read_skill`, `paper_memory`,
`search_papers`, `read_paper` ×6, repository inspection, `read_paper`, `paper_memory` →
`MemoryRecorded`, `write_file`. The terminus was `docs/20260816-ttt-embed-design.md`, which
cites the paper by section and the repo by file and line, and states the decision as not yet
adopted.

**It also found the defect the whole step existed to find.** Step 1 called `paper_memory`
with `topic: "test-time optimisation query embeddings retrieval"` — a phrase, where the
manifest asks for a key segment. The filter compared for equality against segments, so it
returned "No paper leads held" for a paper the log already covered under
`papers.harness.test_time_tuning`. The model then wrote a new key, and the workspace ended
with two active records for `2608.12569v1` rather than the supersession stable keys exist to
produce.

Two changes came out of it. `_topic_matches` now accepts one shared word, so the phrase finds
the record; the test pins the exact string the run used. And step 1 now says to call
`paper_memory` bare, because the listing is not truncated and reading all of it is the only
check that cannot miss a lead through wording.

The duplicate pair is left in the log. Which record survives is a content judgement, and
superseding one is a write to production memory that this verification pass does not own.

## 10. Not doing

New event types. ~~A paper-memory service or projection.~~ (Built 2026-08-16 as a service over
`AgentMemory`; still no projection and no new events — see §4.4.) A Vespa schema for memories.
Automatic implementation past the design doc. ~~Unlocking `repo_read` (§7).~~ (Done
2026-08-16 as its own change — see §7. Still outside this workflow, which never delegates.)
Re-parsing or re-embedding the corpus. Citation graphs, cross-paper synthesis, or reading
anything not already ingested. Any change to how skills are discovered, permitted, or
executed.
