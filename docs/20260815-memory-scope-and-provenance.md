# Memory scope and provenance — the three things Phase 2 left open

Companion to `20260815-mindmemos-memory-layer-spec.md`. That doc specifies the memory layer;
this one covers three loose ends the built version exposed, none of which the spec answers.

The question that surfaced them: running the TUI, how do we tell a user-invoked memory from
a harness-defined one? The answer is that two different axes are tangled in that question,
and only one of them is reachable today.

**Scope** (`workspace` | `session`) is durability and visibility: how long a record lives
and who can see it. **Origin** is provenance: who authored the record. They are independent.
The harness could infer something worth keeping forever; a user could ask for something that
should die with the conversation.

Right now scope is reachable but has a hole, and origin has a field that nothing writes or
reads. Three items follow, in the order they should be done.

---

## 1. A session identity that survives a restart (built 2026-08-15)

### The defect

`run_repl` mints `str(uuid.uuid4())` per process (`__init__.py:52`) and `TuiApp.on_mount`
does the same (`tui.py:149`). Neither entry point takes arguments: `main()` at
`__init__.py:107` calls `chat()` with none, and `main()` at `tui.py:354` calls `run_tui()`
with none. There is no "new conversation" command in either frontend either. So a session is
exactly one process lifetime, in both directions: you cannot start a second conversation
without quitting, and you cannot resume the one you had.

For `agent_memory` that makes `scope="session"` a write-only path. `_scope_key`
(`agent_memory.py:244`) stores the conversation uuid on the record, `_is_candidate`
(`agent_memory.py:192`) filters on it, and no later process will ever produce a matching key.
The record stays in the log forever and never appears in a result again. This is deliberate
and tested — `test_another_conversations_session_records_survive_replay_but_stay_out_of_results`
— but "deliberate" describes the filtering, not the fact that the key can never be
reproduced.

### Blast radius

`Blackboard.set_session` (`facade.py:41`) sets `session_id` on all three repos. `MemoryRepo`
keys its entire read model on it (`_values[session_id][key]`, `memory.py:59-61`), and
`StateRepo` the same. So this is not an `agent_memory` decision. Giving a session a durable
identity makes the session scratchpad durable too, which is a semantic change to a repo whose
docstring calls itself a scratchpad. That change is probably fine and possibly wanted, but it
has to be made on purpose. It has now been made: with `--session`, `MemoryRepo`'s scratchpad
and `StateRepo`'s durable state come back too. Without it nothing changes, so the durable
behaviour is opt-in per invocation.

### Decision

`--session <name>` on both entry points. Absent, today's behaviour is unchanged: a fresh
uuid4, one conversation per process.

One parser, `_session_arg(prog)` (`__init__.py:119`), called from both `main()`s — `tui.main`
imports it rather than growing a second one that drifts. The name is threaded as
`session: str | None` through `chat()`/`run_tui()` to `run_repl` and `CorvidHarnessTUI`, which
resolve `session or str(uuid.uuid4())` at the point they already called `set_session`
(`__init__.py:58`, `tui.py:155`).

Deviation from the shape sketched above: the `set_session` call stays inside `run_repl` and
`on_mount` rather than moving up to the frontends. `run_repl` is a public entry point that
tests and scripts drive directly (`tests/test_control.py:189`, `tests/test_smoke.py:164`);
moving the call out would leave every one of those callers with no session set at all, which
trades a loud missing flag for a silent empty key.

Rejected: persisting a session id to a file under `corvid-harness/`. It makes resumption implicit,
and two processes opened in the same workspace would silently share one conversation, which
is worse than the current loss. Also rejected: deriving the session key from the workspace
path. That is what `scope="workspace"` already is.

Skipped: listing past sessions, resuming by picker, session expiry, any naming policy beyond
"a string you pass". Add when someone has more sessions than they can remember the names of.

### Verification

Four tests: `test_repl_names_the_conversation_when_a_session_is_given`,
`test_repl_mints_a_fresh_conversation_id_without_a_session`,
`test_session_arg_defaults_to_none` (`tests/test_smoke.py`) and
`test_tui_names_the_conversation_when_a_session_is_given` (`tests/test_tui.py`). Reverting
either `session or …` line fails the two naming tests.

Driven end to end against a throwaway PostgreSQL log with a skill writing
`scope="session"`: a record written by `--session conv-a` in one process was returned by
`search()` in a second, and a third process with no flag saw nothing.

---

## 2. Provenance: `method` has no path to the read model

`MemoryRecorded.method` (`base.py:166`) is `Literal["explicit", "extracted"]`, defaulting to
`"explicit"`. It is not on `MemoryWriteRequest` (`agent_memory.py:76-88`), not passed by
`write()` (`agent_memory.py:140-153`), not on `MemoryRecord` (`agent_memory.py:48-66`), and
not filterable in `MemorySearchRequest` (`agent_memory.py:92-96`). Every record ever written
carries the default. A skill write and a hypothetical harness write are indistinguishable in
the log.

### Decision

Leave it dead. `"extracted"` only becomes producible when model-backed extraction lands, and
adding a reader for a value that is currently constant is exactly the speculation the spec
spends several sections rejecting. The field earns its place as the seam, and the cost of
keeping it is one line.

When extraction lands, the change is four edits in one diff: `method` on
`MemoryWriteRequest`, passed through in `write()`, carried on `MemoryRecord`, and a `method`
filter on `MemorySearchRequest` if and only if a caller reads it. `source_event_ids`
(`agent_memory.py:86-88`, empty in Phases 1 and 2) fills in the same diff, since extraction
is the only thing with an evidence batch to cite.

### One thing the field does not answer

`method` distinguishes distilled from explicit. It does not distinguish user-requested from
harness-initiated. A hook that writes memory directly, without a model in the loop, is
neither `"explicit"` in the skill sense nor `"extracted"`. If that component is ever built it
needs a third value, and the enum should be widened then rather than pre-widened now.

---

## 3. Scope selection stays with the skill author (written 2026-08-15)

### Decision

Scope is a property of the skill, not of the call. A skill named `remember` is durable by
definition; a skill scratching notes mid-task is not. The author picks one when writing the
skill and the manifest description says which, so the model is choosing a skill rather than
guessing a lifetime.

Do not expose `scope` as a model-facing parameter in a manifest. The model choosing
durability has exactly one interesting failure mode and it is the bad one: it picks
`session` for something that mattered, and per item 1 that record is unreachable the moment
the process exits. The upside is marginal, the downside is silent data loss, and the model
has no information about restart behaviour that would let it choose well.

Also rejected: encoding lifetime in the permission grant. `read_write` is about authority,
not lifetime, and adding session-vs-workspace variants would give four grant values meaning
two orthogonal things. Grants stay `none | read | read_write` over a repo.

### Enforcement

None. This is an authoring convention, documented where skills are documented, not a
validator. `MemoryWriteRequest.scope` keeps its `"workspace"` default
(`agent_memory.py:82`), which is the safe one. Add a check when a real manifest gets it
wrong.

### Where it was written

There is no skill-authoring guide in this repo to add a paragraph to. The nearest candidate,
`20260809-feature-4-skill-registry.md` §"The SKILL.md frontmatter schema", is a dated design
record rather than a manual, and two of its rows were stale on their own account (they still
said `permissions` was unenforced until Feature 2, and typed the grant keys as
`{blackboard, workspace}` rather than repo names). Those were corrected in place; forward
guidance still does not belong in a decision log.

So it went to the two places an author actually reads. `20260815-trying-the-memory-layer.md`
Path 2 is the only complete `SKILL.md` + `skill.py` pair in the repo that writes memory, and
its `execute` already takes the `workspace` default silently; the paragraph now says why, and
sits directly above the §1 warning about the failure it prevents. The second is a comment on
`MemoryWriteRequest.scope` itself, matching the `source_event_ids` comment two fields down —
that is what someone writing `skill.py` with an editor open sees.

No code behaviour changed and no test was added. At the time of writing no skill in the tree
writes memory at all (`delegate_task`, `search_papers`, `semble_search`; none mention scope),
so the convention has no existing manifest to correct.

---

## Order

Items 1 and 3 are done. Item 2 waits for model-backed extraction and should not be built
ahead of it.

None of the three block the deferred work already recorded in the spec (consolidation,
extraction, automatic injection). Item 1 is independent of all three; item 2 is a sub-task of
extraction; item 3 is documentation.
