# Progressive skill discovery — reaching skills through tool search

The ask: a tool that finds tools, so the model loads only what the task needs and stays on
it. The framework already ships that tool. What this repo needs is the wiring that makes
skills visible to it, and that wiring is a three-line change plus one decision about what
the base prompt still says.

This doc records the design. Nothing here is built.

---

## 1. What "progressive" means today, and where it stops

`SkillCatalog` (`skills/capability.py:73`) is one deferred capability owning every skill
tool. The base agent sees the capability `description` — `catalog_text()`
(`registry.py:236`) listing *every* skill as `name: description`, plus the persona
catalog — and the framework's `load_capability` tool. Calling `load_capability("skills")`
reveals all skill schemas at once, along with `read_skill` and `list_personas`.

So disclosure has exactly two states. Before the load the model sees N description lines;
after it, N full JSON schemas. There is no state where the model holds the schema for
`semble_search` and not for `search_papers`.

At four skills (`remember`, `semble_search`, `delegate_task`, `search_papers`) that costs
nothing. The failure mode the ask names is a scaling one: at thirty skills the load dumps
thirty schemas into the window, and the model reads a menu instead of doing the task. The
catalog description scales linearly too, but a line per skill is cheap; a schema per skill
is not.

## 2. The tool that finds tools already exists

`ToolSearch` (`pydantic_ai/capabilities/_tool_search.py:36`) is **auto-injected into every
agent** — `_AUTO_INJECT_CAPABILITY_TYPES` at `pydantic_ai/agent/__init__.py:3202` appends
it when absent, and `build_agent` never passes one, so our agent has had it all along. It
does nothing today because it has an empty corpus.

A tool opts into that corpus with `defer_loading=True` (`pydantic_ai/tools.py:336`).
Discovery is provider-adaptive:

- On Anthropic and OpenAI Responses the provider does it natively. Hidden tools ride the
  wire behind the provider's own deferral flag and a reveal unlocks them in place, so
  `tools` stays byte-identical across the reveal and the prompt cache prefix survives.
- Everywhere else — including Azure, our default provider (`config.py:30`) — hidden tools
  are kept off the wire entirely and the model gets a local `search_tools(queries)`
  function. `keywords_search_fn` (`pydantic_ai/toolsets/_tool_search.py:110`) scores each
  deferred tool by how many query tokens appear in its **name or description**, returns up
  to `max_results` (default 10), and the matches arrive as new `tools` entries.

Building our own search over `SkillRegistry` would reimplement a capability-loading
mechanism the framework already ships, which CLAUDE.md rules out directly.

## 3. The line that decides the design

From `toolsets/_capability_owned.py`, `is_gated_by_deferred_capability`:

> Such a tool is hidden until its owning capability loads, and **it is never searchable**:
> no query should surface it, because the model isn't meant to reach it by asking.

The framework separates two properties that both look like "deferred". Every deferred tool
is *hidden until revealed*. Only the ungated ones are *members of the searchable corpus*.
A capability-gated tool becomes available by loading its capability, never by querying for
it, and `search_tools`' own description says so out loud: "This cannot find
capability-owned tools; load a listed capability by id instead."

Every skill tool in this repo is capability-gated today (`capability.py:91` puts
`registry.build_tools()` into the capability's `tools` list). So `search_tools` cannot
find a skill, and no amount of new code inside the capability changes that.

**This also kills the framing in the ask.** A *skill* that finds skills cannot work: it
would live behind the very gate it exists to open, so reaching it means loading everything
first. Tool discovery is a capability-tier concern, not a skill. The skill layer is what
gets discovered.

## 4. Decision

Move skill tools off the capability gate and into the searchable corpus. Three edits.

**4.1 — `registry.build_tools()` marks each tool deferred.** `Tool.from_schema`
(`tools.py:438`) takes no `defer_loading` argument, but `Tool.defer_loading` is a plain
public attribute (`tools.py:434`) read by the `tool_def` property (`tools.py:505`), so one
assignment after construction in `_make_skill_tool` (`registry.py:228`) does it. No
subclass, no wrapper toolset.

**4.2 — skill tools are registered on the agent, not on the capability.** `build_agent`
passes `tools=deps.skills.build_tools()` to `Agent(...)` (`agent.py:290`) and
`SkillCatalog` stops carrying them. An ungated deferred tool is what the corpus is made
of; leaving them inside a `defer_loading=True` capability keeps `capability_id` set and
`is_gated_by_deferred_capability` true.

**4.3 — the catalog capability shrinks to the parts that genuinely can't be searched.**
Knowledge skills are not tools at all; `read_skill(name)` needs a listing to name a target,
so it keeps a description that lists them. Personas are an argument value for
`delegate_task`, not a tool, so `list_personas` stays with it. Callable skills leave
`catalog_text()`.

The capability stays deferred and keeps `id="skills"` (stable ids are load-bearing for
history replay across REPL and TUI turns, per `capability.py:76`).

### What replaces the catalog listing in the base prompt

On Azure the deferred skill tools are off the wire entirely, so with `catalog_text()`'s
callable section gone the model has no evidence that skills exist. Two lines of steering
close that, both configuration rather than code:

- `ToolSearch(tool_description=...)` in `build_agent`'s capability list, overriding the
  framework default to name what the corpus holds ("workspace skills: memory, retrieval,
  delegation …"). Constructing it explicitly suppresses the auto-injected default.
- A count, not a list. "N workspace skills are available; find them with `search_tools`"
  is O(1) in the base prompt where the catalog was O(N).

**The consequence to accept deliberately: a skill's `description` becomes its search
index.** Today a description is read by a model that has already been handed the schema, so
it only has to disambiguate. After this it has to *match a query the model composed from
the task*, using words that appear nowhere else in the prompt. `remember`'s current
description ("Record something worth keeping across turns and sessions…") tokenizes to
useful terms; `semble_search`'s would need a check. This is an authoring rule that belongs
next to the scope rule in `20260815-memory-scope-and-provenance.md` §3: write the
description in the vocabulary of the task, not of the implementation.

## 5. Rejected

**A `find_skills` skill, or a `find_skills` tool inside `SkillCatalog`.** Both sit behind
the gate they exist to open (§3).

**A capability per skill, discovered by id.** It moves the schema cost correctly, but every
capability's description still renders in the base prompt, so the O(N) description cost
stays while N capability ids get added to it. Tool search solves the same problem with the
description cost removed too.

**Our own search over `SkillRegistry`, whether keyword or via `RetrievalService`.**
Reimplements shipped infrastructure. `RetrievalService` in particular is the corpus
retriever, and the memory spec §4.5 already warns against silently redefining it as
something else; a second redefinition as a tool index would be worse.

**Ranking, embeddings, or usage-frequency boosts on discovery.** Keyword overlap over four
to thirty short descriptions. Add ranking when a real query demonstrably misses.

## 6. Open — needs a decision before building

**Should every skill be deferred, or do some stay eager?** A skill the model should reach
unprompted is exactly the one that shouldn't need to be found first, and `remember` is the
candidate: the memory layer injects nothing into the prompt
(`20260815-trying-the-memory-layer.md`), so a record exists only because the model chose to
call the skill. Put it behind a search and it gets called less, which is a behaviour change
disguised as an optimisation.

Two answers. Defer everything and accept that memory is now search-gated, or add a
frontmatter field (`deferred: false`, defaulting true) that opts a skill into eager
registration, next to the existing `auto_invokable` gate on `SkillManifest`
(`manifest.py:42`). The second is one field and one branch in `build_tools`, and it is the
kind of per-skill lever `auto_invokable` already establishes.

**Recommendation: add the field, default `true`, set it `false` on `remember` only.**

## 7. Verification plan

- A `FunctionModel` run asserting a skill tool is absent from the model's tool list until
  `search_tools` names it, and present after. Reverting 4.1 fails it.
- The same run against `catalog_text()` asserting no callable skill appears in the base
  description.
- Discovery survives a second turn: the REPL and TUI replay history between turns, and
  discovered tools are recovered from history (`parse_discovered_tools`,
  `toolsets/_tool_search.py:196`) rather than from a capability-load part. This is a
  different replay path from the one `capability.py:76` documents and it is the most
  likely place this breaks.
- Driven live on Azure, not just under `FunctionModel`: Azure takes the off-wire path, so
  it is the case where a badly-worded description silently makes a skill unreachable.
  Confirm `remember` and `semble_search` are each found by a plausible task-phrased query.
- Full suite, `ruff check .`, `ty check src` at zero.

## 8. Not doing

Grouping skills into topic capabilities, a compiled or cached skill index, usage telemetry
on discovery, and any change to how skills execute once called. Discovery is the only thing
in scope; `_make_skill_tool`'s closure, `SkillContext`, and permissions are untouched.
