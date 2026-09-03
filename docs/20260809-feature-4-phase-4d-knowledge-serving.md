# Feature 4 — Phase 4d: Knowledge Serving (`read_skill`)

**Status:** implemented (Feature 4 complete)
**Date:** 2026-08-09
**Lives in:** `corvid-harness` (package `corvid_harness`), Python 3.14
**Parent:** `docs/20260809-feature-4-skill-registry.md` (Feature 4 design — this doc
specifies Phase 4d only; the parent has the full feature design, the resolved open
questions, and the phased landing).
**Depends on (landed):**
- `corvid_harness/skills/registry.py` — `SkillRegistry.knowledge(name)` already resolves a
  knowledge skill by name (or alias) and returns its manifest or `None`; `catalog_text()`
  already lists knowledge skills with a pointer to `read_skill`; `_knowledge: dict[str, SkillManifest]`
  holds the discovered knowledge skills.
- `corvid_harness/skills/manifest.py` — `SkillManifest.body` carries the raw markdown body
  (parsed in 4a; `type: knowledge` skills produce no tool).
- `corvid_harness/skills/capability.py` — `SkillCatalog(registry)` (4b) owns the deferred
  `Capability(id="skills", defer_loading=True, tools=registry.build_tools())`. 4d adds
  `read_skill` to that same `tools` list.
- `corvid_harness/skills/catalog.py` — `SKILL_USAGE_INSTRUCTIONS` already tells the model
  knowledge skills are "NOT tools" and to call `read_skill(name)`.

> **Implementation note (found + fixed in 4d):** the spec's "Depends on (landed)" claim
> that `knowledge(name)` "already resolves ... by name (or alias)" was **not accurate**
> against the 4a code. `SkillRegistry._register` registered frontmatter aliases only for
> `tool`/`skill` types, not `knowledge` (the 4a docstring said so explicitly). So
> `knowledge(alias)` returned `None` and `read_skill(alias)` hit the unknown path. 4d
> refactored `_register` to register aliases for knowledge too (shared
> `_register_aliases` helper) and added an `alias not in self._knowledge` guard — closing
> the gap and making 4a's alias contract hold for knowledge. Test 2 pins it.

## Goals

1. **One `read_skill` tool** owned by the `SkillCatalog` capability: returns the raw
   markdown body of a knowledge skill by name (or alias). One tool, one call, raw
   markdown — no `level="summary"/"full"` tiers (those depended on the cut `SkillBundle`).
2. **No knowledge skill is ever a tool.** `"knowledge"` skills stay off the callable
   tool list; they are served on demand through `read_skill` alone. The `type` branching
   axis (4a) holds: `tool`/`skill` → `Tool`; `knowledge` → `read_skill`.
3. **`read_skill` loads with the catalog.** It is owned by the `SkillCatalog` capability
   (resolved Q5: owned-by-catalog), so it appears when the model calls
   `load_capability("skills")` — alongside the callable skill tools, not as a separate
   eager tool or a second capability.
4. **Knowledge calls are not special.** `read_skill` flows through the same `Hooks`
   (`ToolCalled`/`ToolReturned`) and the same `ToolPolicy` (dedup, per-tool budget) as any
   tool. No knowledge-specific control flow.
5. **Polish + close out Feature 4:** the deferred-block TODO in `default_assembly`
   (already updated for the catalog-as-capability) is verified; the framework-skill review
   is run and recorded; the parent doc's "implemented / not implemented" sections are
   finalized for Feature 4.

## Non-Goals (for this phase)

- **`level="summary"/"full"` disclosure tiers.** Cut. Those depended on the compiled
  `SkillBundle`'s contract/action-templates, which the rewrite dropped (Feature 4
  Non-Goal). Knowledge skills are served as raw markdown — the body *is* the disclosure.
  The seam for richer disclosure is the optional offline cached compile (YAGNI until a
  knowledge skill outgrows raw markdown).
- **`skill_manage` (agent-authored create/patch/delete of skills).** YAGNI; a later
  feature. The old harness's 3rd knowledge tool (`skill_manage`) is not ported.
- **`skills_list` as a separate tool.** Replaced by the catalog `description`
  (the capability `description` = `registry.catalog_text()`, landed 4b). The model sees the
  name+description list in the catalog *before* loading; it does not need a second tool to
  list. Only `read_skill` is added.
- **Knowledge-skill *execution*.** A `"knowledge"` skill has no `skill.py` / `execute`;
  its body is the payload. The dynamic-import execution seam (4c) does not apply.
- **Blackboard persistence of read history / a "read" log.** `read_skill` is an ordinary
  tool call — it's already on the event log via the existing `Hooks` (`ToolReturned`).
  No separate knowledge-read ledger (Feature 2 blackboard territory).

## Context: what the old harness did (and what we cut)

| Old harness | Rewrite (4d) |
|---|---|
| 3 knowledge tools: `skills_list` (summary catalog), `skill_view(name, level="summary"\|"full")` (full content), `skill_manage` (CRUD) | **One** `read_skill(name)` tool, raw markdown. `skills_list` → the catalog `description` (4b). `skill_view`'s `level` tiers → cut (depended on `SkillBundle`). `skill_manage` → cut (YAGNI). |
| `skill_view` consulted the compiled `SkillBundle` for `level="summary"`; fell back to raw markdown only when compilation was partial | No compiler. `read_skill` returns `manifest.body` directly — the body *is* the content. |
| `knowledge_tools.py` had its own frontmatter parser (one of the three duplicated parsers) | Gone (4a consolidated to one `parse_skill_frontmatter`); `read_skill` reads `registry.knowledge(name).body`. |
| Module-global `_knowledge_dirs` / `_project_root` / `_skill_runner` set by `init_knowledge_context` at startup | No module globals. The registry on `Deps` is the single source; `read_skill` reads `ctx.deps.skills`. |

## Design

### The `read_skill` tool

A single async tool with a typed signature (not `Tool.from_schema` — `read_skill` is
hand-written, so `Tool(fn)` infers the schema from the `name: str` annotation + the
docstring description). This is the idiomatic path for a hand-written typed-arg tool, in
contrast to the frontmatter-driven skill tools (4c) which use `Tool.from_schema`.

```python
# skills/capability.py (added to SkillCatalog's tools list)
async def read_skill(ctx: RunContext[Deps], name: str) -> str:
    """Return the markdown body of a knowledge skill by name (or alias).

    Knowledge skills are not callable tools; call this to load their full content.
    """
    manifest = ctx.deps.skills.knowledge(name)
    if manifest is None:
        return f"unknown knowledge skill: {name}"
    return manifest.body
```

- **`Tool(read_skill)`** — infers `name="read_skill"`, `takes_ctx=True` (from the
  `RunContext[Deps]` first param), and `json_schema={name: str}` from the annotation.
  The docstring is the tool description (the model sees "Return the markdown body...").
- **`knowledge(name)`** resolves by canonical name **or** frontmatter alias, and returns
  `None` if the name is unknown or the resolved skill is not `type: knowledge` (so a name
  that's a callable skill, not a knowledge skill, is reported unknown rather than serving
  a tool/skill's body — see [Open decision 1](#open-decisions)).
- **Unknown name → a plain error string**, not a `ToolFailed`/exception. The model sees
  "unknown knowledge skill: <name>" and can correct the name. This mirrors the parent
  doc's pseudocode and keeps `read_skill` a normal successful tool call (no retry-budget
  consumption for a typo).

### Ownership — owned by the `SkillCatalog` capability (resolved Q5)

`read_skill` joins `registry.build_tools()` in the `SkillCatalog` capability's `tools`
list, so it loads with the catalog (`load_capability("skills")`) and is hidden until then:

```python
def SkillCatalog(registry: SkillRegistry) -> Capability[Deps]:
    return Capability[Deps](
        id="skills",
        description=_catalog_description,  # catalog_text() — lists knowledge skills
        instructions=SKILL_USAGE_INSTRUCTIONS,  # already mentions read_skill (4b)
        defer_loading=True,
        tools=[*registry.build_tools(), _read_skill_tool()],
    )
```

- `read_skill` is **not** a standalone eager tool and **not** a second capability — it
  travels with the catalog bundle (resolved Q5). The model discovers knowledge skills in
  the catalog `description` (which already lists them with "call `read_skill(name)` to
  load", 4b), loads the capability, then calls `read_skill`.
- `_read_skill_tool()` is a small factory in `capability.py` returning `Tool(read_skill)`
  (kept as a named factory so the capability assembly reads clearly and the tool function
  has a stable home). `read_skill` is a module-level function (not a closure) — it has no
  per-instance state, only `ctx.deps.skills`.
- **`is_empty()` still gates the capability.** A registry with only knowledge skills (no
  callable tools) is *not* empty (`is_empty()` checks `_tools and _knowledge`), so the
  `SkillCatalog` capability is added and `read_skill` is offered. The catalog
  `description` lists the knowledge skills; `load_capability` reveals `read_skill`. This is
  correct: knowledge-only workspaces still benefit from progressive disclosure.

### Enforcement & the event log

`read_skill` is an ordinary tool — it flows through the existing event-log `Hooks`
(`before_tool_execute` → `ToolCalled`, `after_tool_execute` → `ToolReturned`) and the
`ToolPolicy` (a duplicate `read_skill("foo")` within a run is refused by the dedup guard,
producing a failed `ToolReturned` — exactly like a callable skill, 4c test 7). No
knowledge-specific control flow. This is the point: knowledge serving is *not* a special
path.

### The catalog `description` (no change, verify)

`registry.catalog_text()` (4b) already lists knowledge skills separately:

```
Knowledge skills (call `read_skill(name)` to load):
- developer-pedagogy: How the harness teaches the model to use itself.
```

No change needed in 4d — the catalog already steers the model to `read_skill`. 4d verifies
this end-to-end (test 8) and confirms `SKILL_USAGE_INSTRUCTIONS`'s `read_skill` line is
sufficient (no per-skill hint beyond the catalog).

## TDD plan

Spy/FunctionModel-first, mirroring 4b/4c's patterns:

1. **`read_skill` returns the body** — a registry with one knowledge skill; call
   `read_skill` directly (via a hand-built `RunContext` or `agent.override`+`FunctionModel`)
   and assert it returns `manifest.body`.
2. **`read_skill` resolves by alias** — a knowledge skill with frontmatter `aliases:`;
   `read_skill(alias)` returns the same body (the alias wart stays gone — 4a's contract
   holds for knowledge too).
3. **Unknown name → error string** — `read_skill("nope")` returns
   `"unknown knowledge skill: nope"`, not an exception; a name that's a *callable* skill
   (not knowledge) also returns the unknown-string (Open decision 1).
4. **Progressive disclosure holds** — with `FunctionModel`: the base agent sees the catalog
   `description` (knowledge skills listed) but **not** `read_skill` in `function_tools`;
   after `load_capability("skills")`, `read_skill` is visible. (Mirrors 4b test 5; asserts
   `read_skill` rides the capability, not an eager tool.)
5. **End-to-end through the agent** — `FunctionModel` loads the catalog, calls
   `read_skill("docs")`, and the `ToolReturned` event carries the body; the model's final
   text references it.
6. **Enforcement parity** — a duplicate `read_skill("docs")` in one run is refused by
   `ToolPolicy` with a failed `ToolReturned` (same as 4c test 7, over `read_skill`).
7. **Knowledge-only workspace** — a registry with knowledge skills but no callable tools:
   `is_empty()` is False, the `SkillCatalog` capability is added, `load_capability` reveals
   `read_skill` (the capability isn't skipped — knowledge skills justify it).

## Open decisions

1. **`read_skill` of a *callable* skill name (not knowledge): error or its body?**
   Recommendation: **error** (`"unknown knowledge skill: <name>"`). `read_skill` serves
   *knowledge* skills; serving a callable skill's `SKILL.md` body would be a side channel
   around the tool schema. `knowledge(name)` already returns `None` for non-knowledge
   manifests, so this is the default — pin it in test 3. (Alternative: serve any skill's
   body. Rejected — blurs the `type` axis and could leak a callable skill's instructions
   outside its tool description.)
2. **`read_skill` schema: bare `name: str` vs an enum of known names?** Recommendation:
   **bare `name: str`**. An enum would couple the tool schema to the discovered set
   (rebuilt per workspace) and bloat the schema for many knowledge skills; the catalog
   `description` is the steering hint, the schema stays minimal. The model picks the name
   from the catalog.
3. **Truncation of large bodies?** Recommendation: **none in 4d**. The `ToolPolicy`'s
   per-run budget + the framework's tool-output handling bound pathological cases; a body
   is markdown, not a bulk payload. If a knowledge skill grows huge, that's a signal to
   split it or to revive the offline-compile seam — YAGNI until then. (The event-log
   `_truncate` already caps the `ToolReturned` event's captured result at 2000 chars —
   that's the log, not the model-visible return.)

## Phased landing (Feature 4 close-out)

4d is the final phase of Feature 4. After it lands:
- **4a** (parser + registry + manifest) ✅
- **4b** (SkillCatalog capability + disclosure) ✅
- **4c** (execution seam + `delegate_task` port) ✅
- **4d** (knowledge `read_skill` + polish) — this phase.

4d's "polish" deliverables:
- Run the **framework-skill review** against `building-pydantic-ai-agents`
  (TOOLS-CORE: `Tool(fn)` vs `Tool.from_schema`; ON-DEMAND: capability-owned tools +
  `load_capability`) and `pydantic-ai-harness`, and record findings in the parent doc's
  "Framework-skill review" section. Confirm: `Tool(read_skill)` is the idiomatic path for a
  hand-written typed-arg tool (vs `from_schema` for frontmatter-driven); capability-owned
  `read_skill` hides + reveals correctly; no hand-rolled `skills_list`/`skill_view`
  remains.
- **Finalize the parent doc** (`20260809-feature-4-skill-registry.md`): mark Feature 4
  "implemented"; move 4d into the phased-landing ✅ list; update the main design doc's
  "what is implemented" / "NOT implemented" sections (Feature 4 leaves "in progress"; only
  4d's `read_skill` + the review remain).
- **Verify the deferred-block TODO** in `prompts/blocks.py::default_assembly` is accurate
  (the `skill_catalog` block is the capability `description`, not a prompt block — already
  updated in 4b; 4d confirms no knowledge-specific prompt block is needed either).

## Out of scope / deferred

- **Knowledge-skill templating** (the old `substitute_template_vars` with
  `${PROJECT_ROOT}`/`${SESSION_ID}`). Not ported — `SkillContext` (4c) carries the fields,
  but `read_skill` serves raw markdown (no substitution). If a knowledge skill needs
  runtime variables, that's a later feature (the body would reference them and a future
  render step would substitute — YAGNI until a skill needs it).
- **Per-knowledge-skill `description` vs `body` separation in the catalog.** The catalog
  `description` already shows `name: description`; the body is served on `read_skill`.
  No additional catalog tier.
- **Search over knowledge skills** (`search_tools`). Knowledge skills are capability-owned
  (not searchable), per ON-DEMAND-CAPABILITIES: capability-owned tools stay off the wire
  until reveal. The catalog `description` is the only discovery surface — by design.
