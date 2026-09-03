# Feature 4 — Skill Registry → Tool

**Status:** in progress — Phases 4a + 4b + 4c landed (iteration 4)
**Date:** 2026-08-09 (drafted) · 2026-08-09 (Phase 4a implemented) · 2026-08-09 (Phase 4b implemented) · 2026-08-09 (Phase 4c implemented)
**Lives in:** `corvid-harness` (package `corvid_harness`), Python 3.14
**Depends on:**
- `corvid_harness/deps.py` (`Deps` — the injection seam; grows a `SkillRegistry`)
- `corvid_harness/agent.py` (`build_agent` — the one agent-construction path; attaches the
  catalog capability)
- `corvid_harness/prompts/blocks.py` (`default_assembly` — the deferred `skill_catalog`
  dynamic block registers once this lands)
- `corvid_harness/events/` (the event log — skill calls flow through the same `Hooks` path
  as any tool; `ToolCalled`/`ToolReturned` already exist)
- `corvid_harness/prompts/enforcement.py` (`ToolPolicy` — skill tools are subject to the same
  dedup/budget enforcement as builtin tools)

**Resolved upstream decisions (from `20260808-harness-rewrite-on-pydantic-ai.md`):**
- Q2: **cut the LLM compiler pipeline**; keep a **deterministic** frontmatter → `Tool` mapper
  (one frontmatter parser, one alias resolver, pydantic args). The seam is documented so an
  optional *offline, cached* LLM compile can return later for underspecified skills — YAGNI
  until a real skill needs it.
- The skill catalog registers as a `defer_loading=True` **capability**, not an eager
  system-prompt block (per the framework-skill review).

## Goals

One clean **registry → `Tool`** mapper, written natively on pydantic-ai, that:

1. Discovers `SKILL.md` files (system + project dirs), parses **one** frontmatter schema,
   and builds pydantic-ai `Tool`s from them — no LLM compiler, no `SkillBundle`.
2. Executes skills via their `skill.py` `execute(ctx, arguments)` entrypoint, threaded
   through `RunContext[Deps]` (the one agent-construction path — no second deps-less path).
3. Surfaces the catalog through **progressive disclosure** (`defer_loading=True`): the base
   agent sees a compact catalog + the `load_capability` tool; skill tools appear only after
   the model loads the `SkillCatalog` capability.
4. Routes every skill call through the existing event-log `Hooks` + `ToolPolicy`
   enforcement — skill calls are not a special control flow.
5. Collapses the three duplicated frontmatter parsers and the disconnected `aliases`
   mechanism from the old harness into **one** of each.

## Non-Goals (for this feature)

- The LLM compiler pipeline (`SkillBundle`, `TypedContract`, `ActionTemplate`,
  `compile_skill`, the clustering/contract/verify stages). **Cut.** The seam for a future
  *offline* compile is documented, but no LLM runs at registry time.
- Per-skill knowledge-skill summary/full disclosure levels (the old `skill_view`
  `level="summary"/"full"` over a compiled bundle). With the compiler gone, knowledge
  skills are served as raw markdown on demand (see [Knowledge skills](#knowledge-skills)).
- `skill_manage` (agent-authored create/patch/delete of skills). YAGNI; a later feature.
- Blackboard permission enforcement (`permissions: {blackboard: read_write}`). The
  frontmatter field is parsed and carried; enforcement waits for Feature 2 (Blackboard).
  *(Landed since: reads with Feature 2, writes on 2026-08-15. See the schema section.)*
- Sub-agent skills (`delegate_task`'s nested agent). `delegate_task` becomes a regular
  skill whose `execute` builds an `Agent[Deps]` the standard way — but wiring sub-agent
  *capabilities* (the harness `SubAgents` cap) is Phase 2, not this feature. The skill can
  run standalone; the orchestration polish is later.

## Context: what the research found

Findings from the old `harness_poc` (reference-only; not on the import path):

| Finding | Where |
|---|---|
| The compiler's `SkillBundle` output never feeds tool schemas — `build_skill_tools` builds `Tool`s from raw `SKILL.md` frontmatter; the bundle is only read by the knowledge-skill *view* path | `core/skills/skill_compiler.py`, `core/runtime/pydantic_runtime.py:523-577` |
| Three near-identical YAML-frontmatter parsers | `core/skills/skill_runner.py:306-374`, `core/skills/skill_catalog.py:82-106`, `system_tools/knowledge_tools.py:252-270` |
| `aliases:` frontmatter field is parsed into `SkillMetadata.aliases` but **unused**; the live `_resolve_alias` is a hardcoded static dict — two disjoint mechanisms | `core/skills/skill_runner.py:131-138, :334-335` |
| `type` is the real branching axis: `tool`/`skill` → registered as pydantic-ai tools + executed via `skill.py`; `knowledge` → never a tool, served on demand via `skill_view` | `core/skills/skill_runner.py:64-98` |
| `execute_skill` re-parses `SKILL.md`, dynamically imports `skill.py` via `entrypoint`, builds a `SkillContext`, calls `execute` | `core/skills/skill_runner.py:129-239` |
| Sync-over-async in the runtime; `build_skill_tools` + `build_builtin_tools` are two copies of the same pattern | `core/runtime/pydantic_runtime.py:523-611` |
| Old progressive disclosure: 3 tiers — `<available_skills>` system-prompt block (catalog), `skills_list` (runtime), `skill_view(level)` (on-demand full) | `core/skills/skill_catalog.py:27-69`, `system_tools/knowledge_tools.py` |

## Principles

1. **One agent-construction path.** A skill is a `Tool` built with
   `Tool.from_schema(..., takes_ctx=True)` receiving `RunContext[Deps]` — the same path as
   `FileSystem`/`Shell`. No `SkillContext` second context type; the skill's `execute`
   adapts `RunContext[Deps]` (or we pass a thin `SkillContext` *constructed from* `Deps` —
   see [The execution seam](#the-execution-seam)).
2. **Generic infrastructure comes from the framework.** Progressive disclosure =
   `Capability(defer_loading=True)` + the framework-managed `load_capability` tool. We do not
   hand-roll a `skills_list`/`skill_view` pair. The catalog text is the capability
   `description`; the skill tools are the capability's owned tools.
3. **One parser, one alias resolver.** A single `parse_skill_frontmatter` and a single
   alias table driven by the `aliases:` field. No hardcoded shadow table.
4. **Skill calls are not special.** They flow through the same `Hooks`
   (`before_tool_execute`/`after_tool_execute` → `ToolCalled`/`ToolReturned`) and the same
   `ToolPolicy` (dedup, per-tool budget) as builtin tools. The circuit breaker and
   stop-signal see them identically.
5. **Deterministic by default.** Registry does no LLM work. The seam for an optional
   offline cached compile is a function the registry never calls unless you opt in.
6. **Async throughout.** Discovery and tool builders are async; `execute` is async.

## Architecture overview

```mermaid
graph TD
    subgraph Discovery["Discovery (async, deterministic)"]
        D1["discover_skills(roots) -> list[SkillManifest]"]
        D2["parse_skill_frontmatter(SKILL.md) -> SkillManifest"]
        D3["resolve_alias(name) — driven by frontmatter aliases"]
    end
    subgraph Registry["SkillRegistry (on Deps)"]
        R1["manifests: dict[name, SkillManifest]"]
        R2["build_tools() -> list[Tool] — Tool.from_schema, takes_ctx=True"]
        R3["catalog_text() -> str — name: description per tool/skill"]
    end
    subgraph Capability["SkillCatalog capability (defer_loading=True)"]
        C1["description = catalog_text()"]
        C2["owned tools = build_tools()"]
        C3["instructions = how-to-use-the-catalog (compact)"]
    end
    subgraph Exec["Execution (per call)"]
        E1["tool closure(ctx, **args)"]
        E2["resolve manifest + alias"]
        E3["dynamic import skill.py.execute"]
        E4["adapt RunContext[Deps] -> SkillCall ctx"]
    end
    Agent["Agent[Deps]"] --> Capability
    Capability --> R2 & R3
    R2 --> E1 --> E2 --> E3 --> E4
    Hooks["event Hooks + ToolPolicy"] --> Agent
```

## The SKILL.md frontmatter schema

One parser, one schema. The fields the old harness had, minus what we cut:

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `name` | str | yes | — | the tool name; must be unique across both roots |
| `description` | str | yes | — | tool description (and catalog entry) |
| `type` | `"tool"` \| `"skill"` \| `"knowledge"` | no | `"skill"` | branching axis (see below) |
| `version` | str | no | `""` | |
| `auto_invokable` | bool | no | `True` | gates whether the skill is registered as a tool |
| `parameters` | JSON Schema (dict) | no | `{type: object, properties: {}}` | the tool's `json_schema` |
| `entrypoint` | `{module, function}` | no | `{module: "skill", function: "execute"}` | points to `skill.py` |
| `aliases` | list[str] | no | `[]` | **load-bearing now** — alternate names that resolve to this skill |
| `permissions` | `{<repo>: none\|read\|read_write}` | no | `{}` | **enforced** since 2026-08-15 (see below) |

Changes from the old schema:
- `auto_invokable` default flips to `True` (the old default `False` meant most skills were
  silently unregistered; the rewrite registers by default and lets `auto_invokable: false`
  opt *out* — explicit over silent).
- `aliases` becomes the single source of truth for alias resolution (replacing the
  hardcoded `_resolve_alias` dict).
- `permissions` was carried but not enforced when this was written. It is enforced now, and
  the keys are blackboard repo names, not the `{blackboard, workspace}` sketch above.
  `_KNOWN_REPOS` (`blackboard/permissions.py:42`) is a closed frozenset — `memory`,
  `agent_memory`, `state`, `docs`, `context_map` — and a new repo needs an edit there.
  `registry.py:218` builds `SkillPermissions.from_mapping` from the manifest and passes it
  into the `SkillContext`; `SkillBlackboard._view` (`permissions.py:101-106`) raises
  `PermissionError` on an ungranted read and returns a `replace(view, _can_write=False)` copy
  when the grant is `read`, so the `Writer` methods raise too. Unknown, missing or invalid
  resolves to `none`. The write half landed on 2026-08-15; until then a skill declaring
  `memory: read` could write, because nothing in `src/` ever set `_can_write`
  (`docs/20260815-mindmemos-memory-layer-spec.md` §4.4).

### `type` — the branching axis

- `"tool"` / `"skill"` → registered as a pydantic-ai `Tool` via `Tool.from_schema`,
  executed through `skill.py`. (The old harness distinguished these two subtly; the rewrite
  treats them the same — both are callable tools. The distinction collapses.)
- `"knowledge"` → **never** a tool. Served on demand as raw markdown (the body is the
  payload). See [Knowledge skills](#knowledge-skills).

## Discovery and the registry

`SkillRegistry` lives on `Deps` (the single injection seam). `make_deps` assembles it from
two roots: a **system** skills dir (shipped in the package) and a **project** skills dir
(`<workspace>/corvid-harness/skills/`). On a `name` collision, **first-wins** (system takes
precedence); the collision is recorded, not silently picked.

```python
@dataclass(frozen=True, slots=True)
class SkillManifest:
    name: str
    description: str
    type: Literal["tool", "skill", "knowledge"]
    version: str
    auto_invokable: bool
    parameters: dict[str, Any]  # JSON Schema
    entrypoint: tuple[str, str]  # (module, function)
    aliases: list[str]
    permissions: dict[str, str]
    source: Path  # the SKILL.md path (for knowledge serving + errors)
    body: str  # markdown body (for knowledge skills)
```

Discovery is async, deterministic, and idempotent:

```python
class SkillRegistry:
    def __init__(self, roots: Sequence[Path]) -> None: ...
    async def discover(self) -> None:
        """Glob ``*/SKILL.md`` under each root, parse, dedupe by name (first wins),
        skip ``type == "knowledge"`` for the tool registry (kept in a separate map for
        on-demand serving). Cache by (path, mtime)."""

    def build_tools(self) -> list[Tool]: ...
    def catalog_text(self) -> str: ...
    def resolve(self, name: str) -> SkillManifest | None: ...
```

- **One parser**: `parse_skill_frontmatter(text) -> SkillManifest` (a single YAML-doc
  reader delimited by `---`). No second copy anywhere.
- **Dedup**: first occurrence wins; a later `name` collision in the project dir does not
  shadow the system dir (or vice versa — open; recommend system-first, project-overrides is
  YAGNI until a user asks). The decision is *recorded*, not silently picked.
- **Knowledge skills** are discovered into `self._knowledge: dict[str, SkillManifest]` and
  served by a single `read_skill` tool owned by the catalog capability (see below) — not by
  a separate `skill_view` tool pair.

## The execution seam

The `execute(ctx: SkillContext, arguments: dict)` shape is kept, but `ctx` is built
**from** `RunContext[Deps]`, not a second dependency channel. Entrypoints return their
model-visible value directly.

Two options (decision pending — see [Open questions](#open-questions)):

- **Option A — thin adapter:** the tool closure constructs a `SkillContext` from
  `ctx.deps` (workspace, bus, state, …) and calls `execute(skill_ctx, args)`. Existing
  `skill.py` files port with a one-line import change (`SkillContext` from `corvid_harness`).
  Preserves the `execute` signature while keeping framework types out of skill modules.
- **Option B — pass `RunContext[Deps]` directly:** `execute(ctx: RunContext[Deps],
  arguments)`. No adapter, one context type — but every `skill.py` must learn pydantic-ai's
  `RunContext` and `Deps` shape.

**Recommendation: Option A (resolved).** It keeps `skill.py` authors insulated from the
framework and makes the "skill" concept portable (a skill is a thing with a `SkillContext`,
not a pydantic-ai artifact). The adapter is ~10 lines. The `SkillContext` is a frozen
dataclass built from `Deps` plus per-call fields (`arguments`, `run_id`).

The tool closure (async) — implemented (4c):

```python
async def _execute(ctx: RunContext[Deps], **arguments: Any) -> str:
    # ``name`` is bound per-tool by _make_skill_tool(manifest); resolve the (possibly
    # aliased) name at call time so a re-discovered registry stays the source of truth.
    resolved = ctx.deps.skills.resolve(name)
    skill_ctx = SkillContext.from_run(ctx, skill_name=name, arguments=arguments)
    # Dynamic import by file path (importlib.util) — skills need not be on sys.path;
    # the module is registered under a unique name so same-named skill.py files don't collide.
    module = _import_skill_module(resolved.entrypoint[0], resolved.source.parent)
    fn = getattr(module, resolved.entrypoint[1])
    return str(await _maybe_await(fn(skill_ctx, arguments)))
```

- `Tool.from_schema(function=_execute, name=manifest.name, description=...,
  json_schema=manifest.parameters, takes_ctx=True)`.
- `RunContext[Deps]` is the only injected type; `SkillContext` is derived, not a second
  deps channel.
- The closure is shared (one factory `_make_skill_tool(manifest)`); each `Tool` binds its
  name so the closure can resolve the manifest at call time.
- `_maybe_await` awaits only coroutines, so a sync `execute` (test 6) and an async
  `execute` (`delegate_task`, test 7) both work — the design doc's "async throughout"
  principle is honored without forcing every `skill.py` to be async.

(Draft kept for reference — used an async `import_module_async` that doesn't exist; the
implementation uses sync `importlib.util` import, which is fine inside the async closure.)

```python
# Draft (reference only — superseded by the implementation above):
async def _skill_tool(ctx: RunContext[Deps], **arguments: Any) -> Any:
    manifest = ctx.deps.skills.resolve(_alias_or_name)  # alias resolved here
    skill_ctx = SkillContext.from_run(ctx, arguments)
    mod = await import_module_async(manifest.entrypoint.module, manifest.source.parent)
    fn = getattr(mod, manifest.entrypoint.function)
    return await maybe_await(fn(skill_ctx, arguments))  # async throughout
```

## Progressive disclosure — the `SkillCatalog` capability

Per the framework-skill review, the catalog is a `defer_loading=True` **capability**, not an
eager system-prompt block. This matches the ON-DEMAND-CAPABILITIES guidance: a coherent
bundle (catalog instruction + all skill tools) loaded as a unit, rather than N tiny
per-skill capabilities or a flat tool search.

```python
# Implemented (4b + 4d) — uses the `Capability` helper, not a custom `AbstractCapability`
# subclass (see Framework-skill review: the installed API's `Capability` already accepts
# callable descriptions + a tools list; our bundle is simple). `read_skill` (4d) joins the
# same `tools` list — it loads with the catalog (resolved Q5: owned-by-catalog).
def SkillCatalog(registry: SkillRegistry) -> Capability[Deps]:
    return Capability[Deps](
        id="skills",
        description=lambda ctx: ctx.deps.skills.catalog_text(),  # dynamic, per-run
        instructions=SKILL_USAGE_INSTRUCTIONS,
        defer_loading=True,
        tools=[*registry.build_tools(), _read_skill_tool()],  # read_skill lands in 4d
    )
```

(The draft below assumed `AbstractCapability` with a `get_tools` method; the installed
API has `get_toolset` not `get_tools`, and `Capability` covers our needs. Kept for
reference of the *intent*.)

```python
# Draft (reference only — superseded by the `Capability` implementation above):
class SkillCatalog(AbstractCapability[Deps]):
    def __init__(self, registry: SkillRegistry) -> None:
        super().__init__(id="skills", defer_loading=True)
        self._registry = registry

    def get_description(self):
        def describe(ctx: RunContext[Deps]) -> str:
            return ctx.deps.skills.catalog_text()

        return describe

    def get_instructions(self):
        def load(ctx: RunContext[Deps]) -> str:
            return SKILL_USAGE_INSTRUCTIONS

        return load

    def get_tools(self):
        return self._registry.build_tools() + [self._read_skill_tool()]
```

Runtime semantics (all framework-owned, see ON-DEMAND-CAPABILITIES.md):
- The base agent sees the catalog `description` + `load_capability` — not the skill tool
  schemas.
- The model calls `load_capability("skills")` → the capability's instructions + all owned
  skill tools become visible on the next request.
- Loaded state is reconstructed from message history (`LoadCapabilityCallPart`/`ReturnPart`
  + `ToolAvailabilityDeltaPart`) — durable across REPL/TUI turns (the TUI threads
  `message_history`), no custom persistence.
- `load_capability` stays visible; the tool set stays stable.

Why a single capability, not per-skill capabilities or tool search:
- Skills share one instruction set ("how to call a skill") — a bundle, not a flat catalog.
- "Prefer a few coherent capability bundles over dozens of tiny capabilities" (ON-DEMAND).
- Tool search (`search_tools`) is for *individually* discoverable tools with no shared
  instructions; skills are the opposite (shared `SkillContext` + shared calling convention).

### Knowledge skills

A `"knowledge"` skill is never a tool. It is served on demand by a single `read_skill`
tool owned by the catalog capability (so it loads with the catalog):

```python
# Implemented (4d) — see `skills/capability.py`. `read_skill` is hand-written with a
# typed `name: str` annotation, so `Tool(read_skill)` infers the schema (contrast with
# the frontmatter-driven skill tools, which use `Tool.from_schema`).
async def read_skill(ctx: RunContext[Deps], name: str) -> str:
    """Return the markdown body of a knowledge skill by name (or alias).

    Knowledge skills are not callable tools; call this to load their full content.
    """
    manifest = ctx.deps.skills.knowledge(name)
    if manifest is None:
        return f"unknown knowledge skill: {name}"
    return manifest.body
```

- One tool, one call, raw markdown. No `level="summary"/"full"` tiers (those depended on the
  compiled `SkillBundle`, which is cut). The seam for richer disclosure is the optional
  offline compile (YAGNI).
- The catalog `description` lists knowledge skills separately ("Knowledge skills
  (call `read_skill(name)` to load): `developer-pedagogy`, `...`").
- `knowledge(name)` resolves by canonical name **or** frontmatter alias, and returns `None`
  for an unknown name **or** a name that resolves to a callable (non-knowledge) skill
  (Open decision 1: serving a callable skill's `SKILL.md` body would be a side channel
  around its tool schema). The unknown path returns a plain error string, not an exception.
- Aliases are registered for knowledge skills too (4d: 4a's alias contract holds for
  knowledge), so `read_skill(alias)` resolves.

## Enforcement & the event log

Skill tools flow through the **same** `Hooks` and `ToolPolicy` as `FileSystem`/`Shell`:

- `before_tool_execute` → `ToolCalled` (already published in `agent.py`).
- `after_tool_execute` → `ToolReturned` (already published; `failed` set by the enforcement
  hook on refusal).
- The `tool_execute` **wrap** hook enforces dedup + `max_calls_per_run` per skill, raising
  `ToolFailed` (and publishing a failed `ToolReturned`) — no new code; skill tools are just
  tools.
- The circuit breaker counts skill failures via `ToolReturned(failed=...)` identically.
- The stop-signal hook inspects skill results for `orchestrator_action_required` JSON
  identically.

**No skill-specific control flow.** This is the point: a skill is a `Tool`; the control
plane treats it uniformly.

## What we cut (from the old harness)

- The LLM compiler pipeline (`compile_skill`, `SkillBundle`, `TypedContract`,
  `ActionTemplate`, clustering/contract/verify stages, `.skill_bundle.json` persistence).
- The three duplicated frontmatter parsers → one.
- The hardcoded `_resolve_alias` shadow table → frontmatter `aliases` is the source.
- `build_skill_tools` + `build_builtin_tools` duplication → one `build_tools()`.
- `skill_view`'s `level="summary"/"full"` disclosure tiers (depended on the bundle).
- `skill_manage` (agent-authored skill CRUD) — YAGNI.
- `SkillContext` as a *second* deps channel → derived from `Deps` (Option A).

## What we keep (from the old harness)

- The `SKILL.md` frontmatter shape (fields, `type` axis, `entrypoint` convention).
- The `execute(ctx, arguments)` contract through the thin context adapter.
- The dynamic-import execution path (`skill.py` imported from the skill's dir).
- The 3-tier *idea* of disclosure (catalog → load → call), now expressed as one
  `defer_loading=True` capability instead of three hand-built tools.
- Discovery from two roots (system + project).

## Package / layout

New package `corvid_harness/skills/`:

```
corvid_harness/skills/
  __init__.py          # public surface: SkillRegistry, SkillManifest, SkillContext
  manifest.py          # SkillManifest, parse_skill_frontmatter (the one parser)
  registry.py          # SkillRegistry: discover, build_tools, catalog_text, resolve
  capability.py        # SkillCatalog (AbstractCapability[Deps]), read_skill tool
  context.py           # SkillContext (frozen dataclass, from_run adapter)
  catalog.py           # SKILL_USAGE_INSTRUCTIONS (the load-time instruction text)
  system_skills/        # bundled skills (e.g. a ported delegate_task, eventually)
```

Wiring:
- `Deps` gains `skills: SkillRegistry`. `make_deps` constructs it from the system skills
  dir + `<workspace>/corvid-harness/skills/` and calls `await skills.discover()`.
- `build_agent` adds `SkillCatalog(deps.skills)` to `capabilities`.
- `default_assembly()`'s deferred `skill_catalog` dynamic block is **removed** from the
  to-do list — the catalog is the capability `description`, not a prompt block. (The
  `context_map` block remains deferred for Feature 3.)

## TDD plan

Spy-first against in-memory fakes, then integration against `FunctionModel` (real tools,
no provider):

1. **`parse_skill_frontmatter`** — golden examples: a `tool` skill, a `knowledge` skill, a
   skill with `aliases`, a skill missing `name` (raises). One parser, contract-pinned.
2. **`SkillRegistry.discover`** — a temp dir with two `SKILL.md`s; assert manifests, dedup
   on name collision, knowledge skills land in `_knowledge` not `_tools`.
3. **`SkillRegistry.resolve`** — resolves by name and by alias; the alias table is driven
   by frontmatter `aliases` (the hardcoded-shadow-table wart is gone — assert an alias from
   frontmatter resolves).
4. **`build_tools`** — each manifest with `auto_invokable` becomes a `Tool` with the right
   `name`/`json_schema`/`takes_ctx=True`; `auto_invokable: false` is skipped; knowledge
   skills produce no tool.
5. **`SkillCatalog` progressive disclosure** — with `FunctionModel`, assert the base agent
   sees the catalog `description` but **not** the skill tool schemas; after
   `load_capability("skills")` the skill tools are visible. (Use the
   `last_model_request_parameters.function_tools` inspection pattern from the skill
   examples.)
6. **Execution end-to-end** — a temp `skill.py` with `async def execute(ctx, args)`;
   `FunctionModel` issues the tool call; assert the closure resolves the manifest, imports
   `skill.py`, calls `execute`, returns its result.
7. **Enforcement parity** — a skill called twice with identical args is refused by
   `ToolPolicy` and a failed `ToolReturned` is published (same test as builtin tools, over a
   skill tool).
8. **Knowledge serving** (4d) — `read_skill("foo")` returns the body; an alias resolves;
   an unknown name (and a callable skill name) returns the error string; progressive
   disclosure holds (`read_skill` hidden until `load_capability`); a duplicate `read_skill`
   call is refused by `ToolPolicy`; a knowledge-only workspace still offers `read_skill`.
   See `docs/20260809-feature-4-phase-4d-knowledge-serving.md` (7 tests).

## Phased landing

- **4a — Parser + registry + manifest (no agent): ✅ landed.** `manifest.py`
  (`SkillManifest` frozen `kw_only` dataclass + `parse_skill_frontmatter`, the one parser),
  `registry.py` (`SkillRegistry`: async `discover` globs `*/SKILL.md` under ordered roots,
  first-wins on `name` collision with logging, splits `tool`/`skill` vs `knowledge`;
  `resolve` by name **or** frontmatter `aliases:` (4d: aliases now registered for
  knowledge skills too); `build_tools` →
  `Tool.from_schema(takes_ctx=True)` per `auto_invokable` manifest; `catalog_text`; 4c-bound
  `_make_skill_tool` returns the manifest name as a stub). 16 tests in `tests/test_skills.py`
  pin parser golden examples, discover/dedup, alias resolution, build_tools shape + gates,
  and `catalog_text`. `pyrefly` clean.
- **4b — Capability + disclosure: ✅ landed.** `capability.py`
  (`SkillCatalog(registry) -> Capability[Deps]`, `id="skills"`, `defer_loading=True`,
  callable `description` reading `ctx.deps.skills.catalog_text()`, `instructions`=
  `SKILL_USAGE_INSTRUCTIONS`, `tools=registry.build_tools()`) + `catalog.py`
  (`SKILL_USAGE_INSTRUCTIONS`, the shared calling convention). `Deps` gained
  `skills: SkillRegistry`; `make_deps` constructs from system (`skills/system_skills/`)
  + `<workspace>/corvid-harness/skills/` roots and calls `discover()` synchronously.
  `build_agent` appends `SkillCatalog` **only when the registry is
  non-empty** (an empty workspace advertises no pointless `load_capability`). Circular
  imports are contained in the `make_deps()` composition root. Test 5 pins progressive disclosure (catalog
  description in instructions, skill tool hidden until `load_capability("skills")`, then
  visible) via `info.function_tools` inspection (FunctionModel has no
  `last_model_request_parameters`).
- **4c — Execution seam: ✅ landed.** `context.py` (`SkillContext` frozen dataclass;
  `SkillContext.from_run(ctx, *, skill_name, arguments)` thin adapter
  built from `Deps` — carries `workspace`/`bus`/`state`/`skills`/`run_id`/`skill_name`/
  `arguments`; NOT the old `BlackboardDatabase`/`HarnessConfig`/`SkillPermissions` which
  are unbuilt). `registry.py`'s tool closure (async) resolves the manifest, builds a
  `SkillContext`, dynamically imports `skill.py` from the manifest's dir via
  `importlib.util` (file-path import, unique module name), calls `execute(skill_ctx, args)`,
  `await`s if needed (`_maybe_await`) and stringifies the result for the model.
  **`delegate_task` ported** from the old harness against `SkillContext`: persona +
  objective + context, `DelegatedTaskOutput` structured output
  (`model_rebuild` for the dynamic-import namespace), persona loaded from
  `<workspace>/corvid-harness/personas/` (default inline fallback), a minimal sub-agent
  (`Agent(output_type=..., retries={"output": 2})`, no full `build_agent`), `execute` is
  **async** (`await agent.run`) — cutting the old sync-over-async `run_sync` inside a tool
  handler (a rewrite Non-Goal/findings item). Blackboard memory write deferred (Feature 2).
  Tests 6-7 (execution end-to-end with a temp skill + enforcement parity) + 5
  `delegate_task` tests (discovery, mock-mode execution, validation, persona-load, and a
  full agent-tool-seam run).
- **4d — Knowledge serving (`read_skill`) + polish: ✅ landed.** `capability.py`
  gained the hand-written `async def read_skill(ctx, name)` (returns `manifest.body` or
  `"unknown knowledge skill: <name>"`; the unknown path is a plain error string, not an
  exception — Open decision 1) and the `_read_skill_tool()` factory returning
  `Tool(read_skill)` (annotation-inferred schema; contrast with the frontmatter-driven
  `Tool.from_schema` the callable skill tools use). `read_skill` joins `SkillCatalog`'s
  `tools` list (`[*registry.build_tools(), _read_skill_tool()]`) so it loads with the
  catalog (resolved Q5: owned-by-catalog) — never an eager tool or a second capability.
  `registry.py` `_register` was refactored to register frontmatter aliases for knowledge
  skills too (the 4a alias contract now holds for knowledge): a shared `_register_aliases`
  helper is called for both branches, with an `alias not in self._knowledge` guard added
  (an alias can't shadow a knowledge name). `knowledge(name)` resolves by name or alias and
  returns `None` for an unknown name or a callable (non-knowledge) skill. Tests 1-7 (4d
  TDD plan): body, alias resolution, unknown name (incl. a callable skill name),
  progressive disclosure (`read_skill` hidden until `load_capability("skills")`),
  end-to-end (`ToolReturned` carries the body), enforcement parity (duplicate `read_skill`
  refused by `ToolPolicy`), and a knowledge-only workspace (`is_empty()` False →
  capability added → `read_skill` visible). `pyrefly` + `ruff` clean. See
  `docs/20260809-feature-4-phase-4d-knowledge-serving.md`. **Feature 4 complete.**

## Open questions (resolved)

1. ~~**`SkillContext` adapter (Option A) vs `RunContext[Deps]` direct (Option B)?**~~
   → **resolved: Option A** — thin `SkillContext` adapter built from `RunContext[Deps]`;
   insulates `skill.py` authors from the framework (~10-line adapter).
2. ~~**System-vs-project precedence on `name` collision:**~~ → **resolved: first-wins**
   (system skills take precedence; a later `name` in the project dir does not shadow).
   The collision is *recorded* (logged), not silently picked.
3. ~~**Skills dir location:**~~ → **resolved: `<workspace>/corvid-harness/skills/`**
   (a `corvid-harness/skills/` dir at the workspace root; system skills ship in the package).
4. ~~**`auto_invokable` default:**~~ → **resolved: `True`** — register by default;
   `auto_invokable: false` opts out. Explicit opt-out over silent non-registration.
5. ~~**`read_skill` ownership:**~~ → **resolved: owned-by-catalog** — the `read_skill`
   tool is owned by the `SkillCatalog` capability, so it loads with the catalog.
6. ~~**Catalog `description` scope:**~~ → **resolved: all** — the catalog lists every
   skill (tool/skill + knowledge); it is the model's only steering hint.

## Framework-skill review (post-4b)

Re-reviewed against `building-pydantic-ai-agents` (TOOLS-CORE: `Tool.from_schema`,
ON-DEMAND: `defer_loading`/`load_capability`/`Capability`) during 4b implementation:
- **`Tool.from_schema(takes_ctx=True)`** is the idiomatic path for frontmatter-driven
  tools — confirmed. Args are NOT validated (passed as kwargs), which suits our
  `**arguments` closure. Each tool's `ToolDefinition.parameters_json_schema` round-trips
  the frontmatter `parameters`.
- **`Capability` (not `AbstractCapability`) is the right base for `SkillCatalog`.** The
  draft assumed `AbstractCapability` because it expected a `get_tools` method. The
  installed API has `get_toolset` (not `get_tools`), and the `Capability` convenience
  helper already accepts a callable `description` (reads `ctx.deps.skills.catalog_text()`
  per run), static `instructions`, and a `tools` list — everything we need. Our bundle is
  simple (description + instructions + function tools — no hooks, model settings, native
  tools, or wrapper toolsets), so `Capability` is the idiomatic base per the framework
  guidance ("use `AbstractCapability` for model settings, hooks, native tools, wrapper
  toolsets, or custom per-run logic"). `read_skill` (4d) joins the same `tools` list.
- **Progressive disclosure verified end-to-end.** The base agent sees the catalog
  `description` in instructions (`"The following capabilities are deferred..."` + the
  `skills` entry) and only `load_capability` in `function_tools`. After
  `load_capability("skills")`, a `LoadCapabilityReturnPart` carries the instructions and
  a system message announces the now-available tools; the skill tools appear in the next
  request's `function_tools`. `load_capability` stays visible (stable tool set). Inspected
  via `info.function_tools` inside the `FunctionModel` callable — `FunctionModel` has no
  `last_model_request_parameters` (only `TestModel` does), so the in-model-function capture
  pattern is the robust inspection path.
- **History-replay story** (to re-verify in 4c/4d across REPL/TUI `message_history`
  threading): `LoadCapabilityCallPart`/`LoadCapabilityReturnPart` + `ToolAvailabilityDeltaPart`
  reconstruct loaded state from history — framework-owned, no custom persistence.
- **No hand-rolled `skills_list`/`skill_view` remains** — the framework's `load_capability`
  is the only discovery surface.
- **API note for future phases:** `AgentCapability` is `AbstractCapability | Callable[...]`;
  `build_agent` annotates `capabilities: list[AbstractCapability[Deps]]` so pyrefly accepts
  the mixed list (FileSystem/Shell/Hooks/Capability are all `AbstractCapability`).

### Framework-skill review (post-4d — Feature 4 close-out)

Re-reviewed against `building-pydantic-ai-agents` (TOOLS-CORE: `Tool(fn)` vs
`Tool.from_schema`; ON-DEMAND: capability-owned tools + `load_capability`) and
`pydantic-ai-harness` during 4d implementation:
- **`Tool(read_skill)` is the idiomatic path for a hand-written typed-arg tool** —
  confirmed. `read_skill` is hand-written with a typed `name: str` annotation, so
  `Tool(read_skill)` infers `name="read_skill"`, `takes_ctx=True` (from the
  `RunContext[Deps]` first param), and `json_schema={name: str}` from the annotation; the
  docstring is the tool description. This is the deliberate contrast with the
  frontmatter-driven skill tools (4c), which use `Tool.from_schema` with a JSON Schema
  from the manifest. Two paths, one seam — chosen by authoring mode, not ad hoc.
- **Capability-owned `read_skill` hides + reveals correctly** — re-verified end-to-end
  (4d test 4). `read_skill` rides the `SkillCatalog` capability's `tools` list, so the
  base agent sees the catalog `description` (knowledge skills listed) but NOT `read_skill`
  in `function_tools`; after `load_capability("skills")` it appears alongside the callable
  skill tools. It is never an eager tool or a second capability (resolved Q5: owned-by-
  catalog). A knowledge-only registry (no callable tools) is non-empty (`is_empty()`
  checks `_tools and _knowledge`), so the capability is still added and `read_skill` is
  offered.
- **`read_skill` is an ordinary tool — no knowledge-specific control flow** — verified.
  It flows through the same `Hooks` (`ToolCalled`/`ToolReturned`) and `ToolPolicy` (dedup;
  a duplicate `read_skill("docs")` within a run is refused, producing a failed
  `ToolReturned` — 4d test 6, same as 4c test 7 over a callable skill). Knowledge serving
  is *not* a special path.
- **No hand-rolled `skills_list`/`skill_view`/`skill_manage` remains** — confirmed. The
  catalog `description` (4b) is the only discovery surface; `read_skill` (4d) is the only
  knowledge-serving surface. The old harness's 3 knowledge tools collapse to one.
- **`knowledge(name)` resolves by name or alias** — the 4d registry fix (aliases now
  registered for knowledge skills too) closes the gap the spec's "Depends on (landed)"
  claimed: `_register` registers frontmatter aliases for both `tool`/`skill` and
  `knowledge`, so `read_skill(alias)` resolves. 4a's alias contract holds for knowledge.
