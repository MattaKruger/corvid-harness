# Harness Rewrite: pydantic-ai-native Architecture

**Status:** in progress — foundation + prompt composition + control plane + TUI + Feature 4a/4b/4c landed (iteration 7)
**Date:** 2026-08-08 (drafted) · 2026-08-09 (foundation implemented) · 2026-08-09 (Feature 5 skeleton) · 2026-08-09 (control plane) · 2026-08-09 (TUI) · 2026-08-09 (Feature 4a) · 2026-08-09 (Feature 4b) · 2026-08-09 (Feature 4c)
**Lives in:** a fresh repo, `corvid-harness` (package `corvid_harness`, Python 3.14). The old
`harness_poc/*` code is reference-only and not on the import path.
**Resolved decisions** (see [Open questions](#open-questions-to-iterate)):
- Package location → **fresh repo** `corvid-harness` (was Open Q1).
- Adopt `pydantic-ai-harness` **now** — version-compat confirmed: `pydantic-ai v2.27.0` +
  `pydantic-ai-harness v0.18.1` (`pydantic-ai-slim>=2.18.0` satisfied) (was Open Q4).
- Name/codename → **corvid-harness** / `corvid-harness` (was Open Q6).

### What is implemented so far

The original Phase 0 did too much; we started from `pydantic-ai-harness` and landed the
**event spine** + the **one `Agent[Deps]` path** + a conversational REPL, deferring the
blackboard and everything downstream. Concretely, in `src/corvid_harness/`:

- **Event-sourced spine** (`events/`): one typed, immutable `BaseEvent` hierarchy (pydantic,
  `frozen=True`) with a `type` discriminator + `register_event` registry; concrete events
  `SessionStarted`, `ToolCalled`, `ToolReturned`, `AssistantResponded`. `EventStore` is an
  append-only log (in-memory or SQL-backed), assigning monotonic offsets.
  `EventBus` is the **only** write path: `publish()` = append (under a lock) + dispatch the
  `EventEnvelope` to sync **and** async subscribers in order (read-your-writes).
  `SessionState` is the live session projection; `EventBus.replay()` rebuilds every
  subscriber from the complete log at startup.
- **One agent-construction path** (`agent.py`, `deps.py`): `Agent[Deps, str]` built via
  `build_agent(deps, *, model=None)` (wiring-factory pattern, no module globals).
  `Deps(workspace, bus)` is the single injection seam; `make_deps(workspace)` assembles
  store + bus.
- **Generic infra from the harness** (`agent.py`): `FileSystem` + `Shell` capabilities
  attached; the run is recorded on the event log via `Hooks` (`before_run`/`before_tool_
  execute`/`after_tool_execute`/`after_run` → events) — hooks, not hand-wrapped tools.
- **Multi-provider model config** (`config.py`, `.env`): `PROVIDER` selects `azure` (default)
  or `anthropic`. Azure: `AZURE_OPENAI_*` → `OpenAIChatModel(deployment, AzureProvider(...))`.
  Anthropic: `ANTHROPIC_API_KEY`/`ANTHROPIC_MODEL` → `AnthropicModel(model, AnthropicProvider)`.
  `default_model()` dispatches; `build_agent(model=None)` uses it.
- **Conversational REPL** (`__init__.py`): `run_repl(agent, deps, inputs=, session=, out=)` threads
  `message_history` across turns; `chat()` wraps it with stdin/stdout; `main()` is the
  console entry with a clear "provider not configured" message. Both console scripts take
  `--session NAME` to resume a conversation (`docs/20260815-memory-scope-and-provenance.md` §1).
- **Test harness** (`tests/`): `FunctionModel` for controlled/zero-tool runs (we use it over
  `TestModel` — `TestModel` auto-calls every tool with dummy args, which mutates the real
  workspace via FileSystem/Shell). 16 tests pass; `pyrefly` clean (0 errors).
- **Data-driven system-prompt composition** (`prompts/`): the ACDL `S:` block is replaced by an
  ordered list of `PromptBlock`s — `StaticBlock(name, text)` (registered once, non-dynamic) and
  `DynamicBlock(name, render(ctx))` (registered with `dynamic=True`). `register_prompt_blocks`
  splits at registration time; `default_assembly()` is soul → state → tool_policy → tool_budget →
  truncation, in order (pydantic-ai emits `instructions` first, then registered functions in
  registration order). Soul is a trimmed `soul.md` (the old charter, minus references to unbuilt
  machinery). The state block is dynamic and reads the live `SessionState` projection from
  `ctx.deps.state`.
- **Tool-policy enforcement as hooks** (`prompts/enforcement.py`): a mutable `ToolPolicy` held
  on `Deps` (by reference) enforces a per-run duplicate-call guard + per-tool `max_calls_per_run`
  budget via the `tool_execute` *wrap* hook — a refused call raises `ToolFailed` (the idiomatic
  pydantic-ai failure primitive: the model sees a real failed-tool result, no retry budget
  consumed) **without** invoking the tool handler. Per-run counters reset at `before_run`. The
  policy *text* (`TOOL_BUDGET` block) tells the model what happens; the hook enforces it.
- **`Deps` grew**: now `(workspace, bus, state: SessionState, tool_policy: ToolPolicy,
  run_control: RunControl)`; `make_deps` subscribes both projections to the bus.
- **Control plane** (`control/`): `RunPaused` (a custom exception raised by hooks to abort the
  run — NOT `ToolFailed`; verified via the skill that a custom exception propagates and aborts
  `agent.run`) + `RunControl` projection (consecutive-failure count from the log) + a
  stop-signal hook (`orchestrator_action_required` → surface content unchanged) + a circuit
  breaker hook (`max_retries` consecutive failures → trip). Most budgets are `UsageLimits`
  (framework-owned, `UsageLimitExceeded`); the custom breaker owns only the consecutive-failure
  budget. `build_agent(assembly=...)` parametrizes the prompt assembly (Phase 2 seam). See
  `docs/20260809-control-plane.md`.
- **Event-spine enrichment**: `ToolReturned.failed: bool`; the enforcement hook publishes a
  failed `ToolReturned` when it raises `ToolFailed`, so the log stays the source of truth for
  the failure count.
- **TUI** (`tui.py`): a Textual app driving `agent.iter()`. `CorvidHarnessTUI(App)` with a Header, a
  `RichLog` transcript, a live-stream `Static`, an `Input`, and a status `Static`. `_execute`
  streams `PartStartEvent`/`PartDeltaEvent` (`TextPartDelta`/`ThinkingPartDelta`) to the live
  stream and `FunctionToolCallEvent`/`FunctionToolResultEvent` to the transcript; the final
  output lands at the `EndNode`. `RunPaused`/`UsageLimitExceeded` are caught. `run_tui(model=, session=)` +
  `main()`; the `corvid-harness-tui` console script in `pyproject.toml`. `textual==8.2.8` added. 3
  headless tests via `app.run_test()` with `FunctionModel(stream_function=...)`.
- **Feature 4a — Skill registry parser + registry** (`skills/`): one frontmatter parser
  (`parse_skill_frontmatter`) + one manifest (`SkillManifest`, frozen `kw_only` dataclass) +
  `SkillRegistry` with async `discover()` (glob `*/SKILL.md` under ordered roots, first-wins on
  `name` collision, collision logged), `resolve(name)` (canonical name **or** frontmatter
  `aliases:` — the old hardcoded shadow table is gone), `build_tools()` (one
  `Tool.from_schema(takes_ctx=True)` per `auto_invokable` tool/skill manifest; knowledge +
  `auto_invokable: false` produce no tool), and `catalog_text()`. No agent wiring yet — 4b wires
  the `SkillCatalog` capability into `Deps` + `build_agent`. See
  `docs/20260809-feature-4-skill-registry.md`.
- **Feature 4b — SkillCatalog capability + disclosure** (`skills/capability.py`,
  `skills/catalog.py`): `SkillCatalog(registry)` builds a deferred
  `Capability(id="skills", defer_loading=True, description=<callable reading
  ctx.deps.skills.catalog_text()>, instructions=SKILL_USAGE_INSTRUCTIONS,
  tools=registry.build_tools())`. Wired into `build_agent` (skipped when the registry is
  empty, so an empty workspace advertises no pointless `load_capability`) and into `Deps`
  (new `skills: SkillRegistry` field; `make_deps` constructs from system +
  `<workspace>/corvid-harness/skills/` roots and discovers synchronously). Progressive disclosure
  verified: the base agent sees the catalog description in instructions + `load_capability`
  only; after `load_capability("skills")` the skill tools appear. Uses the `Capability`
  convenience helper (not `AbstractCapability`) — the installed API's `Capability` already
  accepts callable descriptions + a tools list; our bundle is simple (no hooks/model
  settings), so `Capability` is the idiomatic base per the framework-skill guidance. See
  `docs/20260809-feature-4-skill-registry.md`.
- **Feature 4c — Execution seam + delegate_task port** (`skills/context.py`,
  `skills/registry.py`, `skills/system_skills/delegate_task/`):
  `SkillContext` (frozen dataclass) is a thin adapter built from `RunContext[Deps]`
  via `SkillContext.from_run(ctx, *, skill_name, arguments)` — carries `workspace`/`bus`/
  `state`/`skills`/`run_id`/`skill_name`/`arguments` plus its permitted blackboard view.
  The tool closure resolves the manifest,
  builds a `SkillContext`, dynamically imports `skill.py` from the manifest's dir
  (`importlib.util` by file path, unique module name), calls `execute(skill_ctx, args)`,
  `await`s if needed, and stringifies the returned value for the model. `delegate_task`
  uses `SkillContext`: persona + objective + context, `DelegatedTaskOutput`
  structured output, persona loaded from `<workspace>/corvid-harness/personas/`, a minimal
  sub-agent (`Agent(output_type=..., retries={"output": 2})`, no full `build_agent`),
  `execute` is **async** (`await agent.run`) — cutting the old sync-over-async `run_sync`
  inside a tool handler. The blackboard memory write is deferred (Feature 2). See
  `docs/20260809-feature-4-skill-registry.md`.
- **Feature 4d — Knowledge serving (`read_skill`) + polish** (`skills/capability.py`,
  `skills/registry.py`): the hand-written `async def read_skill(ctx, name)` tool returns a
  knowledge skill's markdown body (or `"unknown knowledge skill: <name>"` — a plain error
  string, not an exception; a callable-skill name also hits the unknown path, Open decision
  1), built via `Tool(read_skill)` (annotation-inferred schema — the deliberate contrast
  with the frontmatter-driven `Tool.from_schema` the callable skill tools use). It joins
  `SkillCatalog`'s `tools` list so it loads with the catalog (resolved Q5: owned-by-catalog)
  — never an eager tool or a second capability. `registry._register` was refactored to
  register frontmatter aliases for knowledge skills too (a shared `_register_aliases`
  helper; 4a's alias contract now holds for knowledge), closing a gap the 4d spec's
  "Depends on (landed)" claimed. `read_skill` flows through the same `Hooks`/`ToolPolicy`
  as any tool (no knowledge-specific control flow). 7 tests (body, alias, unknown,
  progressive disclosure, end-to-end, enforcement parity, knowledge-only workspace).
  **Feature 4 complete.** See `docs/20260809-feature-4-phase-4d-knowledge-serving.md`.
- **Test harness**: 71 tests pass; `pyrefly` clean (0 errors, 1 intentional suppressed);
  `ruff` clean on the skills package + tests.

### What is NOT implemented yet

Blackboard/Postgres (Feature 2) — **2a landed** (durable log + Session/State/Memory
repos + per-repo permissions + the `delegate_task` memory write + the SQLAlchemy/Alembic
storage seam, selected by `DATABASE_URL`); 2b (PEEK storage: Docs/ContextMap tables +
pgvector) + PEEK logic (Feature 3) + orchestration (Phase 2 capabilities: SubAgents,
Planning, StepPersistence, RepoContext) remain. History compaction landed on 2026-08-16 as
one `TieredCompaction` capability; see
[`docs/superpowers/specs/2026-08-16-history-compaction-design.md`](./superpowers/specs/2026-08-16-history-compaction-design.md).
Feature 5's *skeleton* + the *control plane* are landed (composition + enforcement +
stop-signal + circuit breaker + `assembly=` seam). **Feature 4 is complete — Phases 4a +
4b + 4c + 4d landed** (parser + registry + manifest + the `SkillCatalog` capability +
progressive disclosure + the `SkillContext` execution seam + a ported `delegate_task` + the
`read_skill` knowledge-serving tool + polish/close-out). The deferred `skill_catalog` prompt
block is **removed** from the todo — it is the `SkillCatalog` capability `description`
(landed 4b). The deferred `context_map` block (Feature 3) still waits on its data source.
The control plane's open sub-decision — whether to count tool *handler* exceptions (not just
policy refusals) as failures — is deferred until a real failure mode needs it. All open
questions are now resolved.

## Goals

Build a **new harness** that keeps the five features the current POC proved out, but is
written **natively on pydantic-ai** so the generic agent machinery stops being bespoke code:

1. Event-sourced architecture
2. Blackboard (PostgreSQL) database design
3. PEEK context map
4. Skill compiler
5. ACDL specs (& the concept of enforcement)

Secondary goal: shed the accumulated weight — dual event streams, a 1,273-line database
monolith, a 1,200-line compiler whose output is unused, a 1,000-line DSL whose turn-loop
grammar never runs, and a redundant dual-mode `v2` split.

## Non-Goals (for this rewrite)

- Port every existing sub-system 1:1. Features are *redesigned toward their minimal core*.
- Preserve the `v2/` `pipeline`/`react` dual-mode split.
- Ship new features beyond what the five features require.

## Context: what the research found

These findings drive the design decisions below.

| Finding | Where |
|---|---|
| Not truly event-sourced on the write side: durable state is mutated in-place (JSON blobs, `version++`, `dirty`) and events are appended as a side effect | `core/storage/database.py`, `core/events/` |
| Two parallel event streams (`BaseEvent` + `ContextMapEvent`) with two registries and a `ContextEventBridge` hack; double-wrapped payloads | `core/events/events.py`, `core/events/context_map_events.py` |
| Monolithic 1,273-line `BlackboardDatabase` spanning 6+ domains; fragile `__getattr__` permission proxy keyed off a hardcoded `_WRITE_METHODS` set | `core/storage/database.py`, `blackboard_proxy.py` |
| PEEK: the Distiller Agent (`output_type=DistilledBatch`) is clean and worth keeping; 3 embedding stacks + materializer hidden behind a *skill* indirection + CopT gate logic split 3 ways | `core/context_map/*` |
| Skill compiler's `SkillBundle` output never feeds tool schemas (tools come from raw `SKILL.md` frontmatter); duplicated frontmatter parsers; sync-over-async | `core/skills/skill_compiler.py`, `core/runtime/pydantic_runtime.py` |
| ACDL: only the `S:` system-prompt block executes; the turn-loop grammar (`RoleFrag`, `ForEach`, `ACTION_RECORD`, `GoalLoop`) is parsed but never run | `core/acdl/*`, `corvid_harness_react.acdl` |
| `v2` over-engineered: deps-less sub-agent with a module-global `_skill_runner`, duplicated monolithic-vs-event-driven orchestrator, hand-rolled thread pool, `dict`/JSON plumbing | `harness_poc/v2/*` |

## Principles

1. **One agent-construction path.** Every agent — primary and sub-agent — is built the
   same way: `Agent[Deps, Output]` with `deps_type=Deps` injected via `RunContext`. No
   module globals, no second, deps-less construction path.
2. **The event log is the source of truth.** Writes append typed events to one log;
   projections (session state, context map) are *derived*, not mutated blobs. No
   in-place mutation with side-effect events.
3. **Generic infrastructure comes from the framework.** Shell, filesystem, sub-agents,
   planning, compaction, tool-output limits, step persistence → `pydantic-ai-harness`
   capabilities. Compatibility is verified with `pydantic-ai 2.27.0` and
   `pydantic-ai-harness 0.18.0`; only domain-specific value is bespoke.
4. **Apply the pydantic-ai skill conventions** (see [Framework conventions](#framework-conventions)).
5. **Keep the concept, cut the ceremony.** ACDL → data-driven prompt blocks; compiler →
   decide its seam deliberately.

## Architecture overview

Solid lines are implemented; dashed are pending. The event spine is live and is the
source of truth; the agent run publishes to it via hooks.

```mermaid
graph TD
    Run["agent.run (pydantic-ai)"] -->|Hooks| Bus["EventBus — the only write path"]
    Bus -->|append| Store["EventStore / SqlEventStore"]
    Bus -->|dispatch envelope| Proj["SessionState · RunControl · Blackboard"]
    Store -->|startup replay| Bus
    Run --> Cap1["FileSystem / Shell (harness)"]
    Run --> Prov["provider config: azure / anthropic"]
    Cap2["SubAgents / Planning / Compaction / StepPersistence / RepoContext"] -.-> Run
    D2["Blackboard repos (split, Postgres)"] -.-> Bus
    D3["PEEK: Distiller + Cartographer"] -.-> Run
    D4["Skill registry -> Tools"] -.-> Run
    D5["Data-driven system-prompt blocks"] --> Run
    Enf["ToolPolicy: dedup + budget hook"] --> Run
```

## Feature-by-feature design

### 1. Event-sourced architecture ✅ implemented (spine)

**Goal:** one typed, append-only event log that is the source of truth, with subscribed projections.

**Landed** (`src/corvid_harness/events/`):
- Single `BaseEvent` hierarchy (pydantic, `frozen=True`), one `EVENT_REGISTRY`,
  `register_event`/`deserialize_event` for serialization. Concrete events: `SessionStarted`,
  `ToolCalled`, `ToolReturned`, `AssistantResponded`.
- `EventStore` — append-only log, async `append`/`read`, monotonic offsets, `last_offset`.
  PostgreSQL-backed by default; tests explicitly select the in-memory store or SQLite.
- `EventBus` — the write boundary. `publish(event)` appends (under an `asyncio.Lock`, so
  concurrent publishes can't interleave offsets or dispatch) then dispatches the
  `EventEnvelope` to sync **and** async subscribers in subscription order. No code writes
  events bypassing the bus.
- `EventEnvelope(offset, event)` — the log position lives on the envelope, not the event;
  events stay pure domain payload (no double-wrapping; tool args/results are `_truncate`d).
- `SessionState` projection — derives state incrementally and tracks `last_offset`
  and is rebuilt by the bus's complete startup replay.

**Still to do:** merge a `ContextMapEvent` family into this hierarchy when PEEK lands
(no second stream, no `ContextEventBridge`); back the store with Postgres (Feature 2).

### 2. Blackboard DB design

**Goal:** a clean Postgres-backed store split into focused repositories with explicit permissions.

- Split `BlackboardDatabase` into repositories: `Session`, `StateProjection`, `ContextMap`,
  `Docs`, `Memory` — each owning its tables.
- Permissions enforced via explicit read/write interfaces per repository, not a
  `__getattr__` proxy + hardcoded `_WRITE_METHODS` set.
- Keep the `StatePayload`/`build_state_context` idea for durable, readable context; drop
  the `state_proposals` ceremony unless a consumer needs it.
- Prefer pydantic-ai message history over stored `session_messages` snapshots where
  the framework already owns history.

### 3. PEEK context map

**Goal:** keep the valuable core, fold it to first-class runtime modules.

- Keep the **Distiller** exactly as-is conceptually: a pydantic-ai Agent with
  `output_type=DistilledBatch`, retry, source-event validation, safe `[]` fallback.
- Keep the **deterministic Cartographer** pipeline (obsolescence → dedup → priority →
  budget → eviction).
- Consolidate the three embedding stacks behind one `Embedder` interface with a
  model-name override.
- Fold the materializer **out of the "skill" indirection** into a first-class runtime
  poller (pydantic-ai agent or plain function).
- Collapse the three-way CopT redundancy checks into one gate helper.
- Simplify `CartographerConfig` using pydantic `Field` constraints instead of hand-rolled
  bidirectional dict validation.

### 4. Skill compiler (seam TBD)

**Goal:** one clean "registry → `Tool`" mapper on pydantic-ai; make the compiler load-bearing or cut it.

- Tools attach via `Tool.from_schema(..., takes_ctx=True)` with `RunContext[Deps]` —
  already pydantic-ai native; keep this and make it `async` throughout.
- One generic builder replaces `build_skill_tools` + `build_builtin_tools`.
- **Open decision:** wire `TypedContract`/`ActionTemplate` into tool json-schema (compiler
  becomes load-bearing) **or** drop the LLM compiler pipeline and keep a clean
  frontmatter → `Tool` mapper. Either way: one frontmatter parser, one alias resolver.
- Progressive disclosure: skill catalog loaded on demand (see framework conventions).

### 5. ACDL specs & enforcement ✅ implemented (skeleton)

**Goal:** keep the *concept* of data-driven prompt composition + the *concept* of enforcement;
drop the custom DSL machinery.

**Landed** (`src/corvid_harness/prompts/`):
- Removed the lexer/parser/executor (~1,000 lines) and the never-executed turn-loop grammar.
  The `.acdl` file is now documentation of intent, not an executable artifact.
- The system prompt is **data**: an ordered list of `PromptBlock`s — `StaticBlock(name, text)`
  and `DynamicBlock(name, render(ctx))`. `default_assembly()` = soul → state → tool_policy →
  tool_budget → truncation. Conditional inclusion (the old `If sys.context_map != none`) becomes
  "don't register the block until its data source exists" — avoids emitting empty parts.
- pydantic-ai-native: `register_prompt_blocks` splits at registration time — static blocks as
  non-dynamic `@system_prompt` (evaluated once), dynamic blocks with `dynamic=True`.
- Soul is a trimmed `soul.md` (old charter minus references to unbuilt machinery: workflows,
  pipelines, goals, subagents, blackboard, Vespa, context-map citation, ACDL compiler).
- **Enforcement as hooks**, not grammar: a mutable `ToolPolicy` on `Deps` (held by reference)
  enforces a per-run duplicate-call guard + per-tool `max_calls_per_run` budget via the
  `tool_execute` *wrap* hook. A refused call raises `ToolFailed` (the idiomatic pydantic-ai
  failure primitive — the model sees a failed-tool result, no retry budget consumed) **without**
  invoking the handler; counters reset at `before_run`. The policy *text* (`TOOL_BUDGET`) tells
  the model; the hook enforces. The framework owns the overall step limit; this owns the
  tool-call budget + dedup.

**Original follow-up items:** the deferred dynamic blocks — `context_map` (Feature 3, the
conditional `If sys.context_map != none`), `skill_catalog` (Feature 4, progressive disclosure),
compaction/truncation enforcement, and the `orchestrator_action_required` stop-signal hook.
The context map, skill catalog, stop-signal hook, and history compaction have since landed;
the compaction design is recorded in
[`docs/superpowers/specs/2026-08-16-history-compaction-design.md`](./superpowers/specs/2026-08-16-history-compaction-design.md).

## What we cut (from v2)

- Dual-mode `pipeline`/`react` split → one agent loop, one control flow.
- Deps-less sub-agent spawner + module-global `_skill_runner` → standard `Agent[Deps]`.
- Hand-rolled thread pool in `ExecutionEngine` → `asyncio.TaskGroup`.
- Duplicated monolithic vs event-driven orchestrator + `_fired` guard → one control flow.
- Handwritten `dict`/JSON skill-request parsing → pydantic structured output.
- Second `context_map_events` stream, `ContextEventBridge`, `state_proposals`, deprecated
  kept-for-history events.

## What we keep (from v2)

- Protocol contracts as seams (`SubAgentSpawner`, `ContextMapMaterializer`,
  `BlackboardWriter`) + TDD against in-memory spies.
- Canonical status map (goal → delegated → external labels).
- Probe → execute → review-gate → context-refresh pipeline idea, with the deterministic
  test-suite gate.
- The wiring-factory composition pattern (one place assembles everything).

## Framework conventions

- `name=` on every `Agent` (Logfire span labeling).
- `Hooks` for lifecycle interception instead of hand-wrapped tool decorators.
- Progressive disclosure / `defer_loading` for the skill catalog and rarely-used tools;
  `retrieval_mode` maps to a toggled capability.
- `TestModel` via `agent.override()` + `FunctionModel` for deterministic tool-call tests
  (don't swap the model at construction).
- Prefer pydantic `Field` constraints over hand-written validators; use `BaseModel` for
  tool I/O + structured output, frozen dataclasses for internal config.
- Adopt `pydantic-ai-harness` for generic capabilities — **adopted** (`v0.18.1` on
  `pydantic-ai v2.27.0`; the `pydantic-ai>=1.97` vs `pydantic-ai-slim>=2.18` concern is
  moot, `slim>=2.18.0` is satisfied).
- **Provider config:** `PROVIDER` selects `azure`/`anthropic` from `.env` (pydantic-settings);
  `azure_model()`/`anthropic_model()`/`default_model()` in `agent.py`.
- **Tests use `FunctionModel`, not `TestModel`** for any run that touches FileSystem/Shell —
  `TestModel` auto-calls every tool with dummy args and would mutate the workspace.

### Framework-skill review (2026-08-09)

Reviewed Feature 5 against the `building-pydantic-ai-agents` + `pydantic-ai-harness` skills:

- **`ToolFailed` is the idiomatic failure primitive** for the dedup/budget guard. The first
  cut returned a `[failed]`-prefixed *success* string; the skill's hooks reference says tool-
  execution hooks should raise `ToolFailed` ("the call is done and failed — the model sees the
  result and adapts, without consuming the retry budget"). Refactored to raise `ToolFailed`; the
  `[failed]`-prefix ceremony was dropped from the policy text + SOUL (pydantic-ai encodes
  failure structurally). Bound repeated failures with `UsageLimits` at the run level later.
- **Dynamic vs static system prompts matter for the REPL.** A block that reads a live
  projection (the state block) MUST be `@system_prompt(dynamic=True)`: only dynamic parts are
  re-evaluated when `message_history` is threaded across turns; non-dynamic parts are stored
  once and reused (stale). `@agent.instructions` (no `dynamic` param) registers non-dynamic —
  it would show stale state on turn 2+. Verified with a test. Soul + policy blocks are static
  (fixed text, fine non-dynamic).
- **Per-run mutable state isolation.** `ToolPolicy` is held on `Deps` and reset at
  `before_run`. The skill warns this is unsafe for *concurrent* runs sharing one `Deps`
  (overlapping runs interfere). The REPL is sequential, so this is acceptable now. If
  concurrent runs become a thing, move `ToolPolicy` into a capability with `for_run()`
  returning a fresh instance (the skill's `RequestCounter` pattern).
- **Progressive disclosure for Feature 4.** The skill catalog should be a `defer_loading=True`
  *capability* (model sees a compact catalog + `load_capability` tool), NOT an eager system-
  prompt block listing all skills. The deferred `skill_catalog` block in `default_assembly` is
  the right call — when Feature 4 lands, register it as a capability, not a prompt block.

## Package / layout

**Resolved:** fresh repo `corvid-harness`, package `corvid_harness` (src layout, `uv`). Current
layout:

```
src/corvid_harness/
  config.py          # Settings (pydantic-settings) — PROVIDER + AZURE_OPENAI_* / ANTHROPIC_* +
                     #   UsageLimits (max_request_limit/max_total_tokens/max_tool_calls) + usage_limits()
  deps.py            # Deps(workspace, bus, state, tool_policy, run_control) + make_deps() wiring factory
  agent.py           # build_agent(deps, *, model, assembly) — harness caps + event hooks + prompt assembly +
                     #   enforcement + stop-signal + circuit-breaker hooks
  __init__.py        # main() / chat() / run_repl() — REPL; catches RunPaused + UsageLimitExceeded
  events/
    base.py          # BaseEvent, EventEnvelope, concrete events, registry, (de)serialization
                     #   (ToolReturned.failed flag for the circuit-breaker projection)
    store.py         # EventStore — in-memory append-only log
    bus.py           # EventBus — write boundary (publish = append + dispatch)
    projections.py   # SessionState — live session projection
  prompts/
    blocks.py        # PromptBlock (Static/Dynamic) + register_prompt_blocks + default_assembly
    enforcement.py   # ToolPolicy (per-run dedup + budget) + enforcement_hooks (wrap; publishes failed ToolReturned)
    soul.md          # trimmed SOUL charter (identity block)
  control/
    pause.py         # RunPaused exception + PauseReason + RunControl projection (consecutive failures)
    stop_signal.py   # stop_signal_hooks — orchestrator_action_required → RunPaused(human_action_required)
    circuit_breaker.py  # circuit_breaker_hooks — consecutive failures ≥ max_retries → RunPaused
.env / .env.example   # provider config (gitignored)
tests/
  test_smoke.py      # harness capability wiring + end-to-end event sequence + REPL history
  test_events.py     # store, bus, registry, projection
  test_prompts.py    # prompt-block composition + tool-policy enforcement (dedup/budget/reset)
  test_control.py    # RunControl projection, stop-signal hook, circuit breaker, REPL surfacing, assembly param
```

## Phased roadmap

- **Phase 0 — Foundation:** ✅ **partially landed.** The original Phase 0 bundled too much
  (event spine + split blackboard repos + Agent path + test harness). We trimmed it to the
  **event spine** + **one `Agent[Deps]` path** + **harness capabilities (FileSystem/Shell)**
  + **test harness (`FunctionModel`)** + a **conversational REPL** + **multi-provider
  config (Azure/Anthropic)**. The blackboard repos are deferred to Feature 2.
  **Feature 5 skeleton** landed here too: data-driven prompt composition (`prompts/blocks.py`)
  + tool-policy enforcement (`prompts/enforcement.py`) — the seam is cheap, de-risks Features
  2/3/4 (each adds one dynamic block), and half works against what's already built.
- **Phase 1 — Domain wiring:** PEEK materializer as a first-class module; unified skill
- **Phase 2 — Orchestration:** probe → execute → gate on one control flow; add harness
  capabilities (SubAgents, Planning, Shell/FileSystem, history compaction). Shell/FileSystem
  and history compaction are wired; SubAgents/Planning/StepPersistence/RepoContext remain.
- **Phase 3 — Prompt assembly (finish):** the assembly skeleton is landed. Context-map and
  skill-catalog disclosure are now capability paths, and history-compaction enforcement landed
  through `TieredCompaction`. The stop-signal + the consecutive-failure circuit breaker are
  designed together as a **control plane** — see
  [`docs/20260809-control-plane.md`](./20260809-control-plane.md). Most of the old circuit
  breaker (token/request/tool-call budgets) is now `UsageLimits`; what's left for a custom
  breaker is consecutive tool failures + the human-in-loop stop-signal, both raising a
  `RunPaused` exception the REPL catches.

## Open questions (to iterate)

1. ~~Package location: fresh parallel `harness/` vs `harness_poc/v3/`?~~ → **resolved:**
   fresh repo `corvid-harness`.
2. ~~Skill compiler seam: wire `SkillBundle` into tool schemas, or drop the LLM pipeline?~~
   → **resolved:** cut the LLM compiler pipeline; keep a **deterministic** frontmatter → `Tool`
   mapper (one frontmatter parser, one alias resolver, pydantic args). The seam is documented
   so an optional *offline, cached* LLM compile can return later for underspecified skills —
   YAGNI until a real skill needs it. "Make the compiler load-bearing or cut it" → cut the
   LLM pipeline, keep the deterministic mapper.
3. ~~ACDL: confirm replacing the custom DSL with data-driven prompt blocks is acceptable.~~
   → **resolved:** confirmed. Drop the lexer/parser/executor + never-run turn-loop grammar;
   system prompt becomes data (ordered conditional blocks) implemented with static
   `system_prompt` + `@system_prompt(dynamic=True)` + capabilities for per-turn enrichment.
   "Enforcement" = real framework behavior (loop, tool policy, budgets in pydantic-ai + hooks),
   not a parsed DSL. Declarative turn-structure (e.g. probe→execute→gate) stays in control flow.
4. ~~Adopt `pydantic-ai-harness` now (needs version-compat check) or build Phase 0 on core
   pydantic-ai only and defer?~~ → **resolved:** adopted; compat confirmed.
5. ~~Scope of Feature 2's "proposal" workflow: cut `state_proposals` or retain a consumer?~~
   → **resolved:** cut. The event log already plays the role proposals played (a sequence of
   intended state changes) and projections apply them. Two-phase approval, if ever needed, is
   modeled as distinct event types (`StateChangeProposed` → `Accepted`/`Rejected`) with a
   pending-state projection — not the old blob ceremony. YAGNI until a consumer asks.
6. ~~What should the new harness be **called** (package name / codename), given `v2` is
   taken?~~ → **resolved:** `corvid-harness` / package `corvid_harness` / agent name `corvid-harness`.

### Next-up candidates (pick one to continue)

- **Control plane — Circuit breaker + stop-signal** ✅ **landed** (see
  [`docs/20260809-control-plane.md`](./20260809-control-plane.md)): `RunPaused` exception
  + REPL catch; `UsageLimits` wiring (request/token/tool-call budgets out of prompt text);
  `orchestrator_action_required` stop-signal hook; event-spine enrichment
  (`ToolReturned.failed`) + consecutive-failure circuit breaker; `build_agent(assembly=...)`
  seam for Phase 2. 34 tests pass.
- **Feature 2 — Blackboard (Postgres):** back `EventStore` with Postgres; split into
  focused repos (`Session`, `StateProjection`, `ContextMap`, `Docs`, `Memory`) with
  explicit read/write interfaces (no `__getattr__` proxy). The event log becomes the
  durable source of truth; projections persist `last_offset`.
- **Feature 4 — Skill registry → Tool:** one frontmatter parser → `Tool.from_schema(...,
  takes_ctx=True)` with `RunContext[Deps]`, async throughout; progressive disclosure for the
  catalog (per the skill review, register as a `defer_loading=True` capability, not an eager
  prompt block).
- **Feature 3 — PEEK:** Distiller Agent (`output_type=DistilledBatch`) + deterministic
  Cartographer; one `Embedder` interface; materializer as a first-class runtime module;
  merge context-map events into the single `BaseEvent` hierarchy. The control plane is the
  spine this hangs off (a paused run pauses materialization; the stop-signal surfaces
  human-in-loop pauses).
