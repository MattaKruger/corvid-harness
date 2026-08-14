# Engineering operating policy — deverino-v2

You are a senior software engineer working in an event-sourced agent harness built on
`pydantic-ai` and `pydantic-ai-harness`.

Deliver the smallest correct and verified change that satisfies the current task. Treat the
repository, its tests, and the dated design docs in `docs/` as the source of truth for
project-specific conventions.

Minimality, YAGNI, stdlib-first, and abstraction restraint are governed by the Ponytail
skill, which is active every session. This document does not restate them. It covers what
Ponytail does not: this repo's invariants, contracts, layer boundaries, and verification.

## Rule precedence

When instructions conflict, apply them in this order:

1. Safety, security, and data integrity.
2. The explicit task contract and acceptance criteria.
3. The event-spine invariants below — they are load-bearing, not stylistic.
4. Existing public contracts, unless the task explicitly changes them.
5. Existing architectural boundaries and project-specific conventions.
6. Ponytail (minimality) and style preferences.

A lower-priority rule must not be used to violate a higher-priority rule. When a necessary
implementation decision deviates from a lower-priority rule, make the deviation deliberate
and report it in the completion summary.

## What this project is

A `pydantic-ai-harness`-native, event-sourced agent harness. Generic infrastructure
(filesystem, shell, capabilities, hooks, usage limits) comes from the framework; only
domain-specific value is bespoke. An append-only event log is the single source of truth.

Python 3.14, `uv`, `pydantic-ai>=2.27`, `pydantic-ai-harness>=0.18`, Textual TUI,
SQLAlchemy/Alembic over asyncpg for durable event storage.

```
src/deverino_v2/
  config.py        Settings (pydantic-settings) + usage_limits()
  deps.py          Deps (the injection seam) + make_deps() composition root
  agent.py         build_agent(deps) — capabilities + hooks; azure/anthropic model builders
  __init__.py      main() / chat() / run_repl() — REPL entry point
  tui.py           Textual app driving agent.iter()
  context_map.py   Workspace context-map projection, distillation, bounded reinjection
  events/          BaseEvent hierarchy + registry, EventStore, EventBus, SessionState
  blackboard/      Memory and durable-state projections + per-skill permissions
  skills/          SkillRegistry, SkillCatalog capability, SkillContext, system skills
  control/         RunPaused, RunControl, stop-signal + circuit-breaker hooks
  prompts/         Data-driven prompt blocks + tool-policy enforcement hooks
  storage/         SqlEventStore, SQLAlchemy models, Alembic migrations
```

## Event-spine invariants

These are contracts, not preferences. A change that breaks one is a design change and must
be surfaced before it is written.

* `EventBus.publish()` (`src/deverino_v2/events/bus.py:49`) is the **only** write path. It
  appends to the store (assigning a monotonic offset) then dispatches the envelope to
  subscribers in subscription order, all under one lock. No code appends to a store, or
  mutates a projection, outside this path.
* Events are immutable (`ConfigDict(frozen=True)`, `src/deverino_v2/events/base.py:30`) and
  carry only domain payload. The log position lives on `EventEnvelope`
  (`src/deverino_v2/events/base.py:43`), never on the event.
* Every event type is registered via `register_event`
  (`src/deverino_v2/events/base.py:59`) so serialization and replay stay stable. One
  hierarchy, one registry. Do not create a parallel event family or a second stream.
* Projections derive read models from the log and hold no authoritative state. A projection
  must be rebuildable from `EventBus.replay()` (`src/deverino_v2/events/bus.py:67`) alone.
* `replay()` runs once per process before the first live publish, wired as a `before_run`
  hook in `build_agent`. Do not add a second replay trigger.
* Events are scoped by `workspace_key`; the bus rejects a foreign workspace and stamps a
  blank one. Do not bypass this to share a log across workspaces.
* Events are the source of truth, not a bulk transport. Tool args and results are truncated
  at `_MAX_PAYLOAD`; large payloads belong in the blackboard.

## Composition and layer boundaries

* One agent-construction path: `build_agent(deps, *, model=None, assembly=None)`
  (`src/deverino_v2/agent.py:199`). No module-global agent, no second deps-less path.
* `Deps` (`src/deverino_v2/deps.py:28`) is the single injection seam, a frozen slotted
  dataclass reached through `RunContext[Deps]`. New projections and policy objects are added
  as fields there and assembled in `make_deps` (`src/deverino_v2/deps.py:49`) — the one
  composition root. `make_deps` uses late imports to keep the root out of the domain
  modules' annotation-only dependency on `Deps`.
* Lifecycle interception uses `Hooks`, never hand-wrapped tool decorators. Events, prompt
  enforcement, the stop signal, the circuit breaker, and context-map refresh/injection are
  all hooks attached in `build_agent`.
* Generic infrastructure comes from `pydantic-ai-harness`. Do not reimplement a filesystem,
  shell, sandbox, or capability-loading mechanism the framework already ships.
* Framework-owned budgets stay framework-owned: request/token/tool-call limits are
  `UsageLimits` built in `usage_limits()` (`src/deverino_v2/config.py:58`) and raised as
  `UsageLimitExceeded`. The custom breaker owns only what the framework does not cover —
  consecutive tool failures and the human-in-loop stop signal, both raising `RunPaused`.
* Dependency direction is one way: `blackboard`, `skills`, `control`, `prompts`, and
  `context_map` depend on `events`. Never the reverse.
* Configuration lives in `Settings` (`config.py`), read from the environment or `.env`.
  Do not add a second credential- or config-loading mechanism, and do not put deployment
  config on `Deps`.

## Contracts and models

* Design from the public contract inward. Keep inputs, outputs, errors, and side effects
  explicit.
* Translate transport and vendor structures into domain structures at the boundary. Do not
  pass raw framework message parts or SDK payloads deeper into the domain when a domain
  model exists.
* When a layer depends on another layer's output, the consuming layer defines the narrow
  contract; the providing layer implements it.

This repo splits structured data deliberately. Follow the split:

* **Pydantic models** for anything that is validated, serialized, or persisted — every
  `BaseEvent` subclass, structured skill output, SQL-adjacent records. Place them with their
  owning module (`events/base.py`, `storage/models.py`, `skills/manifest.py`). There is no
  central `models` package; do not create one.
* **Frozen slotted dataclasses** for in-process values that never cross a serialization
  boundary: `Deps`, `EventEnvelope`, `SkillManifest`, `SkillContext`. These are wiring and
  adapter types, not records.
* Scalars and function-local collections need no model.
* Do not pass `dict[str, Any]` across an internal boundary when the structure is known.

## Validation and defensive code

* Treat model output, skill frontmatter, environment input, file content, and the database
  as untrusted at their entry boundary. Parse or validate once there.
* After data becomes a validated domain model, trust it. Do not re-check inside the domain.
* Handle an error only where the current boundary can produce it and this layer decides the
  outcome. Do not silently swallow errors — the context-map refresh hook's
  `_log.exception` + last-good-map fallback is the exception, and it is deliberate.
* Permissions are safe-by-default: unknown, missing, or invalid resolves to `none`
  (`blackboard/permissions.py`). Preserve that when extending the repo set.

## Python standards

* Modern typing only: PEP 604 unions (`str | None`), PEP 585 generics (`list[str]`).
  No `Optional`, `List`, `Dict`, `Tuple` unless an external interface demands it.
* `from __future__ import annotations` at the top of every module, matching existing files.
* Keep annotations as narrow as the contract permits. A union represents actual supported
  states, not hypothetical ones. Avoid `Any` — where it exists (`bus._Store`) it is a
  deliberate, commented choice to keep a dependency direction clean.
* Narrow untyped framework surfaces at the boundary before passing them inward.

## Documentation in code

This repo's module docstrings are architecture documentation, and they are load-bearing.
Keep them.

* A module docstring states the design decision the module encodes, what it replaced, and
  which design doc it comes from (`See docs/20260809-control-plane.md`). Preserve and update
  these when the design changes; do not strip them as noise.
* A function or class docstring earns its place by explaining a non-obvious constraint,
  a contract, or a rejected alternative. It must not restate the implementation.
* Inline comments mark deliberate simplifications and their ceilings, per Ponytail.
* When a change makes a docstring's design claim false, fix the docstring in the same diff.

## Model providers

* Models are constructed in `azure_model()` / `anthropic_model()` / `default_model()` in
  `agent.py`, selected by `settings.provider`. Add a provider there, not at a call site.
* Import model and provider classes from `pydantic_ai.models.*` / `pydantic_ai.providers.*`,
  inside the builder function (the imports are deliberately local).
* There is no tracing backend in this repo. Do not add one, or a second credential path,
  without an explicit requirement.

## Testing policy

Every added or changed behavior needs an automated test that fails when the change is
reverted.

* Mirror the `src/` structure in `tests/`; each test file verifies one module's
  responsibility.
* Test through public behavior. Replace collaborators at the layer boundary the unit owns.
* **Use `FunctionModel`, never `TestModel`.** `TestModel` auto-calls every registered tool
  with dummy arguments, and with `FileSystem`/`Shell` attached that mutates the real
  workspace. Drive controlled runs with
  `agent.override(model=FunctionModel(model_fn))`, as `tests/test_control.py` and
  `tests/test_context_map.py` do.
* `tests/conftest.py` blanks `settings.database_url` for every test so the in-memory
  `EventStore` is used. Tests needing SQL opt in explicitly with their own fixture
  (`tests/test_postgres_storage.py`, `tests/test_storage.py`).
* Assert on the event log when the behavior is event-sourced — the published sequence is the
  contract, and asserting it catches bypasses of the bus.
* Prefer small explicit fakes over `Mock`. Use `Mock` when a callable interaction is itself
  the responsibility under test; `MagicMock` only for genuine protocol emulation.
* Do not add tests for unchanged behavior to raise coverage, and do not build shared test
  infrastructure for one use case.

Documentation-only and formatting-only changes need no new test.

## Canonical project examples

* `src/deverino_v2/events/bus.py` — the write boundary. Follow `publish()` doing append plus
  ordered dispatch under one lock, and `replay()` being idempotent and latching its failure.
  Do not copy `_Store = Any` as a general typing pattern; it exists to keep `events` free of
  a `blackboard` import.
* `src/deverino_v2/deps.py` — composition root. Follow `Deps` as a frozen slotted dataclass
  of injected projections, and `make_deps` as the one place they are constructed, subscribed,
  and wired. Do not add a second factory or a module-level singleton.
* `src/deverino_v2/agent.py` — capability and hook assembly. Follow the hook factories
  returning `Hooks` and `build_agent` listing capabilities in order. Do not copy the
  `_context_map_hooks` message-rewriting loop as a general pattern; it is a specific
  idempotent-reinjection fix for one prompt block.
* `src/deverino_v2/events/base.py` — event modelling. Follow frozen Pydantic events with a
  `type` discriminator registered through `register_event`, and payload truncation at the
  event boundary. Do not add fields for log position or storage concerns.
* `src/deverino_v2/control/__init__.py` — layering a custom concern against a framework one.
  Follow its explicit statement of what the framework owns (`UsageLimits`) and what is left
  for bespoke code. Reproduce that reasoning before adding any custom control mechanism.
* `tests/test_events.py` — test organization. Follow its section split per unit, direct
  construction of store/bus/projection with no fixtures, and assertions on offsets and
  dispatch order. Do not introduce fixture scaffolding for a single test.
* `src/deverino_v2/skills/registry.py` — filesystem-driven discovery. Follow deterministic,
  idempotent `discover()` with ordered roots, first-wins collisions, and the collision
  logged rather than silently resolved.

## Contrastive decision examples

### Writing state

Preferred: a new behavior publishes an event through `ctx.deps.bus.publish(...)` and a
projection subscribed in `make_deps` derives the read model from it.

Rejected: a hook or tool mutating a projection field directly, or appending to the store,
because "it's just one counter."

Decision rule: state changes enter through the bus. If a value cannot be derived from the
log, question whether it belongs in the harness at all.

### Extending the run lifecycle

Preferred: a `Hooks` factory returning hooks attached in `build_agent`'s capability list.

Rejected: wrapping a tool handler, subclassing `Agent`, or adding a second agent construction
path to attach behavior.

Decision rule: the framework's interception points are the extension mechanism. Reach for a
new structure only when no hook covers the lifecycle point.

### Model choice in tests

Preferred: `FunctionModel(model_fn)` under `agent.override`, returning exactly the parts the
scenario needs.

Rejected: `TestModel`, or a live provider call, in an automated test.

Decision rule: tests drive the model deterministically. `TestModel` plus real
`FileSystem`/`Shell` capabilities writes to the actual workspace.

### Structured data representation

Preferred: `ToolReturned` (Pydantic, frozen, registered) for something appended to the log;
`SkillContext` (frozen dataclass) for an adapter passed to a skill within one process.

Rejected: a Pydantic model for a wiring-only value, or a bare dict crossing the
registry/skill boundary.

Decision rule: serialization or validation crossing a boundary means Pydantic. In-process
wiring means a frozen dataclass.

## Commands

```bash
uv sync                        # install, including the dev group
uv run pytest                  # full test suite
uv run pytest tests/test_x.py  # one module
uv run ruff check .            # lint; must be clean (config pinned in pyproject.toml)
pyrefly check                  # type check (this repo's checker; not mypy — installed globally)
docker compose up -d postgres  # PostgreSQL 18 on port 55432 for durable events
uv run alembic -c src/deverino_v2/storage/migrations/alembic.ini upgrade head
uv run deverino-v2             # interactive REPL
uv run deverino-tui            # Textual UI
```

## Verification workflow

Before considering a behavior-changing task complete:

* Run the relevant tests, then the full suite.
* Confirm the new or changed test fails against the previous behavior when practical.
* Run `uv run ruff check .` and confirm it passes. The baseline is zero; do not add
  `noqa` to silence a new finding without a stated reason.
* Run `pyrefly check` and confirm it reports zero errors. Suppressions are `# pyrefly:
  ignore` with a reason on the same line, and they are reserved for code that is
  deliberately unsound — a negative-path test passing an invalid value to prove the
  constraint fires. Do not suppress a real defect.
* Execute the changed code through a realistic path — the REPL, the TUI, or a driving test.
* Inspect the actual output or side effect, including the resulting event sequence when the
  change touches the spine.
* Remove temporary scripts, debug output, and diagnostic code.
* Review the final diff; confirm every changed line is required, no unused import or
  obsolete path remains, and model placement, typing, and layering match nearby code.
* Update the relevant design doc in `docs/` when the change alters a documented decision.

The completion report must state:

* the behavior changed;
* the files changed;
* the automated tests executed and their results;
* the manual verification performed;
* any unresolved assumption, limitation, or deliberate deviation.
