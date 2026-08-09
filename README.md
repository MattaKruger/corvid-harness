# deverino-v2

A pydantic-ai-harness-native, **event-sourced** agent harness. Fresh start grounded on
[`pydantic-ai-harness`](https://github.com/pydantic/pydantic-ai-harness) for generic
infrastructure (filesystem, shell, …), with only domain-specific value built bespoke and an
append-only event log as the single source of truth.

See [`docs/20260808-harness-rewrite-on-pydantic-ai.md`](docs/20260808-harness-rewrite-on-pydantic-ai.md)
for the design and phased roadmap.

## Status

The event spine, blackboard projections, skill registry, control plane, and TUI are in
place. PostgreSQL can persist the production event log; PEEK remains future work.

## Architecture (so far)

```mermaid
graph TD
    Run["agent.run (pydantic-ai)"] -->|Hooks| Bus
    Bus["EventBus — the only write path"] -->|append| Store["EventStore / SqlEventStore"]
    Bus -->|dispatch envelope| Proj["SessionState · RunControl · Blackboard"]
    Store -->|startup replay| Bus
```

- **One** typed `BaseEvent` hierarchy (pydantic, immutable) + one registry.
- `EventBus.publish(event)` is the **only** write path: appends (assigning a monotonic
  offset) then dispatches the envelope to subscribers in order, under a lock. No code
  writes events bypassing the bus.
- Projections derive read models from the log; startup replays the complete log before
  publishing the first event in a process.
- The agent run is wired to the bus via `Hooks` (lifecycle interception, not hand-wrapped
  tools): `before_run` → `SessionStarted`, `before_tool_execute`/`after_tool_execute` →
  `ToolCalled`/`ToolReturned`, `after_run` → `AssistantResponded`.

## Layout

```
src/deverino_v2/
  config.py          # Settings (pydantic-settings) — PROVIDER + AZURE_OPENAI_* / ANTHROPIC_* from .env
  deps.py            # Deps(workspace, bus) + make_deps() wiring factory
  agent.py           # build_agent(deps) — harness caps + event hooks; azure/anthropic/default_model()
  __init__.py        # main() / chat() / run_repl() — interactive REPL entry point
  events/
    base.py          # BaseEvent, EventEnvelope, concrete events, registry, (de)serialization
    store.py         # EventStore — in-memory append-only log
    bus.py           # EventBus — write boundary (publish = append + dispatch)
    projections.py   # SessionState — example derived read model + rebuild_from(store)
  blackboard/        # Memory, state, and session projections
  storage/           # SqlEventStore + SQLAlchemy/Alembic persistence
tests/
  test_smoke.py      # harness capability wiring + end-to-end event sequence
  test_events.py     # store, bus, registry, projection
```

## Run

```bash
cp .env.example .env        # then fill in your Azure OpenAI values (gitignored)
uv run deverino-v2          # interactive chat REPL against the configured Azure model
uv run pytest -q            # full suite (no API key needed — tests use model='test')
```

Configuration lives in ``.env`` (see ``.env.example``) and is read by
``src/deverino_v2/config.py`` (pydantic-settings). ``PROVIDER`` selects the backend
(``azure`` default, or ``anthropic``):

- Azure OpenAI: ``AZURE_OPENAI_ENDPOINT``, ``AZURE_OPENAI_API_KEY``,
  ``AZURE_OPENAI_API_VERSION`` (blank for /v1 endpoints), ``AZURE_OPENAI_DEPLOYMENT``
  → model id ``azure:<deployment>``.
- Anthropic: ``ANTHROPIC_API_KEY``, ``ANTHROPIC_MODEL`` (e.g. ``claude-sonnet-4-6``).

The active provider's model is built in ``agent.py`` (``azure_model()`` /
``anthropic_model()`` / ``default_model()``).

The REPL carries conversation history across turns (``message_history``), publishes
the full event sequence per turn, and prints the derived ``SessionState`` tally after
each reply. Blank line, ``exit``/``quit``, or Ctrl-D ends the session.

## Conventions

- One agent-construction path: `Agent[Deps, Output]` via `build_agent(deps)`. No module
  globals, no second deps-less path.
- `name=` on every `Agent` (Logfire span labeling).
- Generic infra from the harness via `capabilities=[...]`; domain tools appended in
  `build_agent` as features land.
- The event log is the source of truth; projections are derived, never mutated blobs.
- Tests use `FunctionModel` (zero/controlled tool calls) — not `TestModel`, which would
  auto-call every tool with dummy args and mutate the workspace.

## Note on type checking

`pyrefly` (installed here) reports 0 errors. The editor's bundled Python LSP (pyright-like)
may show false positives on pydantic model constructors (e.g. "required parameter `type`")
because it lacks pydantic `__init__` inference. These are static-analysis artifacts only;
runtime and pyrefly are clean.
