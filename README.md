# corvid-harness

A `pydantic-ai-harness`-native, **event-sourced** agent harness. Generic infrastructure
(filesystem, shell, capabilities, hooks, usage limits) comes from
[`pydantic-ai-harness`](https://github.com/pydantic/pydantic-ai-harness); only
domain-specific value is bespoke, and an append-only event log is the single source of
truth.

Design and phased roadmap:
[`docs/20260808-harness-rewrite-on-pydantic-ai.md`](docs/20260808-harness-rewrite-on-pydantic-ai.md).

## Status

In place: the event spine (17 registered event types over one bus), the blackboard
(session scratchpad, durable state, and the typed supersedable agent-memory layer), the
skill registry with progressive disclosure, the control plane, data-driven prompt
composition, the workspace context map, PostgreSQL persistence for the log, and both
frontends (REPL and Textual TUI). The arXiv retrieval pipeline runs end to end behind the
`search_papers` skill. `delegate_task` runs a child agent under a closed capability policy:
`context_only` by default, and a bounded read-only repository surface for the `code-reviewer`
and `diagnoser` personas.

Not built yet: automatic memory extraction (a record exists because a skill wrote it,
nothing distills memory from a conversation), pgvector-backed document storage, and the
framework orchestration capabilities planning and step persistence.

## Architecture

```mermaid
graph TD
    Frontend["REPL · TUI<br/>run_repl · agent.iter"] --> Run
    Run["Agent[Deps, str]<br/>build_agent"] -->|Hooks| Bus
    Run -->|load_capability| Skills["SkillCatalog<br/>deferred skill tools"]
    Skills -->|tool closure| Run
    Bus["EventBus.publish<br/>the only write path"] -->|append| Store[("EventStore<br/>SqlEventStore")]
    Bus -->|dispatch envelope| Proj["SessionState · RunControl<br/>Blackboard · ContextMap"]
    Store -->|startup replay| Bus
    Proj -->|STATE block · context map| Run
```

Six diagrams covering tool dispatch, the write path, the control plane, and skill
disclosure live in [`docs/diagrams.md`](docs/diagrams.md), each anchored to the code it
describes.

The load-bearing invariants:

- One typed `BaseEvent` hierarchy (Pydantic, frozen) and one registry. Events carry domain
  payload only; the log position lives on `EventEnvelope`.
- `EventBus.publish()` is the only write path. It appends (assigning a monotonic offset)
  then dispatches the envelope to subscribers in subscription order, all under one lock.
- Projections derive read models from the log and hold no authoritative state. `replay()`
  runs once per process, wired as a `before_run` hook, before the first live publish.
- Events are scoped by `workspace_key`. The bus stamps a blank one and rejects a foreign
  one, so one store can back several workspaces without leaking between them.
- `build_agent(deps)` is the one construction path and `Deps` the one injection seam,
  assembled in `make_deps()`. No module-global agent, no second deps-less path.
- Lifecycle interception is `Hooks`, never hand-wrapped tool decorators.

A turn runs eight capabilities in order: `FileSystem`, `Shell`, replay, context-map
refresh and injection, event publication, tool-policy enforcement, the stop signal, and the
circuit breaker, plus the deferred `SkillCatalog` when any skill was discovered. Run
budgets (requests, tokens, tool calls) are the framework's `UsageLimits` and surface as
`UsageLimitExceeded`. The bespoke breaker owns only what the framework does not cover,
consecutive tool failures and the human-in-loop stop signal, both raising `RunPaused`.

The system prompt is composed from ordered blocks rather than an inline string: the soul
charter, context-map guidance, a dynamic STATE block reading the session projection plus
durable blackboard state, and the tool-policy, tool-budget, and truncation policies. Pass
`assembly=` to `build_agent` to vary it.

## Layout

```
src/corvid_harness/
  config.py        Settings (pydantic-settings) + usage_limits()
  deps.py          Deps (the injection seam) + make_deps() composition root
  agent.py         build_agent(deps): capabilities + hooks; azure/anthropic model builders
  __init__.py      main() / chat() / run_repl(), the REPL entry point
  tui.py           Textual app driving agent.iter(), with a provider selector
  context_map.py   Distiller sub-agent + the bounded workspace map injected per request
  log.py           File logging under <workspace>/corvid-harness/logs/
  retrieval.py     RetrievalService: bm25 / dense / hybrid over the corpus
  events/          BaseEvent hierarchy + registry, EventStore, EventBus, SessionState
  blackboard/      MemoryRepo, StateRepo, AgentMemory + per-skill repo permissions
  skills/          SkillRegistry, SkillCatalog capability, personas, system skills
  control/         RunPaused, RunControl, stop-signal + circuit-breaker hooks
  prompts/         soul.md, data-driven prompt blocks, tool-policy enforcement hooks
  storage/         SqlEventStore, SQLAlchemy models, Alembic migrations
  documents/       arXiv acquisition, PyMuPDF extraction, chunking, corpus manifest
  embeddings/      Embedder protocol + local vLLM client
  vespa/           VespaIndex client + the deployed application package
tests/             one module per area, mirroring src/
evaluation/        retrieval evaluation harness (see evaluation/README.md)
```

The harness reads and writes one runtime directory, gitignored in full:

```
<workspace>/corvid-harness/
  logs/corvid-harness.log        INFO from the corvid_harness loggers, plus crash tracebacks
  skills/<name>/SKILL.md   project skills, discovered after the bundled ones
  personas/<name>.md       delegate_task personas; these override the bundled set
  corpus/                  ingested papers + manifest.jsonl
```

## Run

```bash
uv sync
cp .env.example .env                   # fill in your provider values (gitignored)
docker compose up -d postgres          # DATABASE_URL points here by default
DATABASE_URL=postgresql+asyncpg://corvid_harness:corvid_harness@localhost:55432/corvid_harness \
  uv run alembic -c src/corvid_harness/storage/migrations/alembic.ini upgrade head
uv run corvid-harness                     # interactive REPL
uv run corvid-harness-tui                    # Textual UI
```

Alembic reads `DATABASE_URL` straight from the environment and never loads `.env`, so the
migration command needs the variable passed or exported. The agent itself reads `.env`
through pydantic-settings and needs no prefix.

Both frontends take `--session NAME`, which names the conversation so it can be resumed.
Without it a fresh id is minted per process and anything written at `scope="session"`
becomes unreadable once the process ends.

`DATABASE_URL` defaults to the Compose PostgreSQL service, so the log is durable out of the
box. Setting the variable to an empty value does not fall back to the in-memory store
(`env_ignore_empty=True` makes an empty value invisible to pydantic-settings); point it at a
throwaway database instead. The test suite blanks the setting in `tests/conftest.py`.

Checks, all of which `just check` runs together:

```bash
uv run pytest -q               # full suite, no provider credentials needed
uv run ruff check .            # lint; the baseline is zero
uv run ty check src            # static type check; the baseline is zero
uv run ruff format --check .
```

`just --list` covers the rest: `just run`, `just tui`, `just services-up`, `just memories`
(every agent-memory event straight out of the log), `just ingest`, `just eval`.

## Agent evaluation

The read-only tool-use dataset exercises tool selection, exact arguments, event lifecycle,
truthful output evidence, and request/tool-call budgets in isolated fixture workspaces:

```bash
uv run corvid-harness-eval evals/datasets/tool-use.yaml --provider azure
```

Use `--repeat N` for repeated provider-backed runs when checking trajectory variance:

```bash
uv run corvid-harness-eval evals/datasets/tool-use.yaml --provider azure --repeat 3
```

The delegation dataset covers the second family, sub-agent behaviour: that a delegation is
one opaque `delegate_task` call, that an unknown persona and a denied read come back as
recoverable failed returns, and that an exhausted per-delegate budget steers the orchestrator
instead of aborting the run:

```bash
uv run corvid-harness-eval evals/datasets/delegation.yaml --provider azure
```

These commands require credentials for the selected provider. Provider unavailability is an
environment failure, not a passing evaluation. The datasets' trajectory, argument, event,
and budget assertions are hard contracts; response `Contains` assertions require evidence
without requiring an exact response wording. The existing `evals/datasets/agent-turns.yaml`
remains a small compatibility smoke dataset, while `tool-use.yaml` and `delegation.yaml` are
the multi-case contract suites.

`PROVIDER` selects the model backend, and the active provider's model is built in
`agent.py` (`azure_model()` / `anthropic_model()` / `default_model()`):

- Azure OpenAI: `AZURE_OPENAI_BASE_URL`, `AZURE_OPENAI_API_KEY`,
  `AZURE_OPENAI_API_VERSION` (blank for `/v1` endpoints), `AZURE_OPENAI_DEPLOYMENT`.
- Anthropic: `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`.

The TUI offers exactly the providers whose credentials are present, resolved without any
network call.

Large TUI tool results start collapsed in the transcript. Focus their title and press `Enter`,
or click it, to reveal the full result in place.

## arXiv → Vespa retrieval

An optional corpus the agent searches through the `search_papers` skill and reads through
`read_paper`, which serves the parsed text straight off disk and needs no index. Nothing
else in the harness depends on it; skip this section to run the agent alone.

```bash
docker compose up -d vespa                      # 8090 query/feed, 19081 config server
uv run python -m corvid_harness.vespa.deploy       # deploy the application package
vllm-mlx serve --embedding-model mlx-community/Qwen3-Embedding-0.6B-8bit   # or any
                                                # OpenAI-compatible /v1/embeddings server
uv run corvid-harness-ingest --query "cat:cs.IR" --limit 200   # fetch a snapshot from arXiv
uv run corvid-harness-ingest --pdf-dir corvid-harness/papers          # or adopt PDFs already on disk
uv run python evaluation/run.py --pool          # then label, then run without --pool
```

`--pdf-dir` takes files named by arXiv id (`2605.18747.pdf`, `2508.08322v1.pdf`, or
`anything__2605.18747.pdf`) and still resolves their metadata from arXiv, so papers keep
readable titles instead of being indexed under a number. Files it cannot match to an
identifier are skipped and logged.

Ingestion is arXiv metadata → PDF → PyMuPDF extraction → section-aware chunks → local
embeddings → Vespa, resumable from `<workspace>/corvid-harness/corpus/manifest.jsonl`. It runs
without the agent by design; the skill is only an adapter over `RetrievalService`
(`src/corvid_harness/retrieval.py`). The three rank profiles (`bm25`, `dense`, `hybrid`) live
in `src/corvid_harness/vespa/app/schemas/paper_chunk.sd`, and `EMBEDDING_DIMENSION` must match
its tensor width. Design: [`docs/handover/vespa-handover.md`](docs/handover/vespa-handover.md).

## Conventions

- One agent-construction path, `Agent[Deps, Output]` via `build_agent(deps)`, with `name=`
  set on every `Agent` for span labeling.
- Generic infrastructure arrives through `capabilities=[...]`. Skills reach the model as a
  deferred capability behind `load_capability`, not as eagerly registered tools.
- The event log is the source of truth; projections are derived and never mutated in place.
- Pydantic models for anything validated, serialized, or persisted; frozen slotted
  dataclasses for in-process wiring values. There is no central `models` package.
- Skill permissions are per repo and safe by default: unknown, missing, or invalid grants
  resolve to `none`.
- Tests use `FunctionModel` under `agent.override`, never `TestModel`, which auto-calls
  every registered tool with dummy arguments and mutates the real workspace through the
  attached `FileSystem` and `Shell`.

Working agreements for changes to this repo are in [`CLAUDE.md`](CLAUDE.md) and
[`AGENTS.md`](AGENTS.md).
