# Trying the agent memory layer by hand

Companion to `20260815-mindmemos-memory-layer-spec.md`. That one says what was built and
why; this one is how to run it. Everything below was executed on 2026-08-15 and the output
is copied from the terminal, not reconstructed.

## What exists

`Blackboard.agent_memory` is an `AgentMemory` (`blackboard/agent_memory.py`): typed records,
stable-key supersession, scope and validity filtering, ranked search. A skill reaches it at
`ctx.blackboard.agent_memory` when its manifest grants `agent_memory`.

Nothing is automatic. No hook writes memory, nothing is extracted from a conversation, and
no memory is injected into a prompt. A record exists because a skill wrote it, and it is
read because a skill asked. That is Phase 2's boundary, deliberately.

## First: do not write into the real log

`Settings.database_url` (`config.py:34`) defaults to the Compose PostgreSQL service, and
`env_ignore_empty=True` on line 27 means `DATABASE_URL= python …` is **ignored**, not
treated as blank. So an empty env var silently falls back to the default and your scratch
run appends to the durable log alongside real sessions.

Two ways out. In a script, override the setting before building deps:

```python
from corvid_harness.config import settings

settings.database_url = ""  # in-memory EventStore
```

Or point `DATABASE_URL` at a throwaway database. Setting it to empty does not work.

## Path 1 — 60 seconds, no model, no database

Save as `drive.py` anywhere and run it with `uv run --project /path/to/corvid-harness python drive.py`:

```python
import asyncio
from pathlib import Path

from corvid_harness.blackboard import MemorySearchRequest, MemoryWriteRequest
from corvid_harness.config import settings
from corvid_harness.deps import make_deps


async def main():
    settings.database_url = ""
    deps = make_deps(Path("."))
    deps.blackboard.set_session("demo")
    m = deps.blackboard.agent_memory

    await m.write(MemoryWriteRequest(kind="decision", content="use uv", stable_key="build-tool"))
    await m.write(MemoryWriteRequest(kind="constraint", content="tests run offline"))
    await m.write(
        MemoryWriteRequest(kind="decision", content="use uv 0.9", stable_key="build-tool")
    )

    print("log:", [e.event.type for e in await deps.bus.store.read()])
    for hit in await m.search(MemorySearchRequest(query="uv")):
        print(f"  {hit.score:.2f} {hit.memory.kind:10} {hit.memory.content}")

    try:
        await m.write(MemoryWriteRequest(kind="fact", content="x" * 801))
    except ValueError as exc:
        print("rejected:", exc)


asyncio.run(main())
```

Actual output:

```
log: ['memory_recorded', 'memory_recorded', 'memory_recorded', 'memory_superseded']
  0.00 constraint tests run offline
  1.00 decision   use uv 0.9
rejected: memory content is 801 chars, over the 800 limit — large payloads belong in the blackboard
```

Three things to read off that. Three writes produced four events, because the second
`build-tool` write supersedes the first rather than overwriting it, and the superseded
record stays in the log. The over-limit write raised before publishing, so the log is
untouched by it. And `use uv` is gone from the results while `use uv 0.9` remains.

**The ranking will surprise you.** `tests run offline` scores 0.00 on the query `uv` and
still ranks above the record scoring 1.00. That is correct: kind priority is rule 2 and
lexical overlap is rule 3 (spec §5.4), so a `constraint` outranks a `decision` regardless of
the query. The reasoning is that a truncated result set must never keep a fact while
dropping the constraint that limits it. Read the output as a priority list, not a relevance
list.

## Path 2 — through a real skill

The end a model actually sees. Two files under `<workspace>/corvid-harness/skills/remember/`.

`SKILL.md`:

```yaml
---
name: remember
description: Record a durable decision, constraint or fact, and list what is remembered.
type: skill
permissions:
  agent_memory: read_write
parameters:
  type: object
  properties:
    kind:
      type: string
      description: "One of: fact, preference, decision, procedure, constraint, episode, correction, result."
    content:
      type: string
      description: The thing to remember, in one sentence.
    stable_key:
      type: string
      description: Optional. A later write with the same key supersedes this one.
  required: [kind, content]
---
Record something worth keeping across turns, then return everything currently remembered.
```

`skill.py`:

```python
from __future__ import annotations

from typing import Any

from corvid_harness.blackboard import MemorySearchRequest, MemoryWriteRequest
from corvid_harness.skills import SkillContext


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    memory = ctx.blackboard.agent_memory
    await memory.write(
        MemoryWriteRequest(
            kind=arguments["kind"],
            content=arguments["content"],
            stable_key=arguments.get("stable_key"),
        )
    )
    hits = await memory.search(MemorySearchRequest())
    lines = [f"- [{hit.memory.kind}] {hit.memory.content}" for hit in hits]
    return "Remembered. Currently held:\n" + "\n".join(lines)
```

Then `uv run corvid-harness` in that workspace and ask it to remember something. The model has
to call `load_capability(skills)` before the skill is callable, which it does on its own once
the catalog mentions it.

**Notice what the manifest does not expose: `scope`.** That is deliberate, and it is the
convention for any skill you write against this layer. Scope is a property of the skill, not
of the call. A skill named `remember` is durable by definition, so its `execute` takes the
`workspace` default at `agent_memory.py:82` and never mentions scope; a skill scratching
notes mid-task passes `scope="session"` and says so in its `description`. Either way the
author picks once and the model is choosing a *skill*, not guessing a lifetime.

Putting `scope` in `parameters` hands the model a choice with one interesting failure mode
and it is the bad one: it picks `session` for something that mattered, and the record is then
reachable only for as long as that conversation is named (see below). The upside is marginal
and the model has no information about restart behaviour that would let it choose well.
Nothing enforces this — `MemoryWriteRequest.scope` defaults to the safe value and there is no
validator. Add one when a real manifest gets it wrong
(`docs/20260815-memory-scope-and-provenance.md` §3).

### Same skill, no API key

Drive it with a scripted `FunctionModel` instead of a live provider. Same registry, same
permission check, same event log:

```python
from pathlib import Path

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from corvid_harness.agent import build_agent
from corvid_harness.config import settings
from corvid_harness.deps import make_deps
from corvid_harness.events import ToolReturned

settings.database_url = ""
deps = make_deps(Path("."))
agent = build_agent(deps, model="test")

calls = [
    {"kind": "decision", "content": "use uv", "stable_key": "build-tool"},
    {"kind": "constraint", "content": "tests run offline"},
    {"kind": "decision", "content": "use uv 0.9", "stable_key": "build-tool"},
]
step = {"i": 0}


async def model(messages, info):
    step["i"] += 1
    if step["i"] == 1:
        return ModelResponse(
            parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
        )
    if step["i"] - 2 < len(calls):
        return ModelResponse(parts=[ToolCallPart(tool_name="remember", args=calls[step["i"] - 2])])
    return ModelResponse(parts=[TextPart(content="done")])


with agent.override(model=FunctionModel(model)):
    agent.run_sync("remember these", deps=deps)

for e in deps.bus.store._events:
    if isinstance(e.event, ToolReturned) and e.event.tool_name == "remember":
        print(e.event.result)
```

Actual output, third call:

```
Remembered. Currently held:
- [constraint] tests run offline
- [decision] use uv 0.9
```

## Path 3 — through the harness, with persistence

The two paths above prove the mechanics. This one proves the thing that matters: a record
written in one process is there in the next one.

`run_repl` (`__init__.py:30`) takes `inputs: Iterable[str]`, so the conversational core is
drivable without stdin, with the real agent, the real hooks, and the real durable store.
`chat()` just wraps it in an input loop, which also means `echo "…" | uv run corvid-harness`
works for a quick live turn.

Use a throwaway database rather than the real log:

```bash
docker compose exec -T postgres psql -U corvid-harness -c "CREATE DATABASE memdemo;"
DATABASE_URL=postgresql+asyncpg://corvid-harness:corvid-harness@localhost:55432/memdemo \
  uv run alembic -c src/corvid_harness/storage/migrations/alembic.ini upgrade head
```

Then run a script that calls `run_repl` with the scripted model from Path 2, and finish it
with a dump of what memory holds:

```python
from corvid_harness import run_repl

with agent.override(model=FunctionModel(model)):
    run_repl(agent, deps, inputs=["remember this"])

hits = asyncio.run(deps.blackboard.agent_memory.search(MemorySearchRequest()))
for h in hits:
    print(f"  [{h.memory.kind}] {h.memory.content}  (scope={h.memory.scope})")
```

Run it once writing `use uv`, then run it again as a **fresh process** writing something
else. Second process, actual output:

```
held after this process:
  [decision] use uv  (scope=workspace)
  [episode] checked what survived  (scope=workspace)
```

`use uv` was never written in that process. It came back from the log through
`EventBus.replay()`, which is the whole point of the projection holding no authoritative
state.

**Session-scoped records need a named session.** Without one, `run_repl` mints a fresh
conversation id per process (`__init__.py:58`), so a record written with `scope="session"`
has a `scope_key` no later process matches. It stays in the log and stays out of your
results, by design
(`test_another_conversations_session_records_survive_replay_but_stay_out_of_results`).

Pass a name and the conversation is resumable:

```bash
uv run corvid-harness --session conv-a      # or corvid-harness-tui --session conv-a
```

In a script, `run_repl(agent, deps, inputs=[...], session="conv-a")`. The same name in a
later process reaches the same records, and `MemoryRepo`/`StateRepo` come back with it. Use
the default `scope="workspace"` when the record should not depend on remembering a session
name.

Drop the database when you're done:

```bash
docker compose exec -T postgres psql -U corvid-harness -c "DROP DATABASE memdemo;"
```

## Checking the permission gate

Change one line in `SKILL.md` and rerun:

```yaml
permissions:
  agent_memory: read
```

```
PermissionError: skill has agent_memory=none|read — cannot record a decision memory
```

Remove the `agent_memory` key entirely and the failure moves earlier, to the attribute
access:

```
PermissionError: skill has agent_memory='none' — cannot read blackboard repo 'agent_memory'
```

Both propagate out of `agent.run_sync` and end the run. The registry catches a missing
entrypoint but not a `PermissionError` raised inside `execute`, so a mis-declared manifest
kills the turn rather than returning a failed tool result the model could recover from. That
matches §7 ("a skill's own memory call fails loud") and the existing `memory` repo behaves
the same way, but it is worth knowing before you hand a skill to a live model.

Granting `memory` does not grant `agent_memory`. They are separate keys over separate
projections (§4.4.1): `memory` is the session scratchpad, `agent_memory` is this layer.

## Checking replay

The projection holds no authoritative state, so a fresh `Blackboard` over the same log must
rebuild it exactly. Against PostgreSQL:

```bash
docker compose up -d postgres
uv run alembic -c src/corvid_harness/storage/migrations/alembic.ini upgrade head
```

then run Path 1 without the `settings.database_url = ""` line, twice. The second run's
`log:` line should open with the first run's events already replayed into it. The automated
version of this is
`tests/test_storage.py::test_sql_agent_memory_rebuilds_the_same_state_as_in_memory`, which
writes the same requests to a SQLite log and an in-memory log and asserts the projections
match.

## The automated tests

```bash
uv run pytest tests/test_agent_memory.py                 # 16 — records, ranking, replay
uv run pytest tests/test_blackboard.py -k agent_memory   # 3  — the permitted view
uv run pytest tests/test_skills.py -k agent_memory       # 3  — through the registry closure
```

The `test_skills.py` three drive a real skill through the tool closure rather than
constructing `SkillBlackboard` by hand, because a hand-wired test is exactly what let the
original write gate sit unwired (§4.4).
