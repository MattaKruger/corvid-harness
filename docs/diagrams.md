# Corvid Harness Harness — Architecture Diagrams

Mermaid diagrams grounded in the actual codebase. Each diagram tells one story;
node labels and edge intents map to real files, functions, and events.

> Convention: rect = component, circle = actor, `[(...)]` = store, diamond =
> decision. Dashed edges = error / pause paths.

---

## 1. System Context — what the harness *is* (and isn't)

The harness as a black box. Clarifies the boundary: the model provider and the
workspace/shell are *outside*; the harness mediates between the user, the model,
and the filesystem. Grounded in `tui.py` / `agent.py` / `config.py`.

```mermaid
graph TD
    User(("User"))
    TUI["TUI / REPL<br/>tui.py · run_repl"]
    Harness["Corvid Harness Harness<br/>(agent + capabilities + event spine)"]
    Provider["Model Provider<br/>Azure OpenAI | Anthropic<br/>config.py"]
    Workspace[("Workspace<br/>filesystem")]
    Shell["Shell<br/>subprocess"]

    User -->|prompt| TUI
    TUI -->|agent.iter / run_sync| Harness
    Harness -->|chat completions| Provider
    Provider -->|stream deltas + tool calls| Harness
    Harness -->|read / write files| Workspace
    Harness -->|exec commands| Shell
    Harness -->|render events + final text| TUI
    TUI -->|text output| User
```

---

## 2. Container Diagram — major components and how they wire

One assembly path (`build_agent` in `agent.py`) composes everything. `Deps`
(`deps.py`) is the single injection seam: the event spine + projections + skills
live on it and are passed to every run via `RunContext[Deps]`.

```mermaid
graph TD
    TUI["TUI / REPL<br/>tui.py"]
    Build["build_agent<br/>agent.py"]
    Agent["pydantic-ai Agent[Deps, str]"]

    subgraph Capabilities["Capabilities wired in build_agent"]
        FS["FileSystem"]
        SH["Shell"]
        Replay["replay hooks<br/>rebuild projections once"]
        CMHooks["context-map hooks<br/>refresh + transient injection"]
        EvHooks["event hooks<br/>publish lifecycle events"]
        Enf["enforcement hooks<br/>dedup + budget"]
        Stop["stop-signal hooks<br/>orchestrator_action_required"]
        CB["circuit-breaker hooks<br/>consecutive failures"]
        Catalog["SkillCatalog<br/>deferred capability"]
    end

    subgraph EventSpine["Event Spine (source of truth)"]
        Bus["EventBus<br/>bus.py"]
        Store[("EventStore<br/>store.py")]
        State["SessionState<br/>projections.py"]
        RC["RunControl<br/>pause.py"]
        BB["Blackboard<br/>facade.py"]
        CM["ContextMap<br/>context_map.py"]
    end

    Deps["Deps<br/>deps.py · make_deps"]
    Skills["SkillRegistry<br/>registry.py"]
    Prompts["Prompt Blocks<br/>blocks.py"]

    TUI --> Build
    Build --> Agent
    Build --> Capabilities
    Build --> Prompts
    Deps --> Agent
    Skills --> Catalog
    Catalog --> Agent
    EvHooks -->|publish| Bus
    Enf -->|publish failed ToolReturned| Bus
    Stop -->|raise RunPaused| Agent
    CB -->|reads RC · raises RunPaused| Agent
    Bus -->|append| Store
    Bus -->|dispatch envelope| State
    Bus -->|dispatch envelope| RC
    Bus -->|dispatch envelope| BB
    Bus -->|dispatch envelope| CM
    Replay -->|before_run · EventBus.replay| Bus
    CMHooks -->|before_run refresh · publish ContextMapDistilled| Bus
    CMHooks -->|before_model_request · inject context-map part| Agent
```

---

## 3. Tool Dispatch & Enforcement — the central flow

Why this matters: three hooks shape every tool call, and the two failure modes
look different to the model. `ToolFailed` is *model-visible* (it adapts, no retry
budget consumed); `RunPaused` *aborts the run* and the TUI surfaces it. Note the
wrap order: stop-signal is outer, enforcement is inner — so a policy refusal
propagates *through* stop-signal untouched. `after_tool_execute` does not fire on
a wrap raise, which is why enforcement publishes the failed `ToolReturned` itself
(keeps the log as source of truth for the circuit breaker).

```mermaid
sequenceDiagram
    actor User
    participant TUI as TUI / REPL
    participant Agent as Agent (pydantic-ai)
    participant EvHook as event hooks
    participant CB as circuit-breaker<br/>(before_tool_execute)
    participant Stop as stop-signal<br/>(tool_execute wrap · outer)
    participant Enf as enforcement<br/>(tool_execute wrap · inner)
    participant Handler as tool handler
    participant Bus as EventBus / Store
    participant Proj as Projections

    User->>TUI: prompt
    TUI->>Agent: agent.iter(prompt, deps)
    Agent-->>Agent: model requests a tool call

    Note over Agent,Handler: before_tool_execute
    Agent->>EvHook: publish ToolCalled
    EvHook->>Bus: publish(ToolCalled)
    Bus->>Proj: dispatch envelope
    Agent->>CB: check RunControl.consecutive_failures
    alt failures >= max_retries
        CB-->>Agent: raise RunPaused(consecutive_failures)
        Agent-->>TUI: RunPaused propagates
        TUI-->>User: [run paused: consecutive_failures (threshold N)]
    else allowed
        Note over Agent,Handler: tool_execute wrap chain
        Agent->>Stop: handler(args)
        Stop->>Enf: handler(args)  (inner wrap)
        alt duplicate / budget breach
            Enf->>Bus: publish ToolReturned(failed=True)
            Bus->>Proj: dispatch
            Enf-->>Stop: raise ToolFailed
            Stop-->>Agent: re-raise ToolFailed (propagates)
            Agent-->>Agent: model sees failed-tool result, adapts
        else allowed
            Enf->>Handler: handler(args)
            Handler-->>Enf: result
            Enf-->>Stop: result
            Stop->>Stop: inspect result for orchestrator_action_required
            alt human action required
                Stop-->>Agent: raise RunPaused(human_action_required, content)
                Agent-->>TUI: RunPaused propagates
                TUI-->>User: content (verbatim)
            else normal result
                Stop-->>Agent: result
                Note over Agent,EvHook: after_tool_execute
                Agent->>EvHook: publish ToolReturned(failed=False)
                EvHook->>Bus: publish(ToolReturned)
                Bus->>Proj: dispatch
                Agent-->>Agent: model continues
            end
        end
    end
    Agent-->>TUI: final output
    TUI-->>User: rendered text
```

---

## 4. Event-Sourced Spine — the single write path

`EventBus.publish` is the *only* code path that records an event: append to the
store (monotonic offset) under a lock, then dispatch the envelope to subscribers
in subscription order. Awaiting each subscriber gives read-your-writes
consistency. At startup, `EventBus.replay()` rebuilds every projection from the
complete event log. Every event carries a `workspace_key`; the bus stamps a blank one
and rejects a foreign one, and replay dispatches only its own workspace's events.

The nine concrete events: `SessionStarted`, `ToolCalled`, `ToolReturned` (with
`failed` flag), `AssistantResponded`, `MemoryWritten`, `StateAppended`, `FactSet`,
`SummarySet`, `ContextMapDistilled`.

```mermaid
graph LR
    Writers["Writers<br/>event hooks · enforcement hooks<br/>stop-signal · skills"]
    Publish["EventBus.publish<br/>bus.py — the write boundary"]
    Append["EventStore.append<br/>store.py — assigns offset"]
    Log[("Append-only log<br/>envelopes: offset + event")]
    Subs["Subscribers (async, in subscription order)<br/>wired in make_deps — deps.py"]
    Mem["Blackboard.memory<br/>blackboard/memory.py"]
    BbState["Blackboard.state<br/>blackboard/state.py"]
    Sess["SessionState<br/>events/projections.py"]
    Ctrl["RunControl<br/>control/pause.py"]
    CMap["ContextMap<br/>context_map.py"]

    Writers -->|publish event| Publish
    Publish -->|append| Append
    Append --> Log
    Publish -->|dispatch envelope| Subs
    Subs --> Mem
    Subs --> BbState
    Subs --> Sess
    Subs --> Ctrl
    Subs --> CMap
    Log -->|startup EventBus.replay| Subs
```

```mermaid
graph TD
    Start(("publish"))
    Lock{"async lock<br/>(no interleave)"}
    Append["store.append(event)<br/>→ envelope(offset)"]
    Disp["dispatch envelope<br/>to subscribers in order"]
    Await["await each subscriber<br/>(read-your-writes)"]
    Done(("return envelope"))

    Start --> Lock --> Append --> Disp --> Await --> Done
```

---

## 5. Control Plane — run lifecycle & the failure counter

Two things pydantic-ai does *not* cover natively, both raising `RunPaused`:
**consecutive tool failures** (circuit breaker) and the **human-in-loop
stop-signal**. Token/request/tool-call budgets are `UsageLimitExceeded`, owned by
the framework — *not* here. `RunControl` (a projection, like `SessionState`)
derives the consecutive-failure count from `ToolReturned(failed=...)` on the log,
so the log stays the source of truth and the breaker can be rebuilt by replay.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Running: agent.iter(prompt)
    Running --> Running: tool call / model round
    Running --> Paused: RunPaused raised<br/>by circuit-breaker OR stop-signal
    Running --> BudgetExhausted: UsageLimitExceeded<br/>(framework-owned)
    Running --> Completed: final result
    Paused --> Idle: TUI surfaces reason<br/>(run aborted)
    BudgetExhausted --> Idle: TUI surfaces limit
    Completed --> Idle: output rendered

    state Running {
        [*] --> Counting
        Counting --> Counting: ToolReturned(failed=True) → +1
        Counting --> Counting: ToolReturned(failed=False) → reset 0
        Counting --> Tripped: consecutive_failures >= max_retries
        note right of Tripped
            circuit-breaker before_tool_execute
            raises RunPaused(consecutive_failures)
        end note
    }
```

```mermaid
graph TD
    TR{"ToolReturned event<br/>on the log"}
    Fail["failed == True<br/>consecutive_failures += 1"]
    Ok["failed == False<br/>consecutive_failures = 0"]
    Check{"consecutive_failures<br/>>= max_retries?"}
    Trip["circuit-breaker hook<br/>raises RunPaused"]
    Allow["allow next tool call"]

    TR --> Fail
    TR --> Ok
    Fail --> Check
    Ok --> Allow
    Check -->|yes| Trip
    Check -->|no| Allow
```

---

## 6. Skills — progressive disclosure & execution

Discovery is deterministic and idempotent (`glob */SKILL.md` over system-then-
project roots, first-wins on name/alias collision). The base agent sees only a
compact catalog (the capability `description` = `catalog_text`); the skill *tool
schemas* are hidden until the model calls `load_capability("skills")`. Execution
is a tool closure that dynamically imports the skill's `skill.py` and calls
`execute(SkillContext, arguments)` — `SkillContext` is a frozen adapter built
from `Deps`, so skill authors never touch `RunContext`. Knowledge skills are never
callable tools; they are served on demand via `read_skill`.

```mermaid
graph TD
    Roots["roots: system_skills/ · <workspace>/corvid-harness/skills/"]
    Glob["glob */SKILL.md<br/>sorted, first-wins"]
    Parse["parse_skill_frontmatter<br/>manifest.py"]
    Split{"type?"}
    Tools["tool/skill manifests<br/>+ auto_invokable"]
    Know["knowledge manifests"]
    Aliases["alias table<br/>(frontmatter aliases:)"]
    Reg["SkillRegistry<br/>registry.py"]

    Roots --> Glob --> Parse --> Split
    Split -->|tool / skill| Tools
    Split -->|knowledge| Know
    Tools --> Reg
    Know --> Reg
    Aliases --> Reg

    Reg -->|catalog_text| Desc["capability description<br/>(compact: name — description)"]
    Cap["SkillCatalog capability<br/>defer_loading=True · id='skills'"]
    Desc --> Cap
    Cap -->|seen by base agent| BaseAgent["Agent system prompt"]
    BaseAgent -->|model calls| Load["load_capability('skills')"]
    Load -->|exposes tool schemas| ToolSchemas["skill Tool schemas"]
    ToolSchemas -->|model calls a skill| Closure["tool closure<br/>registry._make_skill_tool"]

    Closure --> Resolve["resolve manifest by name/alias"]
    Resolve --> Ctx["SkillContext.from_run(ctx)<br/>frozen adapter over Deps"]
    Ctx --> Import["dynamic import skill.py<br/>_import_skill_module"]
    Import --> Exec["execute(skill_ctx, arguments)"]
    Exec --> Result["str(result) → model-visible text"]
```

```mermaid
sequenceDiagram
    participant Model
    participant Cap as SkillCatalog (deferred)
    participant Reg as SkillRegistry
    participant Closure as skill tool closure
    participant SkillPy as skill.py (dynamic import)

    Model->>Cap: load_capability("skills")
    Cap-->>Model: tool schemas + read_skill + list_personas
    Model->>Closure: call skill tool(arguments)
    Closure->>Reg: resolve(name)
    Reg-->>Closure: SkillManifest (or None)
    Closure->>Closure: SkillContext.from_run(ctx)
    Closure->>SkillPy: dynamic import skill.py
    Closure->>SkillPy: execute(skill_ctx, arguments)
    SkillPy-->>Closure: result value
    Closure-->>Model: str(result)
    Note over Closure: flows through same Hooks / ToolPolicy<br/>as any tool — no skill-specific control flow
```

---

## Diagram Inventory

| # | Diagram | Type | Scope | Anchored in |
|---|---------|------|-------|-------------|
| 1 | System Context | context | harness ↔ externals | `tui.py`, `agent.py`, `config.py` |
| 2 | Container | container | major modules + wiring | `agent.py`, `deps.py`, `context_map.py` |
| 3 | Tool Dispatch & Enforcement | sequence | one tool call's hook chain | `enforcement.py`, `stop_signal.py`, `circuit_breaker.py`, `agent.py` |
| 4 | Event-Sourced Spine | data flow | the write boundary + projections | `bus.py`, `store.py`, `projections.py`, `facade.py`, `context_map.py` |
| 5 | Control Plane | state machine | run lifecycle + failure counter | `pause.py`, `circuit_breaker.py`, `stop_signal.py` |
| 6 | Skills Progressive Disclosure | component + sequence | discovery → catalog → execution | `registry.py`, `capability.py`, `context.py` |

---

## Maintenance note

These diagrams describe the rewrite (v2) on pydantic-ai. When a hook is added or
the wrap order changes, update diagram 3 in the same commit. When a new
projection subscribes to the bus, update diagram 4. When a new `RunPaused`
reason is introduced, update diagram 5. Validate each diagram against the actual
code path it claims to show before committing.
