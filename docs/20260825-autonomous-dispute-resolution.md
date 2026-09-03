# Autonomous Dispute Resolution via Context Map

## Overview

The agentic harness supports **fully autonomous dispute resolution** through the context map. When the agent encounters a disputed observation, it can investigate using tools and record findings that automatically flow through the event-sourced spine back into the context map.

This document describes the mechanism, the pattern, and the workflow.

## The Complete Loop

```
1. Context map shows disputes (observations synthesized by distiller)
   ↓
2. Agent sees them in the prompt
   ↓
3. Agent investigates (using tools: read_file, search_files, run_command, etc.)
   ↓
4. Agent records findings via blackboard.state.append("notes", "...")
   ↓
5. StateAppended events published to event bus
   ↓
6. Distiller picks them up on next refresh()
   ↓
7. Distiller synthesizes them into observations
   ↓
8. Context map re-renders with updated observations
   ↓
9. Agent sees resolved/false-positive disputes in next turn
```

No user intervention needed. The loop is fully agentic.

## Architecture

The pieces are already in place:

### Write Path: StateRepo
- `await ctx.deps.blackboard.state.append(section, text)` publishes `StateAppended` events
- The `notes` section is perfect for dispute resolutions
- Any skill can call this; findings are timestamped and linked to the event log

### Evidence Selection: ContextMap._select_evidence
- Filters for: `ToolReturned`, `StateAppended`, `FactSet`, `SummarySet`
- Caps at 50 events or 20,000 characters
- `StateAppended` events in the `notes` section flow through automatically

### Synthesis: ContextMap._distiller
- Takes selected evidence
- Runs the Distiller agent with structured output
- Produces `ContextObservation` objects (key, kind, summary, source_event_ids)
- Publishes `ContextMapDistilled` event

### Read Path: ContextMap.render
- Iterates over `_observations`
- Formats them as `<context-map>` block
- Injected into next model request by `before_model_request` hook

## The Pattern

When an agent investigates a dispute and finds it resolved or false:

```python
# In agent code during investigation
findings = f"""
[false_positive] baseevent-type-field:
BaseEvent.type is correctly required. All concrete event subclasses
(SessionStarted, ToolCalled, ToolReturned, etc.) provide a type default via
Literal[...] fields. The "type mismatch" dispute was based on incomplete
inspection of how Pydantic defaults work.

Verified at: src/corvid_harness/events/base.py:35 (BaseEvent.type: str)
and src/corvid_harness/events/base.py:83-108 (concrete subclasses with defaults)
"""

await ctx.deps.blackboard.state.append("notes", findings)
```

The distiller will then:
1. Select this `StateAppended` event as eligible evidence
2. Include it in the Distiller's input
3. The Distiller synthesizes it into an observation with kind="dispute" or "result"
4. The observation replaces or supplements the original disputed observation in the context map

## Status Tags

Use one of these tags at the start of your finding (in square brackets):

- `[false_positive]` — The dispute is not a real issue; it was based on misunderstanding or incomplete information.
- `[confirmed]` — The dispute is real; you've verified it's a genuine problem.
- `[resolved]` — The dispute exists but you've fixed it.
- `[mitigated]` — The dispute exists but the impact is acceptable or a workaround exists.

## Why This Works

1. **Event-sourced:** All findings flow through the event bus (the single write boundary)
2. **Audit trail:** Every finding is timestamped and linked to events
3. **Automatic synthesis:** The distiller picks findings up without special casing
4. **Non-intrusive:** Doesn't introduce new event types or a second observation system
5. **Keeps memory separate:** Uses `StateAppended` (workspace state), not `MemoryRecorded` (agent memory)
6. **Separation of concerns:** Workspace observations stay in state; semantic knowledge goes in memory

## Mechanical Details

### StateSection ("notes")

The `notes` section in `StatePayload` is a list of timestamped entries, each an agent finding or agent reasoning. Use it for:
- Dispute investigations and resolutions
- Findings from tool inspections
- Links to verified source code locations

Do **not** use it for:
- Semantic facts (those go to `agent_memory`)
- Session-local decisions (those go to `decisions`)
- Next actions (those go to `next_actions`)

### Formatting

Keep findings concise:
- Start with the status tag: `[false_positive]`, `[confirmed]`, etc.
- Follow with the key (the observation key from the context map)
- Then a brief summary
- Optionally include evidence lines: file paths, tool results, command outputs

Example:
```
[false_positive] capability-api-correction:
Both Capability and AbstractCapability are correct. Capability inherits from
AbstractCapability (verified via __mro__). build_agent types as list[AbstractCapability]
to accept the whole inheritance tree.
Evidence: Capability.__mro__ = (Capability, AbstractCapability, ABC, Generic, object)
```

### Interleaving with Investigation

You don't need to wait until the end of a run to record findings. As soon as you've verified something, append it. The next distiller refresh will pick it up, and you'll see an updated context map in the next turn.

## Example Workflow

```
Turn 1:
- User provides task
- Agent sees [baseevent-type-field] and [capability-api-correction] disputes in context-map
- Agent reads src/corvid_harness/events/base.py to understand BaseEvent.type
- Agent reads src/corvid_harness/agent.py:276 to see how Capability is used
- Agent runs: python -c "from pydantic_ai.capabilities import AbstractCapability, Capability; print(Capability.__mro__)"
- Agent records: await ctx.deps.blackboard.state.append("notes", "[false_positive] capability-api-correction: ...")
- Agent records: await ctx.deps.blackboard.state.append("notes", "[confirmed] baseevent-type-field: ...")
- Agent returns findings to user

Turn 2 (auto-triggered or user-initiated):
- Agent sees updated context-map with resolved observations
- Agent can now focus on other disputes or tasks
```

## Interaction with Capabilities

If you need to record a finding **inside a skill**, the pattern is the same:

```python
# Inside a skill implementation
async def my_skill(ctx: RunContext[Deps], query: str) -> str:
    # ... do investigation ...
    await ctx.blackboard.state.append(
        "notes", "[false_positive] dispute-key: summary with evidence"
    )
    return "Investigation complete"
```

The `ctx.blackboard` (behind permissions) routes to the same `StateRepo` that the agent uses.

## Success Criteria

When this mechanism is working:

1. Agent sees a dispute in the context map
2. Agent investigates using tools
3. Agent records finding via `blackboard.state.append`
4. Next agent run triggers distiller refresh
5. Finding appears as updated observation in context map
6. Dispute is resolved, confirmed, mitigated, or marked false
7. **No user intervention needed**

This is the fully agentic loop.
