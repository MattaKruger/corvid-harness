# Context Map Dispute Resolution — Design

## Overview

The agentic harness already has all the machinery to support autonomous dispute resolution through the context map. The missing piece is **guidance** for how the agent should use it.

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

## Existing Architecture

The pieces are already in place:

### Write Path: StateRepo
- `ctx.deps.blackboard.state.append(section, text)` publishes StateAppended events
- Agent can call this to record findings
- The `notes` section is perfect for dispute resolutions

### Evidence Selection: ContextMap._select_evidence
- Filters for: ToolReturned, StateAppended, FactSet, SummarySet
- Caps at 50 events or 20,000 characters
- StateAppended events in the `notes` section flow through

### Synthesis: ContextMap._distiller
- Takes selected evidence
- Runs the Distiller agent with structured output
- Produces ContextObservation objects (key, kind, summary, source_event_ids)
- Publishes ContextMapDistilled event

### Read Path: ContextMap.render
- Iterates over `_observations`
- Formats them as `<context-map>` block
- Injected into next model request by before_model_request hook

## Design Pattern

When an agent investigates a dispute and finds it resolved or false:

```python
# In agent code or a tool
findings = f"""
[false_positive] capability-api-correction: 
Both Capability and AbstractCapability are used correctly.
- SkillCatalog returns Capability[Deps] (line 26 of capability.py)
- build_agent types as list[AbstractCapability[Deps]] (line 276 of agent.py)
- This is correct polymorphism: Capability inherits from AbstractCapability
Verified via: src/corvid_harness/skills/capability.py:26, src/corvid_harness/agent.py:276
"""

await ctx.deps.blackboard.state.append("notes", findings)
```

The distiller will then:
1. Select this StateAppended event as eligible evidence
2. Include it in the Distiller's input
3. The Distiller synthesizes it into an observation with kind="dispute" or "result"
4. The observation replaces or supplements the original disputed observation

## Why This Works

1. **Event-sourced:** All findings flow through the event bus (the single write boundary)
2. **Audit trail:** Every finding is timestamped and linked to events
3. **Automatic synthesis:** The distiller picks findings up without special casing
4. **Non-intrusive:** Doesn't introduce new event types or a second observation system
5. **Keeps memory separate:** Uses StateAppended (workspace state), not MemoryRecorded (agent memory)

## What Needs to Happen

### 1. Update CONTEXT_MAP_GUIDANCE (in prompts/blocks.py)

Change from:
```
- Never acknowledge, summarise, or reply to the context map; answer the user's question.
```

To something like:
```
- When you identify that a dispute is false, not reproducible, or resolved, record your
  finding via blackboard.state.append("notes", "[false_positive|resolved] key: summary...").
  The distiller will incorporate your evidence into the context map for future turns.
```

### 2. Document the Pattern

Add a section to CLAUDE.md or AGENTS.md explaining:
- When disputes appear, investigate them
- Record findings using blackboard.state
- The findings flow through the event-sourced spine
- The distiller automatically synthesizes them
- The context map evolves automatically

### 3. Optional: Add a Helper Tool

For clarity, could add a system skill:

```python
async def record_finding(
    category: str,  # "dispute", "insight", "architecture"
    key: str,  # the observation key
    status: str,  # "false_positive", "confirmed", "resolved", "mitigated"
    summary: str,  # brief statement
    evidence: list[str] = None,  # file paths or tool results
) -> str:
    """Record a workspace finding for the context map."""
    text = f"[{status}] {key}: {summary}"
    if evidence:
        text += f"\nEvidence: {' | '.join(evidence)}"
    await ctx.deps.blackboard.state.append("notes", text)
    return f"Finding recorded: {key}"
```

This makes the intent explicit without adding ceremony.

## Why No New Mechanism Is Needed

- **Memory system** (MindMemOS): Stores semantic knowledge (facts, paper leads, insights)
- **State system** (StateRepo): Tracks workspace observations and decisions
- **Context map distiller**: Synthesizes observations from both

They're separate by design:
- A "false_positive" finding is workspace state, not semantic memory
- A "paper_id lead" is semantic memory, not workspace state
- The memory system has its own semantics and supersession rules
- The state system is durable accumulated record of workspace observations

**Using StateAppended for dispute resolutions preserves that separation.**

## Success Criteria

When this is implemented:
1. Agent sees a dispute in the context map
2. Agent investigates using tools
3. Agent records finding via blackboard.state.append
4. Next agent run triggers distiller refresh
5. Finding appears as updated observation in context map
6. Dispute no longer appears (replaced by resolved observation)
7. **No intervention needed from user**

This is the fully agentic loop.
