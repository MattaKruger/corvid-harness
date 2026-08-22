# Missing: Automated Dispute Resolution Mechanism

## The Issue

In an agentic harness, when disputes appear in the context map, there should be a mechanism for the agent to:

1. Recognize disputes during a run
2. Investigate them (via tools)
3. Record findings as `StateAppended` events
4. Let the distiller pick those findings up
5. Synthesize them into updated observations
6. The context map automatically evolves based on agent work

**This mechanism doesn't exist yet.**

## Current Architecture

**What does work:**
- The context map shows disputes as observations
- The agent treats the context map as data (per CONTEXT_MAP_GUIDANCE in blocks.py line 62-66)
- The agent can run tools and publish events
- The distiller can synthesize any StateAppended events into observations

**What doesn't work:**
- No explicit mechanism to "resolve" a dispute
- No tool to say "dispute X is false because Y"
- No automatic triggering based on dispute presence
- Agent is told to ignore/not acknowledge the context map (blocks.py line 65)

## Design Gap

The CONTEXT_MAP_GUIDANCE says:
> "Never acknowledge, summarise, or reply to the context map; answer the user's question."

This means:
- The agent is **passive** about the context map
- The agent only acts on **explicit user requests**
- Disputes sit inert until the user asks about them

## What Should Exist

For a fully agentic context map loop:

### Option A: Tool-based Resolution
A `record_finding` or `resolve_dispute` tool:
```python
@tool
async def record_finding(
    key: str,  # e.g., "capability-api-correction"
    kind: str,  # "result", "false_positive", "real_issue"
    summary: str,  # The resolution
    details: str,  # Detailed explanation
) -> str:
    """Record a dispute resolution finding to the event log."""
    event = StateAppended(
        session_id=session_id, section="findings", text=f"[{kind}] {key}: {summary}\n\n{details}"
    )
    await bus.publish(event)
    return "Finding recorded"
```

Then the distiller would pick it up and synthesize it.

### Option B: Automatic Detection
The agent could:
1. Parse the context map at the start of each run
2. Identify high-priority disputes
3. Autonomously investigate them
4. Record resolutions when found

This requires:
- An `analyze_dispute(key)` tool
- Guidance in the SOUL to investigate disputes
- A threshold/priority system for which ones to tackle

### Option C: Explicit User Delegation
(What we're doing now)
- User identifies disputes
- User asks agent to investigate
- Agent uses tools to gather evidence
- Agent records findings manually via a script

## The Gap in the Current Design

The architecture assumes disputes are **static** — they come in via the context map block, the agent sees them, but has no mechanism to resolve them dynamically.

For disputes to flow through the event-sourced spine:
- **Write path:** Agent must publish StateAppended events with findings
- **Distiller path:** Those events must be synthesized into observations
- **Read path:** Observations appear in the next context map render

**Currently missing:** The agent has no sanctioned way to trigger the write path for dispute resolutions.

## Why This Matters

The whole point of the context map is to:
1. Surface workspace state as background data
2. Let the agent work and make observations
3. Evolve the map automatically as the agent learns

**Right now, disputes are frozen.** Once they appear, they stay until manually updated via scripts.

## Recommended Fix

Add a system skill or built-in tool:

```python
async def record_workspace_finding(
    category: str,  # "dispute", "insight", "architecture"
    key: str,
    status: str,  # "false_positive", "confirmed", "resolved"
    summary: str,
    evidence: list[str] = None,  # pointers to tools/files/tests that prove it
) -> str:
    """Record a workspace finding that gets distilled into the context map."""
```

Then update CONTEXT_MAP_GUIDANCE to say:
> "When you discover that a dispute is false or has been resolved, use `record_workspace_finding` to capture your evidence. The distiller will incorporate your findings into the context map for future turns."

This closes the loop: **disputes → agent investigation → findings → distilled observations → updated context map.**
