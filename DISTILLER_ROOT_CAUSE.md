# Root Cause: Why the Distiller Didn't Update the Context Map

## The Issue

The `<context-map>` block in the system prompt contains stale disputes from earlier sessions. The user resolved these disputes in the last session, but the context map still shows the old disputes.

## Root Cause

**The context map distiller has not been re-run since the audit findings were recorded.**

### Evidence

- **Total events in log:** 1921 (offsets 0-1920)
- **Last ContextMapDistilled event:** offset 1850
  - `processed_through_offset=195` (only processed first 196 events)
  - 7 observations synthesized from events 0-195
- **Audit findings recorded at:** offsets 1737, 1763, 1767 (StateAppended events)
- **Gap:** 1725 unprocessed events (195 to 1920)

### Timeline

1. The distiller last ran and synthesized observations at offset 1850
2. It only processed events 0-195 (stopping early)
3. Much later, audit findings were recorded at offsets 1737, 1763, 1767
4. **The distiller was never re-run to incorporate those audit findings**

## Why the Distiller Didn't Run

The distiller runs in the agent's `before_run` hook:

```python
@hooks.on.before_run
async def refresh(ctx: RunContext[Deps]) -> None:
    try:
        await ctx.deps.context_map.refresh(ctx.model, _session_id(ctx))
    except Exception:
        _log.exception("context map refresh failed; using the last good map")
```

So the distiller would normally run automatically when an agent turn starts. But:

1. The most recent session (01a00a02-c40e-73e4-be1e-e29a0e4f8f01) started at offset 1850
2. That session **did** publish a ContextMapDistilled event
3. But that event was created BEFORE the audit findings (offsets 1737-1767) were recorded
4. So the timing is: distill event at 1850, then audit events at 1737, 1763, 1767

This suggests the audit events were recorded in a **different session** or via a different mechanism (script) than the agent run that published the distill event at 1850.

## The Fix

To update the context map with the audit findings:

**Run a new agent turn.** This will:

1. Trigger `before_run` hook
2. Call `context_map.refresh()`
3. The distiller will:
   - Select events from offset 196 onward (after processed_through_offset=195)
   - Find the audit StateAppended events (1737, 1763, 1767) + other evidence
   - Synthesize them into observations
   - Publish a new ContextMapDistilled event with updated observations
4. Future renders will include the new observations

Alternatively, you can call `refresh()` manually with a model instance if you don't want a full agent run.

## What the Observations Should Contain

Once the distiller re-runs, it should synthesize observations about:
- The audit findings (9 false positives, 2 real issues from DISPUTE_RESOLUTION.md)
- Dispute resolutions categorized by kind (e.g., "result", "boundary", "schema")
- Status of test suite (354 passing)
- Capability API correctness
- Event construction validity

These will then appear in the rendered `<context-map>` block for the next model request.
