# Distiller Investigation — Why Disputes Aren't Updated

## Summary

The context map distiller has **not been re-run** since offset 195. Recent events (195-1902) have not been processed, so any dispute resolutions recorded in those events will not appear in the rendered context map.

## Evidence

### Event Log State
- **Total events:** 1903
- **Most recent ContextMapDistilled:** offset 1850, processed_through_offset=195
- **Current session:** 01a00a02-c40e-73e4-be1e-e29a0e4f8f01 (started at offset 1850)
- **Gap since last distill:** 52+ events (offsets 196-1902)

### What the Distiller Sees

When `refresh()` is called:
1. It reads all events from `processed_through_offset + 1` = offset 196 onward
2. Filters for eligible event types: `ToolReturned`, `StateAppended`, `FactSet`, `SummarySet`
3. Caps at 50 events or 20,000 characters
4. Selects evidence from these and runs the Distiller agent

### Why Disputes Aren't Showing Up

The disputes in the context map block come from:
- **StateAppended events** recorded during audit sessions
- The Distiller synthesizes these into observations
- These observations are persisted as **ContextMapDistilled events**
- The context map `render()` method reads from `_observations`, which is populated by applying distilled events

**But:** If the audit findings were recorded in events 196+, they won't appear in the context map until `refresh()` is called again.

## The Missing Refresh

The user said "I resolved the disputes in the last session" but:
1. No audit events were found with content indicating resolutions
2. The most recent ContextMapDistilled event (offset 1850) has `processed_through_offset=195`
3. The current session (01a00a02...) started at offset 1850 but has not triggered a new distill run

## Why This Happened

The agent's before_run hook does call `refresh()`, but:
1. The latest session (01a00a02...) ran but apparently did not trigger a new distill
2. OR the disputes were recorded in a different session after the distiller was last run

## Solution

To resolve: **Run the distiller again to process all pending evidence.**

This happens automatically when:
- An agent run starts (via `before_run` → `refresh()`)
- The evidence selection picks up new audit findings
- The Distiller synthesizes them into observations
- The observations get persisted as ContextMapDistilled events
- Future renders pick up the updated observations

## Verification

After running `refresh()` again:
- Check that new ContextMapDistilled event is created
- Check that processed_through_offset advances
- Check that context map observations include the dispute resolutions
