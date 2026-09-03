#!/usr/bin/env python
"""Diagnose why the distiller hasn't been re-run."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from corvid_harness.deps import make_deps
from corvid_harness.events import ContextMapDistilled, StateAppended


async def main() -> None:
    workspace = Path.cwd()
    deps = make_deps(workspace)

    print("=" * 70)
    print("Context Map Distiller Gap Analysis")
    print("=" * 70)

    # Read all events
    all_events = await deps.bus.store.read()
    print(f"\nEvent Log Summary:")
    print(f"  Total events: {len(all_events)}")
    print(f"  Log spans offsets 0-{len(all_events) - 1}")

    # Find the last ContextMapDistilled event
    distilled = [e for e in all_events if isinstance(e.event, ContextMapDistilled)]
    print(f"\nDistilled Events:")
    print(f"  Total ContextMapDistilled events: {len(distilled)}")

    if distilled:
        latest = distilled[-1]
        print(f"  Most recent: offset {latest.offset}")
        print(f"    session_id: {latest.event.session_id}")
        print(f"    processed_through_offset: {latest.event.processed_through_offset}")
        print(f"    observations: {len(latest.event.observations)}")

        # What's the gap?
        gap = (len(all_events) - 1) - latest.event.processed_through_offset
        print(f"\n  Gap since last distill:")
        print(f"    Last processed: offset {latest.event.processed_through_offset}")
        print(f"    Current end: offset {len(all_events) - 1}")
        print(f"    Unprocessed events: {gap}")

    # Check for audit findings
    audit_events = [
        e
        for e in all_events
        if isinstance(e.event, StateAppended)
        and any(
            kw in e.event.text.lower() for kw in ["dispute", "audit", "false positive", "resolved"]
        )
    ]

    print(f"\nAudit/Dispute Events:")
    print(f"  Total: {len(audit_events)}")
    if audit_events:
        print(f"  Range: offset {audit_events[0].offset}-{audit_events[-1].offset}")
        print(f"  Detail:")
        for envelope in audit_events:
            text = envelope.event.text
            summary = text[:50].replace("\n", " ")
            print(f"    [{envelope.offset}] {summary}...")

    # Check if these audit events are after the last distill
    if distilled and audit_events:
        latest_distill = distilled[-1].event.processed_through_offset
        recent_audits = [e for e in audit_events if e.offset > latest_distill]
        print(f"\n  Audit events AFTER last distill: {len(recent_audits)}")
        if recent_audits:
            print(f"    These need to be synthesized by running refresh()")

    print("\n" + "=" * 70)
    print("Diagnosis:")
    print("=" * 70)
    print("""
The context map distiller has NOT been re-run since audit findings were recorded.

Root cause:
  - Audit findings recorded at offsets 1737, 1763, 1767 (StateAppended events)
  - Latest ContextMapDistilled: offset 1850, processed_through_offset=195
  - The distiller only processed events 0-195, missing all audit findings

Why this happened:
  - The distiller runs via context_map.refresh() in agent before_run hook
  - It seems the most recent session (01a00a02...) did not trigger a new refresh,
    or the refresh was skipped, or failed silently

Solution:
  - Run an agent turn to trigger before_run → refresh
  - OR call refresh() manually with a model
  - This will synthesize the audit findings into observations
  - The observations will appear in the next rendered context map
""")


if __name__ == "__main__":
    asyncio.run(main())
