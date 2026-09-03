#!/usr/bin/env python
"""Manually refresh the context map distiller to incorporate pending evidence.

This script:
1. Loads the current event log
2. Calls context_map.refresh() to run the distiller
3. Shows the updated observations and rendered map
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pydantic_ai.models import Model

from corvid_harness.agent import build_agent
from corvid_harness.deps import make_deps


async def main() -> None:
    """Refresh the context map distiller."""
    workspace = Path.cwd()

    print("=" * 70)
    print("Context Map Distiller Refresh")
    print("=" * 70)
    print(f"\nWorkspace: {workspace}")

    # Make deps
    deps = make_deps(workspace)
    print(f"Event store: {type(deps.bus.store).__name__}")

    # Replay to load historical observations
    print("\nReplaying event log to load projections...")
    await deps.bus.replay()
    print("✓ Replay complete")

    # Check event log size
    all_events = await deps.bus.store.read()
    print(f"  Total events in log: {len(all_events)}")
    print(f"  Context map loaded {len(deps.context_map._observations)} observations")
    print(f"  Processed through offset: {deps.context_map.processed_through_offset}")

    # Build agent for model access
    print("\nBuilding agent...")
    agent = build_agent(deps)
    model = agent.model
    assert isinstance(model, Model)  # build_agent always resolves a concrete model

    # Trigger a new distill run
    print("\nRefreshing context map (running distiller on pending evidence)...")
    session_id = "manual-distiller-refresh"

    try:
        await deps.context_map.refresh(model, session_id=session_id)
        print(f"✓ Distiller refresh complete")
    except Exception as e:
        print(f"✗ Distiller refresh failed: {e}")
        import traceback

        traceback.print_exc()
        return

    # Show updated state
    print(f"\n" + "=" * 70)
    print(f"Updated Context Map State")
    print("=" * 70)
    print(f"Observations: {len(deps.context_map._observations)}")
    print(f"Processed through offset: {deps.context_map.processed_through_offset}")

    print(f"\nObservations:")
    for key in sorted(deps.context_map._observations.keys())[:10]:
        obs = deps.context_map._observations[key]
        print(f"  [{obs.kind:12}] {key:35} {obs.summary[:50]}...")

    # Show rendered output
    rendered = deps.context_map.render()
    print(f"\n" + "=" * 70)
    print("Rendered Context Map")
    print("=" * 70)
    if rendered:
        print(rendered)
    else:
        print("(empty)")

    print(f"\n" + "=" * 70)
    print("✓ Context map distiller refresh complete")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
