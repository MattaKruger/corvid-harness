#!/usr/bin/env python
"""Trigger a context map refresh to distill pending findings into workspace observations."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pydantic_ai.models import Model

from corvid_harness.agent import build_agent
from corvid_harness.deps import make_deps


async def main() -> None:
    """Refresh the context map by distilling pending events."""
    workspace = Path.cwd()
    deps = make_deps(workspace)

    print(f"Workspace: {workspace}")
    print(f"Event store offset: {deps.bus.store.last_offset}")

    # Build agent for model access
    agent = build_agent(deps)
    model = agent.model
    assert isinstance(model, Model)  # build_agent always resolves a concrete model

    # Run refresh — distiller will read pending events and synthesize observations
    print("\nRefreshing context map (running distiller on pending events)...")
    await deps.context_map.refresh(model, session_id="context-refresh")

    # Show the updated map
    rendered = deps.context_map.render()
    print("\nUpdated context map:")
    print(rendered or "(empty)")

    # Show observations
    print(f"\nTotal observations: {len(deps.context_map._observations)}")
    for key, obs in deps.context_map._observations.items():
        print(f"  [{obs.kind:12}] {key}: {obs.summary[:60]}...")


if __name__ == "__main__":
    asyncio.run(main())
