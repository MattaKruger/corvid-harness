"""Dependency injection seam for the agent.

Principle #1: one agent-construction path, ``Agent[Deps, Output]`` with ``deps_type=Deps``
injected via ``RunContext``. No module globals, no second deps-less construction path.

``Deps`` carries the event bus (the write boundary) plus the workspace root the generic
harness capabilities operate on. Domain repositories and projections are added here
incrementally as features land — this is the single place they get assembled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .events import EventBus, EventStore, SessionState

if TYPE_CHECKING:
    from .blackboard import Blackboard
    from .context_map import ContextMap
    from .control import RunControl
    from .prompts import ToolPolicy
    from .skills import SkillRegistry


@dataclass(frozen=True, slots=True)
class Deps:
    """Dependencies injected into every agent run via ``RunContext[Deps]``.

    Domain projections and policy objects are added here incrementally as features land —
    this is the single place they get assembled. ``state`` is the live :class:`SessionState`
    projection (subscribed to the bus); ``tool_policy`` is the mutable per-run guard held by
    reference so the enforcement hooks can mutate it across a run; ``run_control`` is the
    control-plane projection (consecutive-failure count, derived from the log) the circuit
    breaker reads; ``blackboard`` is the Feature 2 projection facade.
    """

    workspace: Path
    bus: EventBus
    state: SessionState
    tool_policy: ToolPolicy
    run_control: RunControl
    skills: SkillRegistry
    blackboard: Blackboard
    context_map: ContextMap


def make_deps(workspace: Path) -> Deps:
    """Wire the event-sourced spine (store + bus + state projection) and return ``Deps``.

    One place assembles the generic infra + domain projections. The ``SessionState``
    projection subscribes to the bus so it stays in sync with the log (read-your-writes).
    The ``SkillRegistry`` is constructed from the system + project skill roots and
    discovered synchronously from the local filesystem. ``DATABASE_URL`` selects durable SQL event
    storage; all projections remain in memory and rebuild from the event log at startup.
    """
    # Late imports keep the composition root from participating in the domain modules'
    # annotation-only dependency on ``Deps``.
    from .blackboard import Blackboard  # noqa: PLC0415
    from .config import settings  # noqa: PLC0415
    from .context_map import ContextMap  # noqa: PLC0415
    from .control import RunControl  # noqa: PLC0415
    from .prompts import ToolPolicy  # noqa: PLC0415
    from .skills import SkillRegistry  # noqa: PLC0415

    if settings.database_url:
        from .storage import SqlEventStore  # noqa: PLC0415
        from .storage.db import make_sessionmaker  # noqa: PLC0415

        store = SqlEventStore(make_sessionmaker(settings.database_url))
    else:
        store = EventStore()

    bus = EventBus(store, str(workspace.resolve()))
    state = SessionState()
    run_control = RunControl()
    skills = SkillRegistry(
        roots=[
            Path(__file__).parent / "skills" / "system_skills",
            workspace / "deverino" / "skills",
        ]
    )
    skills.discover()
    blackboard = Blackboard(bus)
    context_map = ContextMap(bus, token_budget=settings.context_map_token_budget)
    bus.subscribe(state.apply)
    bus.subscribe(run_control.apply)
    bus.subscribe(context_map.apply)
    return Deps(
        workspace=workspace,
        bus=bus,
        state=state,
        tool_policy=ToolPolicy(),
        run_control=run_control,
        skills=skills,
        blackboard=blackboard,
        context_map=context_map,
    )


__all__ = ["Deps", "make_deps"]
