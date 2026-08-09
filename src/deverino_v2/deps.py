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
    from .control import RunControl
    from .prompts import ToolPolicy
    from .skills import SkillRegistry


def _make_tool_policy() -> ToolPolicy:
    # Late import avoids a circular ``prompts`` ↔ ``deps`` import at module load.
    from .prompts import ToolPolicy  # noqa: PLC0415

    return ToolPolicy()


def _make_run_control() -> RunControl:
    # Late import avoids a circular ``control`` ↔ ``deps`` import at module load.
    from .control import RunControl  # noqa: PLC0415

    return RunControl()


def _make_skills(workspace: Path) -> SkillRegistry:
    # Late import avoids a circular ``skills`` ↔ ``deps`` import at module load —
    # ``skills.registry`` (and ``skills.capability``) import ``Deps`` from this module.
    from .skills import SkillRegistry  # noqa: PLC0415

    skills = SkillRegistry(roots=_skill_roots(workspace))
    skills.discover()
    return skills


def _make_store_and_blackboard(bus: EventBus) -> Blackboard:
    """Build the blackboard on ``bus``; the store stays the in-memory one unless
    ``DATABASE_URL`` is set.

    The blackboard subscribes its projections to ``bus`` here. When
    ``DATABASE_URL`` is set, the in-memory :class:`EventStore` the bus was built
    with is replaced by a :class:`PostgresEventStore` (the bus rebinds its store).
    Construction is synchronous; the async startup replay runs once on the first
    agent run via a ``before_run`` hook.
    """
    from .config import settings  # noqa: PLC0415

    if not settings.database_url:
        from .blackboard import InMemoryBlackboard  # noqa: PLC0415

        return InMemoryBlackboard(bus=bus)
    from .storage import SqlBlackboard, SqlEventStore  # noqa: PLC0415
    from .storage.db import make_sessionmaker  # noqa: PLC0415

    sm = make_sessionmaker(settings.database_url)
    bus.replace_store(SqlEventStore(sm))
    return SqlBlackboard(bus=bus, sessionmaker=sm)


@dataclass(frozen=True, slots=True)
class Deps:
    """Dependencies injected into every agent run via ``RunContext[Deps]``.

    Domain projections and policy objects are added here incrementally as features land —
    this is the single place they get assembled. ``state`` is the live :class:`SessionState`
    projection (subscribed to the bus); ``tool_policy`` is the mutable per-run guard held by
    reference so the enforcement hooks can mutate it across a run; ``run_control`` is the
    control-plane projection (consecutive-failure count, derived from the log) the circuit
    breaker reads; ``blackboard`` is the Feature 2 facade (durable repos + snapshots).
    """

    workspace: Path
    bus: EventBus
    state: SessionState
    tool_policy: ToolPolicy
    run_control: RunControl
    skills: SkillRegistry
    blackboard: Blackboard


def _skill_roots(workspace: Path) -> list[Path]:
    # System skills ship in the package (first → wins on name collision); project skills
    # live at ``<workspace>/deverino/skills/`` (resolved Q3).
    system = Path(__file__).parent / "skills" / "system_skills"
    project = workspace / "deverino" / "skills"
    return [system, project]


def make_deps(workspace: Path) -> Deps:
    """Wire the event-sourced spine (store + bus + state projection) and return ``Deps``.

    One place assembles the generic infra + domain projections. The ``SessionState``
    projection subscribes to the bus so it stays in sync with the log (read-your-writes).
    The ``SkillRegistry`` is constructed from the system + project skill roots and
    discovered synchronously (fs I/O today; the async façade is
    :meth:`SkillRegistry.discover_async`). The ``Blackboard`` (Feature 2) is the
    in-memory implementation by default; a Postgres backed one is selected when a
    ``DATABASE_URL`` is configured (see :mod:`deverino_v2.storage`).
    """
    store = EventStore()
    bus = EventBus(store)
    state = SessionState()
    run_control = _make_run_control()
    skills = _make_skills(workspace)
    blackboard = _make_store_and_blackboard(bus)
    bus.subscribe(state.apply)
    bus.subscribe(run_control.apply)
    return Deps(
        workspace=workspace,
        bus=bus,
        state=state,
        tool_policy=_make_tool_policy(),
        run_control=run_control,
        skills=skills,
        blackboard=blackboard,
    )


__all__ = ["Deps", "make_deps"]
