"""The :class:`SkillContext` — a thin adapter from ``RunContext[Deps]``.

Feature 4, Phase 4c (Option A, resolved). The old harness's ``SkillContext`` was a
second deps channel carrying ``BlackboardDatabase``/``HarnessConfig``/``SkillPermissions``
— most of which depend on unbuilt features. The rewrite's ``SkillContext`` is a **frozen
dataclass built from ``Deps``** plus per-call fields (``skill_name``, ``arguments``,
``run_id``), so ``skill.py`` authors stay insulated from pydantic-ai's ``RunContext`` and
the skill concept stays portable.

What it carries today (what exists in ``Deps``):
- ``workspace`` — the project root (skills read/write files under it; e.g.
  ``delegate_task`` reads a persona from ``<workspace>/deverino/personas/``).
- ``bus`` — the event log's write boundary (a skill may publish domain events).
- ``state`` — the live :class:`SessionState` projection (read-only view of run state).
- ``skills`` — the registry (a skill may resolve other skills by name/alias).
- ``blackboard`` — the permitted blackboard view (Feature 2): a
  :class:`SkillBlackboard` built from ``Deps.blackboard`` + the skill's
  :class:`SkillPermissions`, granting per-repo ``Reader``/``Writer`` views. This
  unblocks the deferred ``delegate_task`` memory write.
- ``run_id``, ``skill_name``, ``arguments`` — per-call identity + the validated kwargs.

What it does NOT carry (unbuilt — returns with Feature 2 blackboard / Phase 2 caps):
- ``BlackboardDatabase`` / memory writes (Feature 2).
- ``HarnessConfig`` / ``LLMConfig`` (the sub-agent builds its own model via ``build_agent``).
- ``SkillPermissions`` (parsed on the manifest, unenforced until Feature 2).

:class:`SkillResult` keeps the old contract shape (``status``/``content``/``artifacts``)
so existing ``skill.py`` files port with minimal change. The tool closure coerces a
``SkillResult`` to its ``content`` for the model-visible tool return.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pydantic_ai import RunContext

    from ..blackboard.permissions import SkillBlackboard, SkillPermissions
    from ..deps import Deps
    from ..events import EventBus, SessionState
    from .registry import SkillRegistry

SkillStatus = Literal["success", "failed", "blocked", "cancelled", "needs_orchestrator_action"]


@dataclass(frozen=True, slots=True)
class SkillResult:
    """The return contract of ``execute(ctx, arguments)``.

    ``content`` is the model-visible text (what the tool closure returns to the agent);
    ``status``/``artifacts`` carry structured outcome the closure or event log can read.
    Mirrors the old harness's shape so ``skill.py`` ports with minimal change.
    """

    status: SkillStatus
    content: str
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SkillContext:
    """A frozen, framework-agnostic context built from ``RunContext[Deps]``.

    Construct via :meth:`from_run` inside the tool closure — never instantiate by hand
    (the fields must stay in sync with ``Deps``).
    """

    workspace: Any  # pathlib.Path — typed Any to avoid importing Path at runtime in slots
    bus: EventBus
    state: SessionState
    skills: SkillRegistry
    run_id: str
    skill_name: str
    arguments: Mapping[str, Any]
    blackboard: SkillBlackboard

    @classmethod
    def from_run(
        cls,
        ctx: RunContext[Deps],
        *,
        skill_name: str,
        arguments: Mapping[str, Any],
        permissions: SkillPermissions | None = None,
    ) -> SkillContext:
        """Build a ``SkillContext`` from a pydantic-ai :class:`RunContext[Deps]`.

        The single adapter site — ``skill.py`` authors never touch ``RunContext``.
        ``permissions`` defaults to the skill manifest's parsed permissions, supplied
        by the tool closure; the permitted :class:`SkillBlackboard` view is built
        from ``ctx.deps.blackboard`` + those permissions.
        """
        deps = ctx.deps
        from ..blackboard.permissions import SkillBlackboard, SkillPermissions  # noqa: PLC0415

        perms = permissions if permissions is not None else SkillPermissions.from_mapping(None)
        return cls(
            workspace=deps.workspace,
            bus=deps.bus,
            state=deps.state,
            skills=deps.skills,
            run_id=ctx.run_id or "",
            skill_name=skill_name,
            arguments=arguments,
            blackboard=SkillBlackboard(deps.blackboard, perms),
        )


__all__ = ["SkillContext", "SkillResult", "SkillStatus"]
