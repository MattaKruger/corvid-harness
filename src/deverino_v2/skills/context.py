"""The :class:`SkillContext` — a thin adapter from ``RunContext[Deps]``.

Feature 4, Phase 4c (Option A, resolved). The old harness's ``SkillContext`` was a
second deps channel carrying ``BlackboardDatabase``/``HarnessConfig``/``SkillPermissions``
— most of which depend on unbuilt features. The rewrite's ``SkillContext`` is a **frozen
dataclass built from ``Deps``** plus per-call fields (``skill_name``, ``arguments``,
``run_id``), so ``skill.py`` authors stay insulated from pydantic-ai's ``RunContext`` and
the skill concept stays portable.

What it carries today (what exists in ``Deps``):
- ``workspace`` — the project root (skills read and write files under it).
- ``bus`` — the event log's write boundary (a skill may publish domain events).
- ``state`` — the live :class:`SessionState` projection (read-only view of run state).
- ``skills`` — the registry (a skill may resolve other skills by name/alias).
- ``blackboard`` — the permitted blackboard view (Feature 2): a
  :class:`SkillBlackboard` built from ``Deps.blackboard`` + the skill's
  :class:`SkillPermissions`, granting per-repo ``Reader``/``Writer`` views. This
  unblocks the deferred ``delegate_task`` memory write.
- ``retrieval`` — the arXiv corpus :class:`RetrievalService`, so ``search_papers`` stays a
  formatting adapter over a service that runs equally well with no agent present.
- ``doc_retrieval`` — the design-doc :class:`RetrievalService`, which makes ``search_docs``
  a formatting adapter the same way, over the same service class and a different corpus.
- ``run_id``, ``skill_name``, ``arguments`` — per-call identity + the validated kwargs.

What it does NOT carry (unbuilt — returns with Feature 2 blackboard / Phase 2 caps):
- ``BlackboardDatabase`` (the blackboard is projected from the log, not a second store).
- ``HarnessConfig`` / ``LLMConfig`` (the sub-agent builds its own model via ``build_agent``).
- ``SkillPermissions`` as a field — the manifest's grants are applied when the tool
  closure builds ``blackboard``, so a skill sees an already-permitted view rather than a
  policy object it could consult and ignore.

Skill entrypoints return their model-visible value directly; the registry stringifies it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic_ai import RunContext

    from ..blackboard.permissions import SkillBlackboard, SkillPermissions
    from ..deps import Deps
    from ..events import EventBus, SessionState
    from ..retrieval import RetrievalService
    from .registry import SkillRegistry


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
    retrieval: RetrievalService
    doc_retrieval: RetrievalService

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
            retrieval=deps.retrieval,
            doc_retrieval=deps.doc_retrieval,
        )


__all__ = ["SkillContext"]
