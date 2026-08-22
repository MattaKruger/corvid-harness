"""The ``SkillCatalog`` capability — one deferred bundle owning all skill tools.

Feature 4, Phase 4b. Progressive disclosure (Principle #2): the base agent sees a
compact catalog (the capability ``description`` = :meth:`SkillRegistry.catalog_text`)
plus the framework-managed ``load_capability`` tool; the skill tool schemas are
hidden until the model calls ``load_capability("skills")``. This collapses the old
harness's 3-tier ``<available_skills>`` / ``skills_list`` / ``skill_view`` disclosure
into one framework capability.

Implementation note: the design doc drafted a custom ``AbstractCapability`` subclass
with ``get_tools``/``get_description``. The installed pydantic-ai API has no
``get_tools`` (it is ``get_toolset``), and the :class:`pydantic_ai.capabilities.Capability`
convenience helper already accepts a callable ``description`` (reads
``ctx.deps.skills.catalog_text()`` per run), static ``instructions`` (the shared
calling convention), and a ``tools`` list built once from the discovered manifests.
Our bundle is simple (description + instructions + function tools — no hooks, model
settings, native tools, or wrapper toolsets), so ``Capability`` is the idiomatic base
per the framework-skill guidance ("use ``AbstractCapability`` for model settings,
hooks, native tools, wrapper toolsets, or custom per-run logic"). ``read_skill``
(4d) joins the same ``tools`` list — still simple.
"""

from __future__ import annotations

from pydantic_ai import RunContext, Tool
from pydantic_ai.capabilities import Capability

from ..deps import Deps
from .catalog import SKILL_USAGE_INSTRUCTIONS
from .registry import SkillRegistry


def _catalog_description(ctx: RunContext[Deps]) -> str:
    """The compact catalog the base agent sees (resolved Q6: lists every skill).

    The persona listing used to ride along here so the model could pick one for
    ``delegate_task`` before loading the capability. Delegation now comes from the harness
    ``SubAgents`` capability, which renders its own roster as a static instruction, so a
    second listing here would be a rival source that can disagree with it.
    """
    return ctx.deps.skills.catalog_text()


async def read_skill(ctx: RunContext[Deps], name: str) -> str:
    """Return the markdown body of a knowledge skill by name (or alias).

    Knowledge skills are not callable tools; call this to load their full content.
    """
    manifest = ctx.deps.skills.knowledge(name)
    if manifest is None:
        return f"unknown knowledge skill: {name}"
    return manifest.body


def SkillCatalog(registry: SkillRegistry) -> Capability[Deps]:
    """Build the deferred ``skills`` capability from a discovered registry.

    ``id="skills"`` is explicit + stable (required for history-replay across REPL/TUI
    turns — ``LoadCapabilityCallPart``/``ReturnPart`` reconstruct loaded state).
    ``defer_loading=True`` hides the skill tool schemas until the model loads the
    capability; the catalog ``description`` steers the model to load it.

    ``read_skill`` (4d) rides the same ``tools`` list — it loads with the catalog
    (resolved Q5: owned-by-catalog), not as a separate eager tool or a second
    capability. A knowledge skill is never a callable tool; it is served on demand
    through ``read_skill`` alone.
    """
    return Capability[Deps](
        id="skills",
        description=_catalog_description,
        instructions=SKILL_USAGE_INSTRUCTIONS,
        defer_loading=True,
        tools=[*registry.build_tools(), Tool(read_skill)],
    )


__all__ = ["SkillCatalog", "read_skill"]
