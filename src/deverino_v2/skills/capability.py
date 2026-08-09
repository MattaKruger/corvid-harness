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
from .personas import persona_catalog_text
from .registry import SkillRegistry


def _catalog_description(ctx: RunContext[Deps]) -> str:
    """The compact catalog the base agent sees (resolved Q6: lists every skill).

    Appends the persona catalog so the model can pick a persona for ``delegate_task``
    *before* loading the capability — it sees names + ``when_to_use`` up front and calls
    ``list_personas`` (once loaded) only for a refresher. The persona listing is sourced
    from the same shared resolver as ``delegate_task`` (:func:`.personas.persona_catalog_text`),
    so what the catalog advertises is what delegation will use.
    """
    skills_catalog = ctx.deps.skills.catalog_text()
    personas = persona_catalog_text(ctx.deps.workspace)
    # ``persona_catalog_text`` returns a short "no personas" hint when empty; that's noise
    # in the base description when no personas exist, so suppress it and show skills only.
    if personas.startswith("Personas ("):
        return f"{skills_catalog}\n\n{personas}"
    return skills_catalog


async def read_skill(ctx: RunContext[Deps], name: str) -> str:
    """Return the markdown body of a knowledge skill by name (or alias).

    Knowledge skills are not callable tools; call this to load their full content.
    """
    manifest = ctx.deps.skills.knowledge(name)
    if manifest is None:
        return f"unknown knowledge skill: {name}"
    return manifest.body


def _read_skill_tool() -> Tool[Deps]:
    """Build the ``read_skill`` tool (hand-written, typed-arg → ``Tool(fn)``).

    Unlike the frontmatter-driven skill tools (which use ``Tool.from_schema`` with a
    JSON Schema from the manifest), ``read_skill`` is hand-written with a typed
    ``name: str`` annotation, so ``Tool(read_skill)`` infers the schema. Kept as a
    named factory so the capability assembly reads clearly and the tool function has a
    stable home (it is module-level — no per-instance state, only ``ctx.deps.skills``).
    """
    return Tool(read_skill)


async def list_personas(ctx: RunContext[Deps]) -> str:
    """List personas available for delegate_task's `persona` argument.

    Each entry is `name: description — use when: when_to_use`. Call this before
    `delegate_task` to pick the right persona; an unknown name falls back to a generic
    default, so delegation still works even with no match.
    """
    return persona_catalog_text(ctx.deps.workspace)


def _list_personas_tool() -> Tool[Deps]:
    """Build the ``list_personas`` tool (hand-written, no-arg → ``Tool(fn)``).

    Mirrors ``read_skill``: rides the ``SkillCatalog`` tools list (resolved Q5:
    owned-by-catalog), not a separate eager tool or its own capability. Reads the
    workspace at call time via the shared resolver in :mod:`.personas`, so it lists what
    ``delegate_task`` will actually use (workspace overrides included).
    """
    return Tool(list_personas)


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
        tools=[*registry.build_tools(), _read_skill_tool(), _list_personas_tool()],
    )


__all__ = ["SkillCatalog", "read_skill", "list_personas"]
