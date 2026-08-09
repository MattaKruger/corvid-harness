"""The :class:`SkillRegistry` — discover, resolve (name + alias), build Tools.

Feature 4, Phase 4a. Lives on :class:`deverino_v2.deps.Deps` (the single injection
seam). ``make_deps`` assembles it from two roots: a **system** skills dir (shipped in
the package) and a **project** skills dir (``<workspace>/deverino/skills/``). On a
``name`` collision, **first-wins** (system takes precedence); the collision is
recorded, not silently picked (Principle #3 + resolved Q2).

Alias resolution is driven by the frontmatter ``aliases:`` field (one alias table,
built at discovery). The old hardcoded ``_resolve_alias`` shadow table is gone —
Principle #3.

Discovery is async, deterministic, and idempotent: it globs ``*/SKILL.md`` under each
root, parses each via the single :func:`parse_skill_frontmatter`, and splits on
``type``:

- ``tool``/``skill`` → candidates for :meth:`build_tools` (gated by ``auto_invokable``)
- ``knowledge`` → kept in a separate map for on-demand serving (4d ``read_skill``)

No LLM runs here. The seam for an optional offline cached compile is the function the
registry never calls unless a caller opts in (Non-Goal, YAGNI until a skill needs it).
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic_ai import RunContext, Tool

from ..deps import Deps
from .context import SkillContext, SkillResult
from .manifest import SkillManifest, parse_skill_frontmatter

_log = logging.getLogger(__name__)


def _import_skill_module(module_name: str, skill_dir: Path):
    """Dynamically import a skill's ``skill.py`` from its directory.

    Each skill lives in its own dir (``<name>/SKILL.md`` + ``<name>/skill.py``); we import
    by file path so the skill need not be on ``sys.path``. The module is registered under a
    unique dotted name so two skills with the same ``skill.py`` filename don't collide.
    """
    path = skill_dir / f"{module_name}.py"
    if not path.is_file():
        raise FileNotFoundError(
        f"skill entrypoint module {module_name!r} not found at {path}"
    )
    spec = importlib.util.spec_from_file_location(f"deverino_skill_{skill_dir.name}_{module_name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not build a module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _maybe_await(value: Any) -> Any:
    """Await ``value`` if it's a coroutine; otherwise return it as-is."""
    import inspect

    if inspect.isawaitable(value):
        return await value
    return value


class SkillRegistry:
    """The registry of discovered skills, driving alias resolution + tool building.

    Construct with the discovery roots (system-first for first-wins precedence), then
    ``await discover()`` to populate. Callers (the capability in 4b) read via
    :meth:`resolve`, :meth:`build_tools`, and :meth:`catalog_text`.
    """

    def __init__(self, roots: Sequence[Path]) -> None:
        # Order matters: first root wins on name collision (system → project).
        self._roots: list[Path] = list(roots)
        # name → manifest, for tool/skill types (the callable registry).
        self._tools: dict[str, SkillManifest] = {}
        # name → manifest, for knowledge skills (served by read_skill in 4d).
        self._knowledge: dict[str, SkillManifest] = {}
        # alias → name, driven by frontmatter ``aliases:``. Resolves to the canonical name.
        self._aliases: dict[str, str] = {}

    # --- discovery -----------------------------------------------------------

    async def discover_async(self) -> None:
        """Async façade over :meth:`discover` (kept for callers that await).

        Discovery is currently synchronous file I/O (glob + read + parse); the async seam
        returns when a remote/Postgres skill source lands. Awaits nothing today.
        """
        self.discover()

    def discover(self) -> None:
        """Glob ``*/SKILL.md`` under each root, parse, dedupe (first-wins), split on type.

        Idempotent: re-running clears state first. Roots are processed in order so the
        first root (system) wins on a ``name`` collision with a later root (project).
        Collisions are logged, not silently picked.

        Sync today (fs I/O only); :meth:`discover_async` is the awaitable façade for the
        design doc's "async throughout" principle — it grows real await work once a
        remote skill source exists.
        """
        self._tools.clear()
        self._knowledge.clear()
        self._aliases.clear()

        for root in self._roots:
            if not root.is_dir():
                continue
            for skill_md in sorted(root.glob("*/SKILL.md")):
                text = skill_md.read_text()
                try:
                    manifest = parse_skill_frontmatter(text, source=skill_md)
                except ValueError as exc:
                    _log.warning("skipping %s: %s", skill_md, exc)
                    continue
                self._register(manifest)

    def _register(self, manifest: SkillManifest) -> None:
        """Insert a manifest, honoring first-wins on ``name`` collision.

        Knowledge skills go to ``_knowledge``; tool/skill types go to ``_tools``. Aliases
        are registered for both (4d: ``read_skill`` resolves a knowledge skill by
        frontmatter alias too — 4a's alias contract holds for knowledge), so ``resolve``
        works uniformly across the two maps.
        """
        if manifest.type == "knowledge":
            if manifest.name in self._knowledge or manifest.name in self._tools:
                _log.info(
                    "skill name collision (knowledge): %s already registered — keeping first",
                    manifest.name,
                )
                return
            self._knowledge[manifest.name] = manifest
            self._register_aliases(manifest)
            return

        if manifest.name in self._tools or manifest.name in self._knowledge:
            _log.info(
                "skill name collision: %s already registered — keeping first (from %s)",
                manifest.name,
                self._tools[manifest.name].source if manifest.name in self._tools else
                self._knowledge[manifest.name].source,
            )
            return
        self._tools[manifest.name] = manifest
        self._register_aliases(manifest)

    def _register_aliases(self, manifest: SkillManifest) -> None:
        """Register frontmatter ``aliases:`` → canonical name (first-wins on collision).

        An alias that collides with an existing alias, a tool/skill name, or a knowledge
        name is skipped (first-wins) — a later skill can't hijack a name or alias already
        bound. Applies to knowledge skills too so ``read_skill(alias)`` resolves (4d).
        """
        for alias in manifest.aliases:
            if (
                alias not in self._aliases
                and alias not in self._tools
                and alias not in self._knowledge
            ):
                self._aliases[alias] = manifest.name
            else:
                _log.info("alias collision: %s already bound — keeping first", alias)

    # --- read paths ---------------------------------------------------------

    def resolve(self, name: str) -> SkillManifest | None:
        """Resolve a skill by canonical name **or** frontmatter alias.

        Checks tool/skill skills, then knowledge skills, then the alias table. Returns
        ``None`` for an unknown name (the caller — the tool closure / ``read_skill`` —
        decides how to surface that).
        """
        if name in self._tools:
            return self._tools[name]
        if name in self._knowledge:
            return self._knowledge[name]
        canonical = self._aliases.get(name)
        if canonical is not None:
            return self._tools.get(canonical) or self._knowledge.get(canonical)
        return None

    def knowledge(self, name: str) -> SkillManifest | None:
        """Resolve a knowledge skill by name (or alias). Returns ``None`` if not knowledge."""
        manifest = self.resolve(name)
        if manifest is None or manifest.type != "knowledge":
            return None
        return manifest

    def build_tools(self) -> list[Tool[Deps]]:
        """Build a pydantic-ai :class:`Tool` per ``auto_invokable`` tool/skill manifest.

        Knowledge skills and ``auto_invokable: false`` skills produce no tool. Each tool
        is built with :meth:`Tool.from_schema` (frontmatter-driven: name, description,
        ``json_schema``, ``takes_ctx=True``). The executable closure (4c) dynamically
        imports ``skill.py`` and calls ``execute`` — see :meth:`_make_skill_tool`.
        """
        tools: list[Tool[Deps]] = []
        for manifest in self._tools.values():
            if not manifest.auto_invokable:
                continue
            tools.append(self._make_skill_tool(manifest))
        return tools

    def _make_skill_tool(self, manifest: SkillManifest) -> Tool[Deps]:
        """Build one ``Tool`` for a manifest, binding its name into the closure.

        The closure (4c) resolves the manifest, builds a :class:`SkillContext` from
        ``RunContext[Deps]``, dynamically imports ``skill.py`` from the manifest's dir,
        and calls ``execute(skill_ctx, arguments)``. The result is coerced to the
        model-visible text: a :class:`SkillResult` yields its ``content``; anything else
        is str-coerced. Skill calls flow through the same ``Hooks``/``ToolPolicy`` as any
        tool (no skill-specific control flow).
        """
        name = manifest.name

        async def _execute(ctx: RunContext[Deps], **arguments: Any) -> str:
            resolved = ctx.deps.skills.resolve(name)
            if resolved is None:
                # The catalog was built from the registry; a missing manifest means the
                # skill was removed after discovery — surface a failed-tool result.
                return f"[skill {name!r} is no longer registered]"
            from ..blackboard.permissions import SkillPermissions  # noqa: PLC0415

            perms = SkillPermissions.from_mapping(resolved.permissions or None)
            skill_ctx = SkillContext.from_run(
                ctx, skill_name=name, arguments=arguments, permissions=perms
            )
            module = _import_skill_module(resolved.entrypoint[0], resolved.source.parent)
            fn = getattr(module, resolved.entrypoint[1], None)
            if fn is None:
                return f"[skill {name!r} entrypoint {resolved.entrypoint!r} not found]"
            result = await _maybe_await(fn(skill_ctx, arguments))
            if isinstance(result, SkillResult):
                return result.content
            return str(result)

        return Tool.from_schema(
            function=_execute,
            name=manifest.name,
            description=manifest.description,
            json_schema=manifest.parameters,
            takes_ctx=True,
        )

    def catalog_text(self) -> str:
        """Compact catalog the base agent sees as the capability ``description``.

        Lists every skill (tool/skill + knowledge) — the model's only steering hint
        (resolved Q6: all). One line per skill: ``name: description``. Knowledge skills
        are listed separately with a pointer to ``read_skill`` (added in 4d).
        """
        lines: list[str] = []
        callables = [m for m in self._tools.values()]
        knowledge = [m for m in self._knowledge.values()]
        if callables:
            lines.append("Skills (call after `load_capability(\"skills\")`):")
            for m in callables:
                lines.append(f"- {m.name}: {m.description}")
        if knowledge:
            lines.append("Knowledge skills (call `read_skill(name)` to load):")
            for m in knowledge:
                lines.append(f"- {m.name}: {m.description}")
        return "\n".join(lines)

    def is_empty(self) -> bool:
        """True if no skills (tool/skill or knowledge) were discovered."""
        return not self._tools and not self._knowledge


__all__ = ["SkillRegistry"]
