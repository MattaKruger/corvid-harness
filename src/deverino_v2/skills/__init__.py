"""Feature 4 — Skill Registry → Tool.

One clean registry → ``Tool`` mapper, written natively on pydantic-ai. Discovers
``SKILL.md`` files (system + project roots), parses **one** frontmatter schema, and
builds pydantic-ai ``Tool``s — no LLM compiler, no ``SkillBundle``.

Phase 4a: parser (:func:`parse_skill_frontmatter`), manifest
(:class:`SkillManifest`), and registry (:class:`SkillRegistry`) with
``discover``/``resolve``/``build_tools``/``catalog_text``.
Phase 4b: :func:`SkillCatalog` capability (progressive disclosure via ``load_capability``)
wired into :func:`build_agent` + :class:`Deps` (``skills`` field).
Phase 4c: :class:`SkillContext` adapter + the real dynamic-import execution seam
(:meth:`SkillRegistry.build_tools` tool closures import ``skill.py`` and call ``execute``).

Phases (from ``docs/20260809-feature-4-skill-registry.md``):
- 4a — parser + registry + manifest (landed)
- 4b — capability + disclosure (landed)
- 4c — execution seam (landed: ``SkillContext``, dynamic import, the real tool closure)
- 4d — knowledge serving (``read_skill``) + polish
"""

from __future__ import annotations

from .catalog import SKILL_USAGE_INSTRUCTIONS
from .capability import SkillCatalog, list_personas, read_skill
from .context import SkillContext, SkillResult
from .manifest import SkillManifest, parse_skill_frontmatter
from .personas import PersonaManifest, persona_catalog_text
from .registry import SkillRegistry

__all__ = [
    "PersonaManifest",
    "SKILL_USAGE_INSTRUCTIONS",
    "SkillCatalog",
    "SkillContext",
    "SkillManifest",
    "SkillRegistry",
    "SkillResult",
    "list_personas",
    "parse_skill_frontmatter",
    "persona_catalog_text",
    "read_skill",
]
