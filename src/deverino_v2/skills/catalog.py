"""The load-time instructions for the ``SkillCatalog`` capability.

When the model calls ``load_capability("skills")``, the framework returns these
instructions alongside the catalog's owned tools (the skill tools). The instructions
teach the model the *calling convention* shared by every skill — they are the
"how to use the catalog" text, not the per-skill descriptions (those live in the
capability ``description`` / the tool ``description``).

This collapses the old harness's 3-tier ``<available_skills>`` / ``skills_list`` /
``skill_view`` disclosure into one framework-managed ``load_capability`` + this one
instruction block (Principle #2: progressive disclosure = framework capability, not
hand-rolled tools).
"""

from __future__ import annotations

SKILL_USAGE_INSTRUCTIONS = """\
## Skills

You now have the skill tools listed in the catalog. Call a skill by its tool name with \
the JSON arguments from its schema.

- Skills are ordinary tools: their calls, results, and failures flow through the same \
envelope as `list_directory` or `read_file`.
- Do not repeat a skill call with identical arguments within a run — the harness refuses \
duplicates. Adapt your approach instead.
- Knowledge skills are NOT tools. To read a knowledge skill's body, call `read_skill(name)` \
  with the skill's name from the catalog.
- `delegate_task` takes a `persona` name. The catalog description lists the available \
  personas with their `when_to_use` — pick the matching name from there. Call \
  `list_personas` (now that the capability is loaded) only to refresh the list. An unknown \
  name falls back to a generic default, so delegation still works even with no match.
"""


__all__ = ["SKILL_USAGE_INSTRUCTIONS"]
