"""Persona discovery + the ``list_personas`` resolver.

Personas are markdown files (YAML frontmatter + body) consumed by the
``delegate_task`` skill: the body is the sub-agent's system prompt, the frontmatter
makes a persona *listable* so the model can pick one. Two roots, mirrors of the skill
roots in :mod:`deverino_v2.deps`:

- **workspace**: ``<workspace>/deverino/personas/<name>.md`` (overrides)
- **bundled**: ``skills/system_skills/delegate_task/personas/<name>.md`` (shipped defaults)

On a name collision, **workspace first-wins** (an override replaces a bundled default),
matching the skills registry's system-first/project precedence direction at the
*caller's* resolution seam. A file without frontmatter is still usable by
``delegate_task`` verbatim but is **not listable** (listing needs ``name``/
``description``/``when_to_use`` to steer the model).

This module is the one place that knows the persona roots + the frontmatter splitter
(:func:`deverino_v2.skills.manifest._split_frontmatter` — one parser, not a second), so
``delegate_task._load_persona`` and ``list_personas`` agree on precedence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .manifest import _split_frontmatter

# Bundled personas ship next to the delegate_task skill.
_BUNDLED_DIR = Path(__file__).parent / "system_skills" / "delegate_task" / "personas"


@dataclass(frozen=True, slots=True, kw_only=True)
class PersonaManifest:
    """A parsed persona file — the listable record (the body is the system prompt).

    ``source`` anchors errors; ``body`` is the markdown after the frontmatter, used
    verbatim as the sub-agent's system prompt by ``delegate_task``.
    """

    name: str
    description: str
    when_to_use: str
    source: Path
    version: str = ""
    body: str = ""


def _workspace_dir(workspace: Path) -> Path:
    return workspace / "deverino" / "personas"


def _roots(workspace: Path) -> list[Path]:
    """Persona discovery roots, workspace first (override precedence)."""
    return [_workspace_dir(workspace), _BUNDLED_DIR]


def _parse(text: str, source: Path) -> PersonaManifest | None:
    """Parse a persona file. Returns ``None`` if it has no frontmatter or is missing a
    required field (``name``/``description``/``when_to_use``) — such a file is not
    listable, though ``delegate_task`` may still use it verbatim.
    """
    try:
        fm, body = _split_frontmatter(text)
    except ValueError:
        return None
    name = fm.get("name")
    description = fm.get("description")
    when_to_use = fm.get("when_to_use")
    if not (isinstance(name, str) and isinstance(description, str) and isinstance(when_to_use, str)):
        return None
    return PersonaManifest(
        name=name,
        description=description,
        when_to_use=when_to_use,
        source=source,
        version=str(fm.get("version", "")),
        body=body,
    )


def discover_personas(workspace: Path) -> dict[str, PersonaManifest]:
    """Discover personas from the workspace + bundled roots (workspace first-wins).

    Returns ``name → PersonaManifest``. A workspace persona shadows a bundled one of the
    same name — the listing shows what ``delegate_task`` will actually use.
    """
    out: dict[str, PersonaManifest] = {}
    for root in _roots(workspace):
        if not root.is_dir():
            continue
        for md in sorted(root.glob("*.md")):
            manifest = _parse(md.read_text(encoding="utf-8"), source=md)
            if manifest is None:
                continue
            if manifest.name in out:
                continue  # first-wins: an earlier root (workspace) already bound this name
            out[manifest.name] = manifest
    return out


def persona_body(workspace: Path, name: str) -> str | None:
    """Resolve a single persona's system-prompt body by name (workspace → bundled).

    Returns ``None`` if no file matches — the caller (``delegate_task``) applies its
    inline fallback. Frontmatter is stripped; a frontmatter-less file is used verbatim.
    """
    normalized = name.removesuffix(".md")
    for root in _roots(workspace):
        candidate = root / f"{normalized}.md"
        if candidate.is_file():
            return _body_from_text(candidate.read_text(encoding="utf-8"))
    return None


def _body_from_text(text: str) -> str:
    """Strip frontmatter, returning the body; a frontmatter-less file is used verbatim."""
    try:
        _fm, body = _split_frontmatter(text)
    except ValueError:
        return text.strip()
    return body


def persona_catalog_text(workspace: Path) -> str:
    """The compact persona listing the model sees from ``list_personas``.

    One line per persona: ``name: description — use when: when_to_use``. Empty when no
    personas are discoverable (the caller surfaces a hint, not an error).
    """
    personas = discover_personas(workspace)
    if not personas:
        return (
            "No personas are available. `delegate_task` will fall back to a generic "
            "default persona; pass any name and the sub-agent will still run."
        )
    lines = ["Personas (for delegate_task's `persona` argument):"]
    for manifest in personas.values():
        lines.append(f"- {manifest.name}: {manifest.description} — use when: {manifest.when_to_use}")
    return "\n".join(lines)


__all__ = ["PersonaManifest", "discover_personas", "persona_body", "persona_catalog_text"]
