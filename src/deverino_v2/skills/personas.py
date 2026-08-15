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

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from yaml import YAMLError

from .delegation import CapabilityProfile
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
    body: str = ""
    persona_requested_profile: CapabilityProfile | None = None
    max_tool_calls: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedPersona:
    """One persona body and its validated delegation narrowing request."""

    body: str
    persona_requested_profile: CapabilityProfile | None
    max_tool_calls: int | None


def _workspace_dir(workspace: Path) -> Path:
    return workspace / "deverino" / "personas"


def _roots(workspace: Path) -> list[Path]:
    """Persona discovery roots, workspace first (override precedence)."""
    return [_workspace_dir(workspace), _BUNDLED_DIR]


def _delegation_metadata(
    frontmatter: Mapping[str, object], source: Path
) -> tuple[CapabilityProfile | None, int | None]:
    """Validate the optional metadata that can only narrow delegated authority."""
    profile: CapabilityProfile | None = None
    if "capability_profile" in frontmatter:
        raw_profile = frontmatter["capability_profile"]
        if not isinstance(raw_profile, str):
            raise ValueError(
                f"persona {source}: capability_profile must be a capability profile string"
            )
        try:
            profile = CapabilityProfile(raw_profile)
        except ValueError as exc:
            raise ValueError(
                f"persona {source}: capability_profile {raw_profile!r} is not supported"
            ) from exc

    max_tool_calls: int | None = None
    if "max_tool_calls" in frontmatter:
        raw_max_tool_calls = frontmatter["max_tool_calls"]
        if (
            isinstance(raw_max_tool_calls, bool)
            or not isinstance(raw_max_tool_calls, int)
            or raw_max_tool_calls <= 0
        ):
            raise ValueError(
                f"persona {source}: max_tool_calls must be a positive integer"
            )
        max_tool_calls = raw_max_tool_calls

    return profile, max_tool_calls


def _resolved_from_text(text: str, source: Path) -> ResolvedPersona:
    """Parse one persona while preserving only genuine plain-text compatibility."""
    try:
        frontmatter, body = _split_frontmatter(text)
    except (ValueError, YAMLError) as error:
        if text.lstrip().startswith("---"):
            raise ValueError(f"persona {source}: invalid frontmatter") from error
        return ResolvedPersona(
            body=text.strip(), persona_requested_profile=None, max_tool_calls=None
        )
    profile, max_tool_calls = _delegation_metadata(frontmatter, source)
    return ResolvedPersona(
        body=body,
        persona_requested_profile=profile,
        max_tool_calls=max_tool_calls,
    )


def _parse(text: str, source: Path) -> PersonaManifest | None:
    """Parse a persona file when it has listing metadata.

    Frontmatter-less personas remain delegation-only, while malformed delegation metadata
    is rejected consistently by discovery and single-person resolution.
    """
    try:
        frontmatter, body = _split_frontmatter(text)
    except (ValueError, YAMLError):
        return None
    profile, max_tool_calls = _delegation_metadata(frontmatter, source)
    name = frontmatter.get("name")
    description = frontmatter.get("description")
    when_to_use = frontmatter.get("when_to_use")
    if not (
        isinstance(name, str)
        and isinstance(description, str)
        and isinstance(when_to_use, str)
    ):
        return None
    return PersonaManifest(
        name=name,
        description=description,
        when_to_use=when_to_use,
        source=source,
        body=body,
        persona_requested_profile=profile,
        max_tool_calls=max_tool_calls,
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


def resolve_persona(workspace: Path, name: str) -> ResolvedPersona | None:
    """Resolve one workspace-or-bundled persona and validate delegation metadata."""
    normalized = name.removesuffix(".md")
    for root in _roots(workspace):
        candidate = root / f"{normalized}.md"
        if candidate.is_file():
            return _resolved_from_text(candidate.read_text(encoding="utf-8"), candidate)
    return None


def persona_body(workspace: Path, name: str) -> str | None:
    """Resolve a persona body while preserving the established caller contract."""
    resolved = resolve_persona(workspace, name)
    return resolved.body if resolved is not None else None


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


__all__ = [
    "PersonaManifest",
    "ResolvedPersona",
    "discover_personas",
    "persona_body",
    "persona_catalog_text",
    "resolve_persona",
]
