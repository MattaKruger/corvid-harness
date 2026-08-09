"""The one frontmatter parser + the :class:`SkillManifest` shape.

Feature 4, Phase 4a. The old harness had three near-identical YAML-frontmatter
parsers and a disconnected hardcoded alias table. This module replaces them with a
single :func:`parse_skill_frontmatter` and a single manifest dataclass. The registry
(:mod:`deverino_v2.skills.registry`) drives alias resolution off the ``aliases:`` field
declared here — no shadow table.

Schema (``docs/20260809-feature-4-skill-registry.md``):

| Field | Required | Default | Notes |
|---|---|---|---|
| ``name`` | yes | — | the tool name; unique across both roots |
| ``description`` | yes | — | tool description + catalog entry |
| ``type`` | no | ``"skill"`` | ``tool``/``skill`` → Tool; ``knowledge`` → never a tool |
| ``version`` | no | ``""`` | |
| ``auto_invokable`` | no | ``True`` | gates Tool registration (``false`` opts out) |
| ``parameters`` | no | ``{type: object, properties: {}}`` | JSON Schema for the tool |
| ``entrypoint`` | no | ``{module: "skill", function: "execute"}`` | points to ``skill.py`` |
| ``aliases`` | no | ``[]`` | load-bearing — alternate names that resolve to this skill |
| ``permissions`` | no | ``{}`` | parsed, unenforced until Feature 2 |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

_SkillType = Literal["tool", "skill", "knowledge"]

_DEFAULT_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}
_DEFAULT_ENTRYPOINT: tuple[str, str] = ("skill", "execute")


def _empty_parameters() -> dict[str, Any]:
    return {"type": "object", "properties": {}}


@dataclass(frozen=True, slots=True, kw_only=True)
class SkillManifest:
    """A parsed ``SKILL.md`` — the deterministic registry record.

    Carries everything the registry, the tool builder, and the (4d) ``read_skill``
    knowledge-serving path need. The ``source`` path anchors dynamic import (the
    ``skill.py`` lives next to ``SKILL.md``) and error messages; ``body`` is the
    raw markdown body served verbatim for ``knowledge`` skills.

    ``kw_only=True`` lets ``source`` (required) follow fields with defaults without
    forcing the parser to pass empty containers positionally.
    """

    name: str
    description: str
    source: Path
    type: _SkillType = "skill"
    version: str = ""
    auto_invokable: bool = True
    parameters: dict[str, Any] = field(default_factory=_empty_parameters)
    entrypoint: tuple[str, str] = _DEFAULT_ENTRYPOINT
    aliases: list[str] = field(default_factory=list)
    permissions: dict[str, str] = field(default_factory=dict)
    body: str = ""


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a ``SKILL.md`` into ``(frontmatter, body)``.

    The frontmatter is the first YAML document delimited by ``---`` fences. Raises
    ``ValueError`` if the fences are absent or not terminated.
    """
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        raise ValueError(
            "SKILL.md has no frontmatter: expected a leading `---` fence delimiting YAML"
        )
    lines = stripped.splitlines()
    # line 0 is the opening "---"; find the closing fence.
    close_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            close_idx = i
            break
    if close_idx is None:
        raise ValueError(
            "SKILL.md frontmatter is not terminated: expected a closing `---` fence"
        )
    yaml_text = "\n".join(lines[1:close_idx])
    body = "\n".join(lines[close_idx + 1 :]).strip("\n")
    data = yaml.safe_load(yaml_text) if yaml_text.strip() else {}
    if not isinstance(data, dict):
        raise ValueError(
            f"SKILL.md frontmatter must be a YAML mapping, got {type(data).__name__}"
        )
    return data, body


def _coerce_entrypoint(raw: Any) -> tuple[str, str]:
    if raw is None:
        return _DEFAULT_ENTRYPOINT
    if isinstance(raw, dict):
        return (str(raw.get("module", "skill")), str(raw.get("function", "execute")))
    raise ValueError("entrypoint must be a mapping {module, function}")


def parse_skill_frontmatter(text: str, *, source: Path) -> SkillManifest:
    """Parse a ``SKILL.md`` document into a :class:`SkillManifest`.

    The ``source`` path is carried on the manifest (anchoring dynamic import + errors);
    it is not read here — the caller supplies the text. Raises ``ValueError`` for a
    missing ``name`` or ``description`` (the two required fields) or a malformed doc.
    """
    fm, body = _split_frontmatter(text)

    name = fm.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"SKILL.md {source}: required field `name` is missing or not a string")

    description = fm.get("description")
    if not isinstance(description, str) or not description:
        raise ValueError(
            f"SKILL.md {source}: required field `description` is missing or not a string"
        )

    raw_type = fm.get("type", "skill")
    if raw_type not in ("tool", "skill", "knowledge"):
        raise ValueError(
            f"SKILL.md {source}: `type` must be one of tool|skill|knowledge, got {raw_type!r}"
        )
    skill_type: _SkillType = raw_type  # type: ignore[assignment]

    version = str(fm.get("version", ""))

    auto_raw = fm.get("auto_invokable", True)
    if not isinstance(auto_raw, bool):
        raise ValueError(
            f"SKILL.md {source}: `auto_invokable` must be a bool, got {type(auto_raw).__name__}"
        )

    parameters = fm.get("parameters", _DEFAULT_PARAMETERS)
    if not isinstance(parameters, dict):
        raise ValueError(
            f"SKILL.md {source}: `parameters` must be a JSON Schema mapping, "
            f"got {type(parameters).__name__}"
        )

    entrypoint = _coerce_entrypoint(fm.get("entrypoint"))

    aliases_raw = fm.get("aliases", [])
    if not isinstance(aliases_raw, list):
        raise ValueError(
            f"SKILL.md {source}: `aliases` must be a list, got {type(aliases_raw).__name__}"
        )
    aliases = [str(a) for a in aliases_raw]

    permissions_raw = fm.get("permissions", {})
    if not isinstance(permissions_raw, dict):
        raise ValueError(
            f"SKILL.md {source}: `permissions` must be a mapping, "
            f"got {type(permissions_raw).__name__}"
        )
    permissions = {str(k): str(v) for k, v in permissions_raw.items()}

    return SkillManifest(
        name=name,
        description=description,
        type=skill_type,
        version=version,
        auto_invokable=auto_raw,
        parameters=dict(parameters),
        entrypoint=entrypoint,
        aliases=aliases,
        permissions=permissions,
        source=source,
        body=body,
    )


__all__ = ["SkillManifest", "parse_skill_frontmatter"]
