"""Policy-bounded delegation built on the harness sub-agent capability.

Replaces the bespoke runtime in ``skills/delegation.py`` and the hand-rolled repository
sandbox in ``skills/delegated_repo.py``: ``pydantic_ai_harness.subagents`` already ships a
``delegate_task`` tool with per-delegate budgets, a cache-stable roster listing, shared usage
accounting, and soft-failure steering. Only the read-only profile and the persona loader are
domain-specific.

See docs/20260822-delegation-on-harness-subagents.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.toolsets import AbstractToolset, FilteredToolset
from pydantic_ai_harness.filesystem import FileSystem
from pydantic_ai_harness.subagents import SubAgent, SubAgents

from .deps import Deps

# The read half of ``FileSystemToolset``. The write tools are filtered out rather than left to
# ``protected_patterns``, which is consulted only under ``write=True``
# (``filesystem/_toolset.py:157``) and so would not stop a delegate reading a secret.
_READ_TOOLS = frozenset({"read_file", "list_directory", "search_files", "find_files", "file_info"})

# ``protected_patterns`` leaves these readable. ``denied_patterns`` is the only list consulted
# on a read, so the paths a delegate must never see belong here.
_DENIED = (".git/*", ".env", ".env.*", "*.pem", "*.key", "**/secrets*")


def read_only_repo(workspace: Path) -> AbstractToolset[object]:
    """The one bounded profile a delegate may hold: read-only, workspace-scoped.

    Typed on ``object`` because delegated children are built with ``deps_type=object``, which
    is what makes them deps-blind even though ``SubAgents`` forwards the parent's ``Deps``.
    """
    toolset = FileSystem(root_dir=workspace, denied_patterns=list(_DENIED)).get_toolset()
    return FilteredToolset(toolset, lambda _ctx, tool_def: tool_def.name in _READ_TOOLS)


class DelegatedTaskOutput(BaseModel):
    """Structured result returned by a delegated agent.

    Kept as the child's ``output_type`` rather than dropped for a plain string: every persona
    body already documents this contract, and a disk-loaded agent cannot carry one, which is
    why the roster is built explicitly instead of through ``agent_folders``.
    """

    status: Literal["completed", "failed", "blocked"] = "completed"
    summary: str
    artifacts: dict[str, Any] = Field(default_factory=dict)


_MAX_OUTPUT_CHARS = 20_000
_BUNDLED_PERSONAS = Path(__file__).parent / "personas"


def _bound_output(output: DelegatedTaskOutput) -> DelegatedTaskOutput:
    """Keep one delegation from dominating the parent's context window."""
    if len(output.model_dump_json()) > _MAX_OUTPUT_CHARS:
        raise ModelRetry("delegated output exceeds the serialized-output limit")
    return output


def _parse_persona(text: str) -> tuple[str, str, tuple[str, ...], str]:
    """Read ``name``, ``description``, ``tools``, and the body from a persona file.

    The harness ships an equivalent reader, but it lives in a private module and returns a
    shape tied to the disk loader this module deliberately does not use.
    """
    name = description = ""
    tools: tuple[str, ...] = ()
    body = text
    if text.startswith("---"):
        _, frontmatter, body = text.split("---", 2)
        for line in frontmatter.strip().splitlines():
            key, _, value = line.partition(":")
            match key.strip():
                case "name":
                    name = value.strip()
                case "description":
                    description = value.strip()
                case "tools":
                    tools = tuple(part.strip() for part in value.split(",") if part.strip())
    return name, description, tools, body.strip()


def _personas(workspace: Path) -> list[SubAgent[Deps]]:
    """Build one delegate per persona, workspace definitions shadowing the bundled ones."""
    roster: dict[str, SubAgent[Deps]] = {}
    for root in (workspace / "corvid-harness" / "personas", _BUNDLED_PERSONAS):
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.md")):
            name, description, tools, body = _parse_persona(path.read_text(encoding="utf-8"))
            name = name or path.stem
            if name in roster:
                continue
            child: Agent[object, DelegatedTaskOutput] = Agent(
                None,
                deps_type=object,
                name=name,
                description=description,
                instructions=body,
                output_type=DelegatedTaskOutput,
                toolsets=[read_only_repo(workspace)] if "repo_read" in tools else [],
                retries={"tools": 0, "output": 1},
            )
            child.output_validator(_bound_output)
            roster[name] = SubAgent(child, timeout_seconds=120.0, max_calls=3)
    return list(roster.values())


def delegation_capability(workspace: Path) -> SubAgents[Deps]:
    """The ``delegate_task`` capability, with one delegate per discovered persona."""
    return SubAgents(
        agents=_personas(workspace),
        # Explicit roster only. The ``'agents'`` convention default resolves to
        # ``<root>/.claude/agents/`` when ``.agents/`` is absent, which would enlist this
        # repo's Claude Code sub-agents as corvid-harness delegates.
        agent_folders=None,
        # No per-delegate ``usage_limits``: setting one makes the child's accounting isolated
        # (``subagents/_toolset.py:311``), dropping delegated spend out of the session ceiling.
        # Containment is ``timeout_seconds`` and ``max_calls``, which are independent of it.
        inherit_tools=False,
        forward_usage=True,
    )


__all__ = ["DelegatedTaskOutput", "delegation_capability", "read_only_repo"]
