"""Policy-bounded delegation built on the harness sub-agent capability.

Replaces the bespoke runtime in ``skills/delegation.py`` and the hand-rolled repository
sandbox in ``skills/delegated_repo.py``: ``pydantic_ai_harness.subagents`` already ships a
``delegate_task`` tool with per-delegate budgets, a cache-stable roster listing, shared usage
accounting, and soft-failure steering. Only the read-only profile and the persona loader are
domain-specific.

See docs/20260822-delegation-on-harness-subagents.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic_ai.toolsets import AbstractToolset, FilteredToolset
from pydantic_ai_harness.filesystem import FileSystem

if TYPE_CHECKING:
    from pathlib import Path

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


__all__ = ["read_only_repo"]
