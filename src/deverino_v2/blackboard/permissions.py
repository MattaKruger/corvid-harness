"""Per-repo skill permissions + the permitted blackboard view.

Replaces the old harness's coarse single ``blackboard: read|read_write|none``
flag and the ``__getattr__`` + ``_WRITE_METHODS`` proxy. Permissions are
per-repo, parsed from the manifest's ``permissions:`` mapping:

.. code-block:: yaml

    permissions:
      memory: read_write
      agent_memory: read
      state: read
      docs: read

A skill receives a :class:`SkillBlackboard` built from the :class:`Blackboard`
facade + the skill's :class:`SkillPermissions`: the ``Reader`` view, or the
``Reader``+``Writer`` view, or an attribute access that raises ``PermissionError``
on a denied repo. Safe-by-default: unknown/missing/invalid → ``none``.

There is no ``__getattr__`` magic. A denied repo's view raises ``PermissionError``
on first access; an allowed repo returns the concrete repo, whose own methods are
typed (so a new write method can't leak through a hardcoded set).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .facade import Blackboard

RepoPermission = Literal["none", "read", "read_write"]

_VALID: frozenset[RepoPermission] = frozenset({"none", "read", "read_write"})
# Repos a manifest may grant. ``docs``/``context_map`` are 2b/Feature 3 — accepted
# now so the parser does not reject a forward-looking manifest, but they resolve
# to ``none`` until the repos exist on the facade.
# ``agent_memory`` is the typed memory layer, a separate grant from ``memory`` (the
# session scratchpad) because they are separate projections with separate lifecycles.
# See docs/20260815-mindmemos-memory-layer-spec.md §4.4.1.
_KNOWN_REPOS: frozenset[str] = frozenset(
    {"memory", "agent_memory", "state", "docs", "context_map"}
)


@dataclass(frozen=True, slots=True)
class SkillPermissions:
    """Per-repo read/write grants parsed from a ``SKILL.md`` frontmatter.

    Unknown repos or invalid values fall back to ``none`` (safe-by-default), the
    same posture as the old :class:`SkillPermissions.from_yaml`.
    """

    memory: RepoPermission = "none"
    agent_memory: RepoPermission = "none"
    state: RepoPermission = "none"
    docs: RepoPermission = "none"
    context_map: RepoPermission = "none"

    @classmethod
    def from_mapping(cls, raw: dict[str, str] | None) -> SkillPermissions:
        """Parse the manifest ``permissions`` mapping (per-repo)."""
        if not isinstance(raw, dict):
            return cls()
        grants: dict[str, RepoPermission] = {}
        for key, value in raw.items():
            if key not in _KNOWN_REPOS:
                continue  # ignore unknown repos (e.g. the legacy `blackboard`/`workspace` keys)
            grants[key] = value if value in _VALID else "none"  # type: ignore[assignment]
        return cls(**grants)  # type: ignore[arg-type]

    def can_read(self, repo: str) -> bool:
        return getattr(self, repo, "none") in ("read", "read_write")

    def can_write(self, repo: str) -> bool:
        return getattr(self, repo, "none") == "read_write"


class SkillBlackboard:
    """The permitted blackboard view a :class:`SkillContext` carries.

    Built from the facade + permissions. ``ctx.blackboard.memory`` returns the
    real :class:`MemoryRepo` if read is granted, else raises ``PermissionError``.

    A read-only grant returns a ``replace()`` copy with the repo's ``_can_write``
    gate closed; the ``Writer`` methods raise on it. The copy shares the facade
    repo's mutable state dict by reference, so it stays a live read model — the
    repos on :class:`Blackboard` are singletons shared by every skill, so the gate
    cannot be set on them in place.
    """

    def __init__(self, blackboard: Blackboard, permissions: SkillPermissions) -> None:
        self._bb = blackboard
        self._perms = permissions

    @property
    def permissions(self) -> SkillPermissions:
        return self._perms

    def _view(self, repo: str, attr: str):
        if not self._perms.can_read(repo):
            msg = f"skill has {repo}={getattr(self._perms, repo)!r} — cannot read blackboard repo '{repo}'"
            raise PermissionError(msg)
        view = getattr(self._bb, attr)
        return view if self._perms.can_write(repo) else replace(view, _can_write=False)

    @property
    def memory(self):
        return self._view("memory", "memory")

    @property
    def agent_memory(self):
        return self._view("agent_memory", "agent_memory")

    @property
    def paper_memory(self):
        # Gated by ``agent_memory``, not a key of its own: the service reads and writes the
        # same records in the same event stream, so a separate grant would let a manifest
        # claim a boundary that does not exist (paper-memory draft §10.6).
        return self._view("agent_memory", "paper_memory")

    @property
    def state(self):
        return self._view("state", "state")

__all__ = ["RepoPermission", "SkillBlackboard", "SkillPermissions"]
