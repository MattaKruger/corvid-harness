"""Policy and runtime state for delegated-agent execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, Field


class CapabilityProfile(StrEnum):
    """The closed capability profiles available to delegated runs."""

    context_only = "context_only"
    repo_read = "repo_read"


_PROFILE_RANK = {
    CapabilityProfile.context_only: 0,
    CapabilityProfile.repo_read: 1,
}


class PolicyDenied(PermissionError):
    """Raised when a delegation request exceeds its effective policy."""


class DelegationRequest(BaseModel):
    """The user-facing inputs for one delegated task."""

    persona: str
    objective: str
    context: str = ""
    access: CapabilityProfile | None = None


@dataclass(frozen=True, slots=True)
class DelegationPolicy:
    """The policy inputs that constrain one delegated task."""

    persona_maximum: CapabilityProfile
    persona_requested_profile: CapabilityProfile | None
    runtime_ceiling: CapabilityProfile


@dataclass(frozen=True, slots=True)
class DelegatedRunLimits:
    """Framework limits applied to a delegated-agent run."""

    max_model_requests: int
    max_tool_calls: int
    timeout_seconds: float
    tool_timeout_seconds: float
    max_output_tokens: int
    max_serialized_output_chars: int


@dataclass(slots=True)
class DelegatedToolPolicy:
    """Runtime-owned state used to enforce delegated tool access."""

    workspace_root: Path
    effective_profile: CapabilityProfile
    denied_patterns: tuple[str, ...]
    max_traversal_entries: int = 10_000
    max_traversal_bytes: int = 10 * 1024 * 1024
    tool_call_count: int = 0


@dataclass(frozen=True, slots=True)
class DelegatedDeps:
    """Dependencies exposed to a delegated agent."""

    workspace_root: Path | None
    run_id: str
    parent_run_id: str
    tool_policy: DelegatedToolPolicy


class DelegatedTaskOutput(BaseModel):
    """Structured result returned by a delegated agent."""

    status: Literal["completed", "failed", "blocked"] = "completed"
    summary: str
    artifacts: dict[str, Any] = Field(default_factory=dict)


_DEFAULT_PERSONA_MAXIMUMS: Mapping[str, CapabilityProfile] = {}


def policy_for_persona(
    name: str, persona_requested_profile: CapabilityProfile | None
) -> DelegationPolicy:
    """Return the initial policy for a named delegation persona."""
    return DelegationPolicy(
        persona_maximum=_DEFAULT_PERSONA_MAXIMUMS.get(name, CapabilityProfile.context_only),
        persona_requested_profile=persona_requested_profile,
        runtime_ceiling=CapabilityProfile.repo_read,
    )


def resolve_effective_profile(
    request: DelegationRequest, policy: DelegationPolicy
) -> CapabilityProfile:
    """Intersect policy constraints and reject attempts to exceed them."""
    permitted = min(
        policy.persona_maximum,
        policy.runtime_ceiling,
        key=_PROFILE_RANK.__getitem__,
    )
    for requested in (policy.persona_requested_profile, request.access):
        if requested is None:
            continue
        if _PROFILE_RANK[requested] > _PROFILE_RANK[permitted]:
            raise PolicyDenied(
                f"requested profile {requested.value!r} exceeds {permitted.value!r}"
            )
        permitted = requested
    return permitted


def limits_for_profile(
    profile: CapabilityProfile, requested_max_tool_calls: int | None
) -> DelegatedRunLimits:
    """Return the fixed run limits for a profile and optional tool budget."""
    if profile is not CapabilityProfile.context_only and profile is not CapabilityProfile.repo_read:
        raise PolicyDenied(f"unsupported capability profile {profile!r}")
    if requested_max_tool_calls is not None and requested_max_tool_calls <= 0:
        msg = "requested_max_tool_calls must be positive"
        raise ValueError(msg)

    if profile is CapabilityProfile.context_only:
        return DelegatedRunLimits(
            max_model_requests=10,
            max_tool_calls=0,
            timeout_seconds=120.0,
            tool_timeout_seconds=15.0,
            max_output_tokens=2_000,
            max_serialized_output_chars=20_000,
        )

    max_tool_calls = (
        12 if requested_max_tool_calls is None else min(requested_max_tool_calls, 12)
    )
    return DelegatedRunLimits(
        max_model_requests=20,
        max_tool_calls=max_tool_calls,
        timeout_seconds=120.0,
        tool_timeout_seconds=15.0,
        max_output_tokens=4_000,
        max_serialized_output_chars=20_000,
    )


__all__ = [
    "CapabilityProfile",
    "DelegatedDeps",
    "DelegatedRunLimits",
    "DelegatedTaskOutput",
    "DelegatedToolPolicy",
    "DelegationPolicy",
    "DelegationRequest",
    "PolicyDenied",
    "limits_for_profile",
    "policy_for_persona",
    "resolve_effective_profile",
]
