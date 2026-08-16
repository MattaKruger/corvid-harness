"""Policy and runtime state for delegated-agent execution."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field
from pydantic_ai import Agent, CancellationToken, ModelRetry, RunContext, Tool
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits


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


# The trusted ceiling per persona. Empty from the day the profile was written, which made
# ``repo_read`` unreachable for every caller and left all of ``delegated_repo`` dead
# (docs/20260815-paper-to-implementation-workflow.md §7). Only the two personas whose stated
# job is reading code are here: ``researcher`` and ``summarizer`` bind themselves to the
# supplied context in their own bodies, and ``planner`` decomposes rather than investigates,
# so granting those three repository access would contradict the prompt they run under.
# A persona absent from this table falls back to ``context_only`` — the safe default, and
# the reason this is a grant table rather than a deny list.
_DEFAULT_PERSONA_MAXIMUMS: Mapping[str, CapabilityProfile] = {
    "code-reviewer": CapabilityProfile.repo_read,
    "diagnoser": CapabilityProfile.repo_read,
}


_log = logging.getLogger(__name__)
_DELEGATED_DENIED_PATTERNS = (
    ".git",
    ".git/**",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "**/secrets*",
)


def build_repo_read_tools() -> list[Tool[DelegatedDeps]]:
    """Load the isolated repository-read capability surface on demand."""
    from .delegated_repo import build_repo_read_tools as build_tools  # noqa: PLC0415

    return build_tools()


def _build_subagent_prompt(*, objective: str, context: str) -> str:
    context_section = context or "No additional context was provided."
    return (
        "Execute this delegated sub-task.\n\n"
        f"Objective:\n{objective}\n\n"
        f"Context:\n{context_section}\n\n"
        "Return a concise structured result with status, summary, and artifacts. "
        "Use artifacts for important findings, caveats, and suggested next steps."
    )


def _log_outcome(
    *,
    parent_run_id: str,
    child_run_id: str,
    persona: str,
    profile: CapabilityProfile | None,
    tool_names: tuple[str, ...] = (),
    tool_call_count: int = 0,
    model_request_count: int = 0,
    outcome: Literal["completed", "failed", "blocked"],
    elapsed_seconds: float,
) -> None:
    """Record only fixed, safe delegated-run metadata."""
    _log.info(
        "delegated agent finished",
        extra={
            "parent_run_id": parent_run_id,
            "child_run_id": child_run_id,
            "persona": persona,
            "profile": profile.value if profile is not None else "denied",
            "tool_name": ",".join(tool_names),
            "tool_call_count": tool_call_count,
            "model_request_count": model_request_count,
            "outcome": outcome,
            "elapsed_ms": round(elapsed_seconds * 1_000, 3),
        },
    )




def _limits_exceed_profile_maxima(
    limits: DelegatedRunLimits, profile: CapabilityProfile
) -> bool:
    """Return whether caller-supplied limits exceed the closed profile ceilings."""
    maximum = limits_for_profile(profile, None)
    return any(
        supplied > permitted
        for supplied, permitted in zip(
            (
                limits.max_model_requests,
                limits.max_tool_calls,
                limits.timeout_seconds,
                limits.tool_timeout_seconds,
                limits.max_output_tokens,
                limits.max_serialized_output_chars,
            ),
            (
                maximum.max_model_requests,
                maximum.max_tool_calls,
                maximum.timeout_seconds,
                maximum.tool_timeout_seconds,
                maximum.max_output_tokens,
                maximum.max_serialized_output_chars,
            ),
            strict=True,
        )
    )

async def run_delegated_agent(
    *,
    request: DelegationRequest,
    persona_template: str,
    model: Model,
    workspace: Path,
    parent_run_id: str,
    policy: DelegationPolicy,
    limits: DelegatedRunLimits,
    cancellation_token: CancellationToken | None = None,
) -> DelegatedTaskOutput:
    """Run one policy-bounded child agent with isolated dependencies."""
    started_at = time.perf_counter()
    child_run_id = str(uuid4())
    effective_profile: CapabilityProfile | None = None

    try:
        effective_profile = resolve_effective_profile(request, policy)
    except PolicyDenied:
        output = DelegatedTaskOutput(
            status="blocked", summary="Delegated task blocked by capability policy."
        )
        _log_outcome(
            parent_run_id=parent_run_id,
            child_run_id=child_run_id,
            persona=request.persona,
            profile=effective_profile,
            outcome=output.status,
            elapsed_seconds=time.perf_counter() - started_at,
        )
        return output

    if _limits_exceed_profile_maxima(limits, effective_profile):
        output = DelegatedTaskOutput(
            status="blocked", summary="Delegated task blocked by runtime limits."
        )
        _log_outcome(
            parent_run_id=parent_run_id,
            child_run_id=child_run_id,
            persona=request.persona,
            profile=effective_profile,
            outcome=output.status,
            elapsed_seconds=time.perf_counter() - started_at,
        )
        return output

    workspace_root = workspace.resolve()
    delegated_deps = DelegatedDeps(
        workspace_root=workspace_root,
        run_id=child_run_id,
        parent_run_id=parent_run_id,
        tool_policy=DelegatedToolPolicy(
            workspace_root=workspace_root,
            effective_profile=effective_profile,
            denied_patterns=_DELEGATED_DENIED_PATTERNS,
        ),
    )
    tools: list[Tool[DelegatedDeps]] = (
        [] if effective_profile is CapabilityProfile.context_only else build_repo_read_tools()
    )
    allowed_tool_names = frozenset(tool.name for tool in tools)
    agent: Agent[DelegatedDeps, DelegatedTaskOutput] = Agent(
        model,
        name="delegate_task_subagent",
        deps_type=DelegatedDeps,
        output_type=DelegatedTaskOutput,
        system_prompt=persona_template,
        tools=tools,
        retries={"tools": 0, "output": 1},
    )

    @agent.output_validator
    def enforce_serialized_output(
        _ctx: RunContext[DelegatedDeps], output: DelegatedTaskOutput
    ) -> DelegatedTaskOutput:
        if len(output.model_dump_json()) > limits.max_serialized_output_chars:
            raise ModelRetry("delegated output exceeds the serialized-output limit")
        return output

    try:
        async with asyncio.timeout(limits.timeout_seconds):
            result = await agent.run(
                _build_subagent_prompt(objective=request.objective, context=request.context),
                deps=delegated_deps,
                run_id=child_run_id,
                usage_limits=UsageLimits(
                    request_limit=limits.max_model_requests,
                    tool_calls_limit=limits.max_tool_calls,
                    output_tokens_limit=limits.max_output_tokens,
                ),
                cancellation_token=cancellation_token,
            )
    except TimeoutError:
        output = DelegatedTaskOutput(
            status="blocked", summary="Delegated task blocked: execution timed out."
        )
    except UsageLimitExceeded:
        output = DelegatedTaskOutput(
            status="blocked", summary="Delegated task blocked: a runtime usage limit was reached."
        )
    except Exception as error:  # noqa: BLE001
        output = DelegatedTaskOutput(
            status="failed", summary=f"Delegated task failed: {type(error).__name__}."
        )
    else:
        tool_names = tuple(
            sorted(
                {
                    part.tool_name
                    for message in result.all_messages()
                    for part in message.parts
                    if isinstance(part, ToolCallPart) and part.tool_name in allowed_tool_names
                }
            )
        )
        delegated_deps.tool_policy.tool_call_count = sum(
            1
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolCallPart) and part.tool_name in allowed_tool_names
        )
        _log_outcome(
            parent_run_id=parent_run_id,
            child_run_id=child_run_id,
            persona=request.persona,
            profile=effective_profile,
            tool_names=tool_names,
            tool_call_count=delegated_deps.tool_policy.tool_call_count,
            model_request_count=result.usage.requests,
            outcome=result.output.status,
            elapsed_seconds=time.perf_counter() - started_at,
        )
        return result.output

    _log_outcome(
        parent_run_id=parent_run_id,
        child_run_id=child_run_id,
        persona=request.persona,
        profile=effective_profile,
        outcome=output.status,
        elapsed_seconds=time.perf_counter() - started_at,
    )
    return output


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
    "run_delegated_agent",
]
