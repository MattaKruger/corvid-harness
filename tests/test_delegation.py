"""Delegated-agent capability policy contracts."""

import pytest
from pydantic import ValidationError

from deverino_v2.skills.delegation import (
    CapabilityProfile,
    DelegatedRunLimits,
    DelegationPolicy,
    DelegationRequest,
    PolicyDenied,
    limits_for_profile,
    policy_for_persona,
    resolve_effective_profile,
)


def test_all_policy_inputs_narrow_to_the_lowest_requested_profile():
    """A caller cannot retain repo access after a policy source narrows it."""
    request = DelegationRequest(
        persona="planner", objective="inspect", access=CapabilityProfile.context_only
    )
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.repo_read,
        persona_requested_profile=CapabilityProfile.repo_read,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_persona_request_can_narrow_trusted_repo_read_to_context_only():
    """A persona may request less access than its trusted maximum."""
    request = DelegationRequest(persona="planner", objective="inspect")
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.repo_read,
        persona_requested_profile=CapabilityProfile.context_only,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_absent_profile_requests_preserve_the_permitted_policy_minimum():
    """Absent optional requests leave the maximum/ceiling intersection intact."""
    request = DelegationRequest(persona="planner", objective="inspect")
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=None,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_caller_escalation_is_denied():
    """A caller request above policy is rejected rather than silently downgraded."""
    request = DelegationRequest(
        persona="planner", objective="inspect", access=CapabilityProfile.repo_read
    )
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=None,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    with pytest.raises(PolicyDenied):
        resolve_effective_profile(request, policy)


def test_unknown_persona_defaults_to_context_only_policy():
    """Personas without an explicit trusted maximum receive no repository access."""
    policy = policy_for_persona("unmapped", CapabilityProfile.repo_read)

    assert policy == DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=CapabilityProfile.repo_read,
        runtime_ceiling=CapabilityProfile.repo_read,
    )


def test_unknown_capability_profile_is_rejected_at_request_boundary():
    """Only the closed runtime profile set may enter delegation policy."""
    with pytest.raises(ValidationError):
        DelegationRequest(persona="planner", objective="inspect", access="write")



def test_runtime_invalid_profile_is_denied_by_limits_resolver():
    """A bypassed runtime profile must not inherit repo-read limits."""
    with pytest.raises(PolicyDenied, match="unsupported capability profile"):
        limits_for_profile("write", None)  # type: ignore[arg-type]

def test_repo_read_tool_budget_is_clamped_to_its_runtime_maximum():
    """A valid caller tool budget cannot exceed the repo-read allowance."""
    assert limits_for_profile(CapabilityProfile.repo_read, 99) == DelegatedRunLimits(
        max_model_requests=20,
        max_tool_calls=12,
        timeout_seconds=120.0,
        tool_timeout_seconds=15.0,
        max_output_tokens=4_000,
        max_serialized_output_chars=20_000,
    )


@pytest.mark.parametrize("requested_max_tool_calls", [None, 1, 12])
def test_context_only_profile_always_disables_tools(requested_max_tool_calls: int | None):
    """Context-only runs never receive tools, even with a valid tool request."""
    assert limits_for_profile(
        CapabilityProfile.context_only, requested_max_tool_calls
    ) == DelegatedRunLimits(
        max_model_requests=10,
        max_tool_calls=0,
        timeout_seconds=120.0,
        tool_timeout_seconds=15.0,
        max_output_tokens=2_000,
        max_serialized_output_chars=20_000,
    )


@pytest.mark.parametrize("requested_max_tool_calls", [0, -1])
def test_requested_tool_budget_must_be_positive(requested_max_tool_calls: int):
    """Zero and negative tool-budget requests cannot enter the runtime."""
    with pytest.raises(ValueError, match="positive"):
        limits_for_profile(CapabilityProfile.repo_read, requested_max_tool_calls)
