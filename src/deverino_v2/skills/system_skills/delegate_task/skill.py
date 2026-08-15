"""Public entry point for policy-bounded delegated agents."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic_ai.models.test import TestModel

from deverino_v2.skills import SkillContext
from deverino_v2.skills.delegation import (
    DelegatedTaskOutput,
    DelegationRequest,
    PolicyDenied,
    limits_for_profile,
    policy_for_persona,
    resolve_effective_profile,
    run_delegated_agent,
)
from deverino_v2.skills.personas import resolve_persona

_log = logging.getLogger(__name__)

_DEFAULT_PERSONA = (
    "You are a focused sub-agent. Execute the given objective precisely and return a "
    "concise structured result: a status, a short summary, and an artifacts dict for "
    "findings, caveats, and suggested next steps."
)


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Delegate an isolated task and return its compatibility result envelope."""
    persona = str(arguments.get("persona") or "")
    objective = str(arguments.get("objective") or "")
    context = str(arguments.get("context") or "")
    use_mock = bool(arguments.get("use_mock", False))

    if not persona:
        msg = "delegate_task requires persona"
        raise ValueError(msg)
    if not objective:
        msg = "delegate_task requires objective"
        raise ValueError(msg)

    request = DelegationRequest(
        persona=persona,
        objective=objective,
        context=context,
        access=arguments.get("access"),
    )
    resolved_persona = resolve_persona(ctx.workspace, persona)
    if resolved_persona is None:
        persona_template = _DEFAULT_PERSONA
        persona_requested_profile = None
        max_tool_calls = None
    else:
        persona_template = resolved_persona.body
        persona_requested_profile = resolved_persona.persona_requested_profile
        max_tool_calls = resolved_persona.max_tool_calls

    policy = policy_for_persona(persona, persona_requested_profile)
    try:
        effective_profile = resolve_effective_profile(request, policy)
        limits = limits_for_profile(effective_profile, max_tool_calls)
    except PolicyDenied:
        output = DelegatedTaskOutput(
            status="blocked", summary="Delegated task blocked by capability policy."
        )
    else:
        if use_mock:
            model = TestModel(
                custom_output_args={
                    "status": "completed",
                    "summary": f"Mock synthesis for: {objective}.",
                    "artifacts": {
                        "limitations": "Mock mode uses deterministic TestModel output."
                    },
                }
            )
        else:
            from deverino_v2.agent import default_model  # noqa: PLC0415

            model = default_model()
        output = await run_delegated_agent(
            request=request,
            persona_template=persona_template,
            model=model,
            workspace=ctx.workspace,
            parent_run_id=ctx.run_id,
            policy=policy,
            limits=limits,
        )

    result = {
        "status": output.status,
        "summary": output.summary,
        "artifacts": {
            "persona": persona,
            "model_output": output.model_dump(),
            "objective": objective,
            "received_context": context,
        },
    }
    serialized_result = json.dumps(result, indent=2, sort_keys=True)
    try:
        await ctx.blackboard.memory.write(f"delegate_task:{persona}", serialized_result)
    except (PermissionError, ValueError) as error:
        _log.debug(
            "delegate_task memory persistence failed",
            extra={"persona": persona, "failure_class": type(error).__name__},
        )
    return serialized_result


def _load_persona(ctx: SkillContext, persona: str) -> str:
    """Load a persona body, retaining the legacy inline fallback."""
    resolved_persona = resolve_persona(ctx.workspace, persona)
    return resolved_persona.body if resolved_persona is not None else _DEFAULT_PERSONA

