"""delegate_task — spawn an independent sub-agent for an isolated sub-task.

Ported from the old harness's ``system_skills/delegate_task`` to the rewrite's thin
:class:`deverino_v2.skills.SkillContext`. Kept faithful in interface (persona, objective,
context) and structured output (:class:`DelegatedTaskOutput`); adapted where the old
harness depended on unbuilt features:

- ``BlackboardDatabase``/``HarnessConfig``/``LLMConfig`` are gone. The sub-agent builds
  its own model via :func:`deverino_v2.agent.default_model` (the configured provider), or
  a deterministic :class:`TestModel` when ``use_mock`` is set (the old skill's mock seam,
  kept so the skill is testable without a paid API call).
- The persona template is resolved by :func:`deverino_v2.skills.personas.persona_body`
  (workspace ``<workspace>/deverino/personas/<name>.md`` → bundled default
  ``skills/system_skills/delegate_task/personas/<name>.md`` → this skill's inline
  fallback). Persona files may carry YAML frontmatter; only the body is used as the
  sub-agent's system prompt. The shared resolver keeps ``delegate_task`` and
  ``list_personas`` in agreement on roots + precedence.
- The blackboard memory write is now wired (Feature 2): the structured result is
  persisted to blackboard memory under ``delegate_task:<persona>`` (latest-wins),
  surfacing prior delegations via the durable STATE block. A skill without memory
  write permission still returns its result (best-effort persistence).

Sub-agent *capabilities* (the harness ``SubAgents`` cap) are Phase 2 — this skill runs
standalone with a plain ``Agent`` (no skill catalog / control plane on the sub-agent).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from deverino_v2.skills import SkillContext, SkillResult
from deverino_v2.skills.personas import persona_body

_log = logging.getLogger(__name__)

_DEFAULT_PERSONA = (
    "You are a focused sub-agent. Execute the given objective precisely and return a "
    "concise structured result: a status, a short summary, and an artifacts dict for "
    "findings, caveats, and suggested next steps."
)


class DelegatedTaskOutput(BaseModel):
    status: Literal["completed", "failed", "blocked"] = "completed"
    summary: str
    artifacts: dict[str, Any] = Field(default_factory=dict)


# The skill is imported by file path under a synthetic module name; pydantic can't resolve
# the forward refs (``Any``/``Literal``) in that namespace without an explicit rebuild. This
# mirrors the old harness's ``model_rebuild`` call. ``localns`` makes the referenced types
# resolvable from the synthetic module's frame.
DelegatedTaskOutput.model_rebuild(_types_namespace={"Any": Any, "Literal": Literal})


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> SkillResult:
    """Spawn a sub-agent with a persona to handle ``objective``; return its result.

    Async (Principle #6 — the rewrite cuts the old harness's sync-over-async ``run_sync``
    inside a tool handler): the sub-agent is driven with ``await agent.run(...)``. The tool
    closure's ``_maybe_await`` handles an async ``execute``.
    """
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

    template = _load_persona(ctx, persona)
    _log.info("delegate_task persona=%r objective=%r use_mock=%s", persona, objective, use_mock)
    try:
        output = await _run_subagent(
            persona_template=template,
            objective=objective,
            context=context,
            use_mock=use_mock,
        )
    except Exception:
        # Textual suppresses stderr; log the full context + traceback here so the file
        # has it even if the TUI swallows the crash. Re-raise so the run fails normally.
        _log.exception("delegate_task sub-agent run failed (persona=%r)", persona)
        raise
    _log.info("delegate_task persona=%r status=%s", persona, output.status)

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
    # Feature 2: persist the delegated result to blackboard memory (the deferred write
    # from 4c). The key is the persona + objective so repeated delegations overwrite
    # (latest-wins); the model sees prior delegation summaries via the durable STATE.
    try:
        await ctx.blackboard.memory.write(
            f"delegate_task:{persona}", json.dumps(result, indent=2, sort_keys=True)
        )
    except PermissionError:
        # A skill without memory write access still returns its result; persistence is
        # best-effort from the skill's perspective.
        _log.debug("delegate_task memory write denied (permissions=%r)", ctx.blackboard.permissions)
    return SkillResult(
        status="success" if output.status != "failed" else "failed",
        content=json.dumps(result, indent=2, sort_keys=True),
        artifacts={
            "persona": persona,
            "objective": objective,
            "status": output.status,
        },
    )


def _load_persona(ctx: SkillContext, persona: str) -> str:
    """Load a persona's system-prompt body.

    Resolution order: workspace override → bundled default → inline fallback. The
    file roots + frontmatter stripping live in :mod:`deverino_v2.skills.personas` (the
    one source of truth, shared with ``list_personas``); this skill owns only the
    inline fallback used when no persona file matches at all, so it runs without setup.
    """
    body = persona_body(ctx.workspace, persona)
    return body if body is not None else _DEFAULT_PERSONA


async def _run_subagent(
    *,
    persona_template: str,
    objective: str,
    context: str,
    use_mock: bool = False,
) -> DelegatedTaskOutput:
    """Build a minimal sub-agent and run it; return the structured output."""
    model: Any
    if use_mock:
        model = TestModel(
            custom_output_args={
                "status": "completed",
                "summary": (
                    f"Mock synthesis for: {objective}. "
                    "In production this response is generated by the configured model."
                ),
                "artifacts": {
                    "limitations": "Mock mode uses deterministic TestModel output.",
                },
            }
        )
    else:
        # Late import keeps the skill importable without the provider configured; the
        # real model is only built when a run actually happens.
        from deverino_v2.agent import default_model  # noqa: PLC0415

        model = default_model()

    agent: Agent[None, DelegatedTaskOutput] = Agent(
        model,
        name="delegate_task_subagent",
        output_type=DelegatedTaskOutput,
        system_prompt=persona_template,
        retries={"output": 2},
    )
    result = await agent.run(_build_subagent_prompt(objective=objective, context=context))
    return result.output


def _build_subagent_prompt(*, objective: str, context: str) -> str:
    context_section = context or "No additional context was provided."
    return (
        "Execute this delegated sub-task.\n\n"
        f"Objective:\n{objective}\n\n"
        f"Context:\n{context_section}\n\n"
        "Return a concise structured result with status, summary, and artifacts. "
        "Use artifacts for important findings, caveats, and suggested next steps."
    )
