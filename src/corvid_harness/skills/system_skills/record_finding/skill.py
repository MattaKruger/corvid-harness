"""The record_finding system skill — record findings for dispute resolution.

Wraps blackboard.state.append with a structured interface that makes the
intent explicit: categorize the finding, link to the disputed observation,
provide status and summary, and optionally include evidence sources.

The published StateAppended event flows through the event bus and is picked up
by the Distiller on the next refresh, automatically updating the context map.
"""

from __future__ import annotations

from typing import Any

from corvid_harness.skills import SkillContext


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Record a workspace finding for the context map.

    Args:
        ctx: Skill context with blackboard state access.
        arguments: Must include key, status, summary; optional evidence.

    Returns:
        Confirmation message with the finding key and status.
    """
    key = str(arguments.get("key") or "")
    status = str(arguments.get("status") or "")
    summary = str(arguments.get("summary") or "")
    raw_evidence = arguments.get("evidence")

    text = f"[{status}] {key}: {summary}"
    if raw_evidence:
        evidence_list = [str(e) for e in raw_evidence]
        text += f"\nEvidence: {' | '.join(evidence_list)}"

    await ctx.blackboard.state.append("notes", text)
    return f"Finding recorded: {key} [{status}]"


__all__ = ["execute"]
