---
name: record_finding
description: |
  Record a workspace finding to resolve, confirm, or dispute an observation in the
  context map. Findings are automatically incorporated into the context map by the
  distiller on the next refresh.
type: tool
auto_invokable: true
parameters:
  type: object
  properties:
    key:
      type: string
      description: The observation key from the context map (e.g., baseevent-type-field).
    status:
      type: string
      enum: [false_positive, confirmed, resolved, mitigated]
      description: One of false_positive, confirmed, resolved, mitigated.
    summary:
      type: string
      description: A brief description of your finding.
    evidence:
      type: array
      items: {type: string}
      description: Optional list of file paths, tool results, or other sources.
  required: [key, status, summary]
entrypoint: {module: skill, function: execute}
permissions: {state: read_write}
aliases:
  - record_dispute_resolution
  - report_finding
---

# Record Finding

Use this skill to document your investigation of a disputed observation in the context map.

## When to Use

- You've investigated a dispute and determined it's false, confirmed, resolved, or mitigated.
- You want to leave an audit trail of your finding for future turns.
- You want the context map to reflect your conclusion without waiting for user intervention.

## Arguments

- **key** (required): The observation key from the context map (e.g., `baseevent-type-field`).
- **status** (required): One of: `false_positive`, `confirmed`, `resolved`, `mitigated`.
- **summary** (required): A brief description of your finding.
- **evidence** (optional): List of file paths, tool results, or other sources (as a list of strings).

## Returns

A confirmation message with the finding key and status.

## Example

```python
await record_finding(
    ctx,
    key="capability-api-correction",
    status="false_positive",
    summary="Capability inherits from AbstractCapability; both are correct.",
    evidence=["src/corvid_harness/skills/capability.py:26"],
)
```

## How It Works

Your finding is published as a `StateAppended` event to the workspace event log. The
distiller automatically picks it up on the next refresh and synthesizes it into an
updated observation in the context map. The finding is timestamped and linked to your
evidence sources for full auditability.

**No user intervention needed.** The context map evolves autonomously.
