---
name: delegate_task
description: >-
  Spawns an independent sub-agent with a specific persona to handle an isolated
  sub-task. Use this to keep the main context window focused — delegate heavy
  research or specialized repetitive work and get back a structured result.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    persona:
      type: string
      description: The persona to load from `<workspace>/deverino/personas/<persona>.md`.
    objective:
      type: string
      description: A precise, atomic directive describing what the sub-agent must achieve.
    context:
      type: string
      description: Optional variables, raw data, or prior context the sub-agent needs.
  required: [persona, objective]
entrypoint: {module: skill, function: execute}
permissions: {memory: read_write, state: read}
---

# Skill: Delegate Task (System)

## Purpose
Spawn a sub-agent loop using a persona template loaded from the workspace. The
sub-agent returns a structured `DelegatedTaskOutput` (status / summary / artifacts).

## Behavior
1. Load the requested persona template: workspace first (`<workspace>/deverino/personas/
   <name>.md`), then a bundled default (`skills/system_skills/delegate_task/personas/
   <name>.md`), then an inline fallback. Persona files may carry YAML frontmatter
   (`name`/`description`/`when_to_use`/...); only the body is used as the system prompt.
2. Build a minimal sub-agent (`Agent` with `output_type=DelegatedTaskOutput` and the
   persona as the system prompt) and run it against the objective + context.
3. Return a `SkillResult` whose `content` is the JSON `summary` the model produced.

## Notes (rewrite vs old harness)
- The old harness wrote the result to the blackboard under `memory_key` and read
  `HarnessConfig`/`LLMConfig` from `SkillContext`. The rewrite persists the result
  to blackboard memory under `delegate_task:<persona>` (Feature 2); the sub-agent
  builds its own model (the configured provider, or `TestModel` under `use_mock`).
- Sub-agent *capabilities* (the harness `SubAgents` cap) are Phase 2; this skill runs
  standalone with a plain `Agent` (no skill catalog / control plane on the sub-agent).
