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
    access:
      type: string
      enum: [context_only, repo_read]
      description: Optional narrowing profile. It cannot exceed the persona and runtime policy.
  required: [persona, objective]
entrypoint: {module: skill, function: execute}
permissions: {memory: read_write, state: read}
---

# Skill: Delegate Task (System)

## Purpose
Run a delegated task in an isolated runtime. The child returns a structured
`DelegatedTaskOutput` (status / summary / artifacts).

## Behavior
1. Load the requested persona template: workspace first (`<workspace>/deverino/personas/
   <name>.md`), then a bundled default (`skills/system_skills/delegate_task/personas/
   <name>.md`), then an inline fallback. Persona frontmatter can only narrow the
   trusted policy; it does not grant authority.
2. Resolve the request, persona policy, and runtime limits before a child starts. An
   optional `access` request may narrow the effective profile. Escalating access returns
   a blocked structured result without starting a child.
3. Run the child in the isolated runtime. The only profiles are `context_only`, which
   exposes no function tools, and `repo_read`, a bounded read-only profile. When persona
   and runtime policy permit it, `repo_read` can list directories, find files by glob,
   read files, and search text with a literal pattern.
4. Return the structured result as a JSON string and persist it to
   `delegate_task:<persona>` when memory accepts the record. Persistence failures do not
   alter the returned result.
