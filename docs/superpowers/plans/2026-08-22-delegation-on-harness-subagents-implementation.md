# Delegation on harness sub-agents — implementation

Executes [docs/20260822-delegation-on-harness-subagents.md](../../20260822-delegation-on-harness-subagents.md).
Read that first; this file assumes its four decisions and does not re-argue them.

## Gaps found reviewing the design against the installed 0.18.1

Five things the design doc assumed that the source contradicts. All are resolved below and
folded into the tasks.

**G1. A disk agent cannot carry an `output_type`, a timeout, or a call budget.**
`_build_disk_agent` (`subagents/_capability.py:262`) constructs
`Agent(model, deps_type=object, name=, description=, instructions=, model_settings=, toolsets=)`
and returns a bare `SubAgent(agent)`. There is no `output_type`, no `output_validator` seam,
and no way to reach the resulting `SubAgent` to set `timeout_seconds` or `max_calls`: the
roster lands in the private `_by_name`, and `SubAgents` exposes no accessor for it
(`get_instructions` and `get_toolset` are the only public methods besides
`get_serialization_name`).

So `agent_folders` costs the 120-second wall-clock bound the current runtime has, which is a
safety regression, not a simplification.

Resolved: build the five children explicitly and pass them as `agents=[...]`, with
`agent_folders=None`. A local loader reads persona markdown (about 40 lines, against the 214
of `personas.py` it replaces). Every field stays reachable, so `DelegatedTaskOutput`, its
output validator, `timeout_seconds`, and `max_calls` all survive. `SubAgents` still owns the
tool, the cache-stable listing, usage sharing, the failure semantics, and the model menu,
which is the whole reason for the change.

One rendering change to note: the parent receives `str(result.output)`, which for a Pydantic
model is `status='completed' summary='...'` rather than today's `json.dumps(..., indent=2)`.

**G2. The default `agent_folders='agents'` would load this repo's `.claude/agents/`.**
`_convention_folder` (`subagents/_disk.py`) falls back to `<root>/.claude/<leaf>` when
`<root>/.agents/` is absent, for the project root and then the home root. This repo has a
populated `.claude/agents/`, so the default would enlist every Claude Code sub-agent as a
corvid-harness delegate. `agent_folders` must always be an explicit path sequence.

**G3. Disk agents are built with `deps_type=object`.** This strengthens decision 1 beyond what
the design doc claims. A disk-built child is not merely handed deps its tools ignore; it is
typed so that no tool of its own can declare a `RunContext[Deps]` parameter at all. Combined
with `takes_ctx=False` on every filesystem tool, a child is deps-blind by construction.

**G4. `tool_resolver` is called once per frontmatter tool name and extends the list each time.**
Listing five filesystem tool names would hand the child the same toolset five times and collide
on duplicate tool names. Moot under G1's explicit construction, but the frontmatter convention
it implies is kept: `tools: repo_read` is one sentinel token meaning the whole read-only
profile. The two capability profiles survive as the presence or absence of that token, and the
grant table becomes the persona file itself.

**G5. The blackboard write has nowhere to go.** `delegate_task:<persona>` was written by the
skill entrypoint (`system_skills/delegate_task/skill.py:104`), which this change deletes.
Preserving it needs a wrapper toolset around `SubAgentToolset`.

Resolved: drop it, as a deliberate deviation to report. It is a per-persona scratch slot each
delegation overwrites, and the delegate's return is already in the log as `ToolReturned`.

Two risks checked and cleared. `_build_disk_agent` always sets
`ModelSettings(thinking=clamp_effort(None))`, which is `'low'`; `ModelProfile.supports_thinking`
defaults to `False` and pyai silently ignores the setting on a profile that lacks it
(`profiles/__init__.py:117`), so the Azure `OpenAIChatModel` deployments are unaffected. And
`SubAgents.get_toolset()` returns `None` on an empty roster
(`subagents/_capability.py:320`), so no `is_empty()` guard is needed the way `SkillCatalog`
has one.

One accepted wart: a workspace persona shadowing a bundled one emits a `warnings.warn` from
`__post_init__` once per `build_agent`.

## Task 1 — the read-only repository toolset

New `src/corvid_harness/delegation.py`:

```python
"""Policy-bounded delegation built on the harness sub-agent capability.

Replaces the bespoke runtime in ``skills/delegation.py`` and the hand-rolled repository
sandbox in ``skills/delegated_repo.py``. See docs/20260822-delegation-on-harness-subagents.md.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_ai.toolsets import AbstractToolset, FilteredToolset
from pydantic_ai_harness.filesystem import FileSystem

# The five read tools of ``FileSystemToolset``. Write tools are filtered out rather than
# left to ``protected_patterns``, which only rejects writes (``filesystem/_toolset.py:157``).
_READ_TOOLS = frozenset(
    {"read_file", "list_directory", "search_files", "find_files", "file_info"}
)

# ``protected_patterns`` would leave these readable. Deny is the only list consulted on a
# read, so the secrets a delegate must never see belong here.
_DENIED = (
    ".git/*",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "**/secrets*",
)


def read_only_repo(workspace: Path) -> AbstractToolset[object]:
    """The one bounded profile a delegate may hold: read-only, workspace-scoped."""
    toolset = FileSystem(root_dir=workspace, denied_patterns=list(_DENIED)).get_toolset()
    return FilteredToolset(toolset, lambda _ctx, tool_def: tool_def.name in _READ_TOOLS)
```

`AbstractToolset[object]` matches the `deps_type=object` disk agents are built with (G3).

Tests in a new `tests/test_delegation.py` (the existing one is replaced in task 2):

- the resolved tool names are exactly `_READ_TOOLS`;
- every tool in the underlying `FileSystemToolset.tools` is `takes_ctx=False` (decision 1);
- `read_file(".env")` is rejected, and the same call against a `FileSystem` configured with
  only the default `protected_patterns` succeeds, which is the assertion that pins G-the-trap.

Leaves the tree green: nothing is deleted yet.

## Task 2 — swap the runtime

Atomic. The skill tool and the capability tool are both named `delegate_task`, so they cannot
coexist.

Add to `src/corvid_harness/delegation.py`:

```python
_BUNDLED_PERSONAS = Path(__file__).parent / "personas"


def delegation_capability(workspace: Path) -> SubAgents[Deps]:
    """Delegates loaded from the workspace, falling back to the bundled personas.

    ``agent_folders`` is always an explicit sequence: the ``'agents'`` convention default
    resolves to ``.claude/agents/`` when ``.agents/`` is absent, which would enlist this
    repo's Claude Code sub-agents as corvid-harness delegates.
    """
    return SubAgents(
        agents=_personas(workspace),
        # Explicit roster only. The ``'agents'`` convention default resolves to
        # ``.claude/agents/`` when ``.agents/`` is absent, which would enlist this repo's
        # Claude Code sub-agents as corvid-harness delegates (G2).
        agent_folders=None,
        # No per-delegate ``usage_limits``: it would set ``usage=None`` and drop the child out
        # of the session ceiling (decision 3, ``subagents/_toolset.py:311``).
        inherit_tools=False,
        forward_usage=True,
    )
```

Persona loading, replacing `personas.py`:

```python
def _personas(workspace: Path) -> list[SubAgent[Deps]]:
    """Workspace personas first, then bundled ones, first name wins."""
    seen: dict[str, SubAgent[Deps]] = {}
    for root in (workspace / "corvid-harness" / "personas", _BUNDLED_PERSONAS):
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.md")):
            name, description, tools, body = _parse_persona(path.read_text(encoding="utf-8"))
            if (name := name or path.stem) in seen:
                continue
            child: Agent[object, DelegatedTaskOutput] = Agent(
                None,
                deps_type=object,
                name=name,
                description=description,
                instructions=body,
                output_type=DelegatedTaskOutput,
                toolsets=[read_only_repo(workspace)] if "repo_read" in tools else [],
                retries={"tools": 0, "output": 1},
            )
            child.output_validator(_bound_output)
            seen[name] = SubAgent(child, timeout_seconds=120.0, max_calls=3)
    return list(seen.values())
```

`deps_type=object` is the pattern `_build_disk_agent` uses for the same reason: it lets a
`SubAgent[object]` sit in a `SubAgent[Deps]` roster, and it makes the child deps-blind (G3).
`Agent(None, ...)` inherits the parent run's model, which is what disk agents do
(`_toolset.py:331`).

Wire into `build_agent` (`agent.py:404`), after the skill catalog:

```python
    capabilities.append(delegation_capability(deps.workspace))
```

Deleted in this task: `src/corvid_harness/skills/delegation.py`, `src/corvid_harness/skills/delegated_repo.py`,
`src/corvid_harness/skills/system_skills/delegate_task/` (skill.py, SKILL.md), and the bulk of
`tests/test_delegation.py`.

Moved: the five persona files to `src/corvid_harness/personas/`, with frontmatter converted to
the three keys the harness parser reads.

```markdown
---
name: code-reviewer
description: Reviews a diff or snippet against standards and intent, returning issues ranked by severity. Use when a change needs review before merging or refactoring.
tools: repo_read
---
```

`when_to_use` folds into `description` (it is the sentence that makes the roster listing
useful). `output_artifacts` folds into the body as the shape the persona must return, which is
what it always described and where G1 now requires it. `version` drops.

`tools: repo_read` on `code-reviewer` and `diagnoser` only, reproducing
`_DEFAULT_PERSONA_MAXIMUMS`. The other three get no `tools:` key and therefore no tools.

Tests: a `FunctionModel` run that calls `delegate_task` and asserts the `ToolCalled` /
`ToolReturned` pair reaches the log; a test that the child's requests land in the parent's
`usage` (the only test that catches a stray `usage_limits`); a test that a `repo_read` persona
resolves the filtered toolset and a `context_only` persona resolves none.

## Task 3 — remove the persona plumbing from the skills layer

`SubAgents` renders the roster through `get_instructions`, so the skill layer's copy is now a
second source that can disagree.

| File | Change |
|---|---|
| `skills/personas.py` | delete |
| `skills/capability.py` | drop `list_personas`; `_catalog_description` returns `skills_catalog` alone |
| `skills/catalog.py` | drop the `delegate_task` / `list_personas` bullet from `SKILL_USAGE_INSTRUCTIONS` |
| `skills/__init__.py` | drop `PersonaManifest`, `ResolvedPersona`, `persona_catalog_text`, `resolve_persona`, `list_personas` from imports and `__all__` |
| `skills/context.py` | docstring reference to `<workspace>/corvid-harness/personas/` |
| `log.py` | docstring mentions `personas/` beside `skills/`; still true, leave |

`tests/test_skills.py` will have persona-catalog assertions to remove.

## Task 4 — verify

The 20,000-character bound survives G1's explicit construction as the child's own
`output_validator`, so no `ToolOutputLimits` capability is needed:

```python
def _bound_output(output: DelegatedTaskOutput) -> DelegatedTaskOutput:
    if len(output.model_dump_json()) > _MAX_OUTPUT_CHARS:
        raise ModelRetry("delegated output exceeds the serialized-output limit")
    return output
```

Then the full workflow from CLAUDE.md: `uv run pytest`, `uv run ruff check .`,
`uv run ty check src`, `uv run ty check` clean on touched files, and one real delegation driven
through the REPL with the resulting event sequence inspected.

Watch for: the context-map evals call `build_agent`, so an extra always-on tool and instruction
block shifts the prompt. If `tests/test_evals.py` moves, that is a real signal about prompt
sensitivity, not a test to paper over.

## Completion report must state

- delegated spend now counts against the session ceiling, so a long delegation can exhaust a
  turn into `TurnExhausted` where it previously could not;
- the `access` argument is gone;
- a delegate's result now renders as a Pydantic `str()` rather than indented JSON (G1);
- the `delegate_task:<persona>` blackboard write is gone (G5);
- `list_personas` is gone.


## Outcome

Executed. Tasks 2 and 3 merged (`skills/personas.py:30` imported `CapabilityProfile` from the
module task 2 deletes, so they could not land separately and leave a green tree).

1,243 lines of source deleted across four files, 148 added in `delegation.py`. 489 lines of
persona and delegate-task tests removed from `tests/test_skills.py`; `tests/test_delegation.py`
went from 809 lines to 170.

Verified: 463 passing, 2 failing (`test_evals.py::test_tool_use_dataset_passes_with_scripted_function_model`
and `test_retrieval_evaluation.py::test_snapshot_binds_fed_manifest_queries_schema_and_embedder`,
both confirmed failing with the change stashed). `ruff check src tests` clean. `ty check src`
reports 3 errors, all pre-existing in `documents/forge_paper.py`. A delegation driven through
`SessionCoordinator.run_turn` produced `SessionStarted → ToolCalled(delegate_task) →
ToolReturned(delegate_task) → AssistantResponded → ContextMapDistilled`, with all five personas
present in the static prompt roster.
