# Delegation on harness sub-agents

## Decision

Replace the bespoke delegation runtime with `pydantic_ai_harness.subagents.SubAgents`, and
replace the bespoke read-only repository tools with `pydantic_ai_harness.filesystem`.

The harness ships this capability in the version the repo already depends on (0.18.1), and
its default tool name is `delegate_task`, the same name we chose. Keeping our own runtime
means maintaining a filesystem sandbox that CLAUDE.md explicitly forbids reimplementing, a
policy lattice with no caller, and a delegated run whose token spend the session never sees.

About 1,240 lines across four source files collapse to roughly 120 lines of configuration,
one output validator, and one blackboard write.

| File | Lines | Fate |
|---|---|---|
| `skills/delegated_repo.py` | 494 | deleted (stage 1) |
| `skills/delegation.py` | 418 | deleted except `DelegatedTaskOutput` (stage 2) |
| `skills/personas.py` | 214 | deleted (stage 3) |
| `skills/system_skills/delegate_task/skill.py` | 117 | deleted (stage 2) |
| `tests/test_delegation.py` | 809 | rewritten against what remains |

## Scope

- One capability entry in `build_agent`, replacing the `delegate_task` system skill.
- Read-only child filesystem access built from `FileSystemToolset`.
- Persona markdown converted to the harness disk-agent format.
- Per-delegate budgets expressed as `SubAgent` fields.

## Non-goals

- Event-log provenance for delegated runs. The seam exists (see Follow-up) and this
  sequence does not use it.
- Nested delegation. Children keep no delegate tool, matching today.
- Migrating `SkillRegistry`/`SkillCatalog` onto the harness `skills` capability. That
  capability overlaps ours, but our registry carries per-skill blackboard permissions and an
  event-sourced `SkillContext` the generic one has no notion of. Separate question.
- Implementing `AdvisorReview`. The harness ships an `advisor` capability that covers the
  role marked *(planned)* in [the session coordinator design](20260821-session-coordinator-design.md);
  the consequence for this work is only that we should not build one.

## What the framework provides

| Ours | Framework |
|---|---|
| `delegated_repo.py` bounded repo tools | `FileSystemToolset` with allow/deny/protected globs, realpath containment, binary detection |
| `_DELEGATED_DENIED_PATTERNS` | `denied_patterns` (see the trap below) |
| `CapabilityProfile`, `_DEFAULT_PERSONA_MAXIMUMS`, `resolve_effective_profile` | per-child toolsets, or `tools:` frontmatter with a `tool_resolver` |
| `DelegatedRunLimits` and `_limits_exceed_profile_maxima` | `SubAgent(usage_limits=..., timeout_seconds=..., max_calls=...)` |
| `asyncio.timeout` wrapper and its `TimeoutError` branch | `timeout_seconds`, returning a soft steering message |
| `Agent(...)` inside `run_delegated_agent` | `SubAgent(child_agent)` |
| `personas.py` frontmatter parser | `agent_folders` disk loading |
| `_log_outcome` | `event_stream_handler`, forwarded with the child's own `RunContext` |

What we gain beyond the deletion: usage can aggregate across the tree, so the session
ceiling the coordinator owns bounds delegated spend (with the constraint in decision 3); a
`models` menu makes the model a tool argument the orchestrator picks per brief; timeout and
`max_calls` outcomes come back as steering messages the parent's model reads instead of a
`status="blocked"` envelope it has to notice; and `contain_errors` stops one crashed child
from killing the parent run.

## Component model

```mermaid
flowchart TB
    Coordinator[SessionCoordinator]
    Agent[Primary Agent\nAgent[Deps, str]]
    Sub[SubAgents capability\ndelegate_task tool]
    Child[Child Agent\noutput_type=DelegatedTaskOutput]
    FS[FilteredToolset over\nFileSystemToolset]
    Bus[EventBus]

    Coordinator -->|run_turn| Agent
    Agent -->|capability| Sub
    Sub -->|one run per delegation| Child
    Child --> FS
    Agent -->|ToolCalled / ToolReturned| Bus
```

The child receives the parent's `deps` and no capability tools. Its only reachable
surface is the toolset handed to it at construction.

## Decisions

**1. Deps forwarding is not optional; the defence moves to the tools.**
`subagents/_toolset.py:335` hardcodes `deps=ctx.deps` and `SubAgent` carries no deps field, so
any use of this capability hands the child `Deps`, bus included. Today `DelegatedDeps`
structurally cannot reach the bus, the blackboard, or any projection.

Resolved: forward, and assert the invariant one level lower. `FunctionToolset.tools`
(`toolsets/function.py:140`) is a public dict of `Tool`, and `Tool.takes_ctx`
(`tools.py:422`) is inferred from the function signature. Every `FileSystemToolset` tool is a
bound method with no `RunContext` parameter, so all of them are `takes_ctx=False`:

```python
assert all(not tool.takes_ctx for tool in child_toolset.tools.values())
```

A tool that cannot receive a `RunContext` cannot read `ctx.deps` at all. That is a different
structural claim from the current one rather than a weaker configurational one, and it fails
the moment someone adds a deps-reading tool to a child.

**2. Take the static prompt listing.** This looked like a trade of always-on context against
cache stability. It is not a trade, because the always-on cost is already paid.
`_catalog_description` (`skills/capability.py:34`) appends `persona_catalog_text` to the
`SkillCatalog` *description*, and a deferred capability's description is what the base agent
sees before it loads anything. Every persona name and `when_to_use` is in the prompt today.

That description is also a callable re-evaluated per run that reaches disk through
`discover_personas`, so it can change between runs of one session and cannot sit in a cached
prefix. `SubAgents` renders its roster through `get_instructions` as a static instruction for
exactly that reason.

Resolved: same tokens, one fewer round trip before the model can delegate, cache-stable
instead of disk-read-per-run. The only casualty is `list_personas`, a tool whose job is
refreshing a list the model already holds.

**3. Share usage; per-child token budgets are mutually exclusive with it.**

```python
if sub_agent.usage_limits is not None:
    own_budget = True
    usage = None                      # isolated accounting
    usage_limits = sub_agent.usage_limits
else:
    own_budget = False
    usage = ctx.usage if self._forward_usage else None
    usage_limits = None               # no per-child cap at all
```

`subagents/_toolset.py:311`. Setting `usage_limits` on a `SubAgent` sets `usage=None`, so that
child's tokens stop aggregating. Leaving it unset shares the parent's `usage` and gives the
child no token cap of its own. There is no configuration that provides both.

Resolved: share. Containment comes from `timeout_seconds` and `max_calls`, which work
independently of token accounting, and the session ceiling becomes the only token bound. The
propagating `UsageLimitExceeded` this admits (`_toolset.py:353` re-raises when `own_budget` is
false) is already a handled path: `session.py:270` catches it and yields `TurnExhausted`,
which both frontends render. Invisible delegated spend has no path at all.

Accept with it that the soft budget outcome disappears. A child hitting a limit now aborts
the turn into `TurnExhausted`; only timeout and `max_calls` degrade softly.

**4. No nesting.** `inherit_tools=False` is the default and excludes the delegate tool from
children, so depth stays at one as it is today.

## Sequence

### Stage 1 — repository access

Replace `delegated_repo.py` with a filtered `FileSystemToolset`:

```python
_READ_TOOLS = frozenset({'read_file', 'list_directory', 'search_files', 'find_files', 'file_info'})

def _read_only_repo(workspace: Path) -> AbstractToolset[Deps]:
    toolset = FileSystem(root_dir=workspace, denied_patterns=_DENIED).get_toolset()
    return FilteredToolset(toolset, lambda _ctx, tool_def: tool_def.name in _READ_TOOLS)
```

**The trap.** `protected_patterns` makes a path read-only, so its default entries
(`.git/*`, `.env`, `.env.*`, `*.pem`, `*.key`, `**/secrets*`) reject writes and still permit
`read_file`. Our `_DELEGATED_DENIED_PATTERNS` denies those paths outright. Since stage 1
strips the write tools anyway, relying on the default would hand every child a readable
`.env`. The patterns must move to `denied_patterns`. `_check_access`
(`filesystem/_toolset.py:146`) consults `protected_patterns` only under `write=True`, while
`denied_patterns` applies to every call. Walkers skip dotfiles regardless, but `read_file`
names its target directly and never reaches a walker.

Files: delete `skills/delegated_repo.py`; add the helper beside the delegation wiring.
Verification: a test asserting the tool roster is exactly `_READ_TOOLS`; a test asserting
every tool in it is `takes_ctx=False` (decision 1); and a test asserting `read_file('.env')` is
rejected. The last one fails against `protected_patterns`.

### Stage 2 — runtime

Add `SubAgents` to the `build_agent` capability list (`agent.py:399`) and delete the skill.

```python
SubAgents(
    agents=[SubAgent(child, timeout_seconds=120.0, max_calls=3)
            for child in _persona_agents(deps.workspace)],
    inherit_tools=False,
    forward_usage=True,
)
```

No `usage_limits` on any `SubAgent`, per decision 3. Setting one would silently opt that
child out of the session ceiling, which is the gain this whole change is for.

Deleted: `run_delegated_agent`, `_build_subagent_prompt`, `_log_outcome`,
`_limits_exceed_profile_maxima`, `CapabilityProfile`, `DelegationPolicy`, `DelegationRequest`,
`DelegatedRunLimits`, `DelegatedToolPolicy`, `DelegatedDeps`, `PolicyDenied`,
`resolve_effective_profile`, `policy_for_persona`, `limits_for_profile`, and
`system_skills/delegate_task/`.

Retained: `DelegatedTaskOutput` as the child's `output_type`; the serialized-output validator;
the blackboard write to `delegate_task:<persona>`, which needs a new home now that the skill
entrypoint is gone.

Two behaviour changes to state in the completion report. Delegated spend now counts against
the session ceiling, so a long delegation can exhaust a turn that would previously have
survived it, surfacing as `TurnExhausted`. And the `access` argument disappears. It only ever
narrowed, and a model volunteering to hold less authority is not a security property.

Files: `agent.py`, `skills/delegation.py`, `skills/system_skills/delegate_task/`.
Verification: a `FunctionModel` run that calls `delegate_task` and asserts the published
`ToolCalled`/`ToolReturned` pair; a timeout test asserting a soft steering message rather than
a raised error; and a test asserting the child's request count reaches the parent's `usage`,
which is what decision 3 buys and the only thing that catches a stray `usage_limits`.

### Stage 3 — personas

Convert the five bundled files to the harness format and point `agent_folders` at both roots:

```python
agent_folders=[workspace / 'corvid-harness' / 'personas', _BUNDLED_PERSONAS]
```

A path sequence loads in order, so the workspace root shadows the bundled one, preserving
today's precedence.

The harness frontmatter parser is deliberately minimal and reads `name`, `description`,
`tools`/`allowed-tools` only. Our `when_to_use` folds into `description`, `output_artifacts`
folds into the body where it belongs anyway, and `version` drops.

**The coupling.** `personas.py` is not private to delegation. `persona_catalog_text` feeds the
`SkillCatalog` description (`skills/capability.py:44`) and `list_personas` is a registered tool
(`skills/capability.py:63`), both re-exported from `skills/__init__.py`. `SubAgents` renders its
own roster through `get_instructions`, so leaving those in place shows the model the same list
twice from two sources that can disagree. Both go, along with `PersonaManifest`,
`ResolvedPersona`, `resolve_persona`, `persona_body`, `discover_personas`, and
`persona_catalog_text`.

Files: `skills/personas.py`, `skills/capability.py`, `skills/catalog.py`, `skills/__init__.py`,
`skills/context.py` (docstring), the five persona markdown files.
Verification: a test asserting the rendered instruction lists every persona once.

## Migration status

Implemented (`src/corvid_harness/delegation.py`, commits on `session-coordinator`):

1. The read-only profile is a `FilteredToolset` over `FileSystemToolset`, with the secret
   patterns in `denied_patterns` rather than `protected_patterns`.
2. `delegate_task` is the harness `SubAgents` capability, appended in `build_agent`. The
   roster renders as a static instruction; delegated spend shares the parent's `usage`.
3. Personas live in `src/corvid_harness/personas/`, workspace definitions shadowing them.
4. The skills layer no longer knows about personas: `personas.py`, `list_personas`, and the
   catalog's persona listing are gone.

Deviations from the plan, all recorded in the completion report: the `access` argument, the
`delegate_task:<persona>` blackboard write, and `list_personas` are removed rather than ported;
a delegate's result renders as a Pydantic `str()` rather than indented JSON. Tasks 2 and 3 of
the implementation plan were merged, because `skills/personas.py` imported `CapabilityProfile`
from the module task 2 deletes, so no intermediate green tree existed between them.

## Residue

Three things stay bespoke, and all are small. `DelegatedTaskOutput` is the child's structured
contract; the parent receives `str(result.output)`, which is what it gets today. The
serialized-output validator is six lines. The blackboard write is domain value with no
framework analog.

## Verification

Beyond the per-stage tests: `uv run pytest`, `uv run ruff check .`, `uv run ty check src`, and
one real delegation driven through the REPL with the resulting event sequence inspected.

`tests/test_delegation.py` shrinks sharply, and that is the intended outcome. Most of its 809
lines exercise the policy lattice and the repo-read sandbox, both of which become framework
behaviour. CLAUDE.md's testing policy says not to test unchanged behaviour; it follows that we
do not port tests for behaviour we no longer own.

## Evaluation

`evals/datasets/delegation.yaml` is the second provider-backed evaluation family, after
`tool-use.yaml`. Four cases, each on the `evals/fixtures/delegation` workspace:

| Case | Contract |
|---|---|
| `delegate-a-code-review` | A delegation is one opaque tool call. The child's own `read_file` reaches neither the event log nor the span tree, so the parent's trajectory is exactly `[delegate_task]` and its result is `str(DelegatedTaskOutput)`. |
| `delegate-to-an-unknown-persona` | A name off the roster is a recoverable `ToolReturned(failed=True)` naming every available sub-agent, not an aborted run. |
| `delegate-cannot-read-a-denied-secret` | `denied_patterns` stops a delegate reading `.env`, the child exhausts its zero tool retries, and the value never reaches the parent's response. |
| `delegate-budget-steers-rather-than-aborts` | The fourth call past `max_calls=3` returns a steering message as an ordinary success, and the run still reaches `AssistantResponded`. |

Two things the harness needed:

* `EvalEvent` gained `result`, carrying the already-truncated `ToolReturned.result`. This
  reverses step 5 of Phase 4 in [the tool-use design](20260819-pydantic-evals-tool-use-design.md),
  and deliberately: a steered delegation returns an ordinary success string, so without the
  result text the budget case asserts nothing that `max_calls=99` would not also satisfy.
  The payload stays bounded because the event boundary already truncated it.
* Three evaluators in `evals/evaluators.py`. `ToolOutcomes` asserts the ordered
  `ToolReturned.failed` flags, which is the only thing separating a delegation that ran from
  one the harness refused. `ToolResultsContain` asserts a substring per result, with `null`
  skipping a position. `OutputExcludes` is the leak check `Contains` cannot express.
  `TURN_EVALUATORS` is now the one registry the CLI and the tests both load, so a dataset
  cannot resolve different evaluator names in each.

`delegate_task`'s `task` argument is free-form, so the cases use the builtin
`ArgumentCorrectness` in its default subset mode and pin only `agent_name`.
`NormalizedArgumentCorrectness` demands equality across every key and does not fit.

Not covered here: that a delegate holds no write tool. The eval harness discards the
temporary workspace and `EvalTurn` does not expose it, and against a live provider the child
cannot call a tool absent from its schema. `tests/test_delegation.py` asserts the toolset
directly instead.

## Sources

- [`src/corvid_harness/agent.py`](../src/corvid_harness/agent.py)
- [`src/corvid_harness/skills/delegation.py`](../src/corvid_harness/skills/delegation.py)
- [`src/corvid_harness/skills/delegated_repo.py`](../src/corvid_harness/skills/delegated_repo.py)
- [`src/corvid_harness/skills/personas.py`](../src/corvid_harness/skills/personas.py)
- [`docs/20260821-session-coordinator-design.md`](20260821-session-coordinator-design.md)
- [`docs/20260815-paper-to-implementation-workflow.md`](20260815-paper-to-implementation-workflow.md)
- `pydantic_ai_harness/subagents/README.md` (0.18.1, installed)
- `pydantic_ai_harness/filesystem/README.md` (0.18.1, installed)
- [Multi-agent applications](https://ai.pydantic.dev/multi-agent-applications/)

## Follow-up

`SubAgents(event_stream_handler=...)` is forwarded to every child run and receives the child's
own `RunContext`. That is the seam that would make a delegated run replayable, replacing the
single `_log.info` that is all the log holds today. It needs a registered event and a decision
about payload truncation, so it is a design change to the spine rather than a swap, and it is
deliberately out of this sequence.
