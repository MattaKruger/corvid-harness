# Type-Check Diagnostic Report

## Command

```text
just type-check
```

The recipe runs:

```text
uv run ty check src
```

## Result

The type check failed with exit code `1`.

- **58 diagnostics total**
- **57 errors**
- **1 warning**

## Findings

### Missing event `type` arguments

Concrete event constructors omit the required `type` argument in these locations:

- `src/deverino_v2/agent.py:74`
- `src/deverino_v2/agent.py:82`
- `src/deverino_v2/agent.py:95`
- `src/deverino_v2/agent.py:106`
- `src/deverino_v2/blackboard/agent_memory.py:144`
- `src/deverino_v2/blackboard/agent_memory.py:172`
- `src/deverino_v2/blackboard/memory.py:52`
- `src/deverino_v2/blackboard/state_repo.py:50`
- `src/deverino_v2/blackboard/state_repo.py:57`
- `src/deverino_v2/blackboard/state_repo.py:63`
- `src/deverino_v2/context_map.py:146`
- `src/deverino_v2/documents/ingest.py:273`
- `src/deverino_v2/documents/ingest.py:280`
- `src/deverino_v2/documents/ingest.py:286`
- `src/deverino_v2/documents/ingest.py:298`
- `src/deverino_v2/documents/ingest.py:322`
- `src/deverino_v2/documents/ingest.py:328`
- `src/deverino_v2/documents/ingest.py:350`
- `src/deverino_v2/documents/ingest.py:355`
- `src/deverino_v2/documents/ingest.py:362`
- `src/deverino_v2/prompts/enforcement.py:103`

### Event subtype narrowing

Handlers receive values inferred as `BaseEvent`, so subtype-specific attributes are unresolved:

- `src/deverino_v2/blackboard/agent_memory.py:218-236`
  - Memory fields such as `memory_id`, `stable_key`, `scope`, `kind`, `content`, `status`, and `superseded_by`.
- `src/deverino_v2/blackboard/memory.py:68`
  - `key` and `payload`.
- `src/deverino_v2/blackboard/state_repo.py:76-82`
  - `section`, `text`, `key`, `value`, and `summary`.
- `src/deverino_v2/context_map.py:103-112`
  - `observations` and `processed_through_offset`.
- `src/deverino_v2/context_map.py:172-180`
  - `failed`, `result`, `tool_name`, `section`, `text`, `key`, `value`, and `summary`.
- `src/deverino_v2/control/pause.py:67`
  - `failed`.
- `src/deverino_v2/events/projections.py:34`
  - `output`.

These errors indicate that event consumers need explicit subtype narrowing or more precise event-union typing.

### Other errors

- `src/deverino_v2/blackboard/permissions.py:70`
  - Invalid assignment to a dictionary typed with `Literal["none", "read", "read_write"]`; the assigned value is inferred as `str`.
- `src/deverino_v2/events/base.py:227`
  - `unique_observation_keys` has an invalid return type annotation using `ContextMapDistilled` as a variable type form.

### Warning

- `src/deverino_v2/skills/system_skills/search_papers/skill.py:63`
  - Redundant `cast`; `raw_mode` is already inferred as `Literal["bm25", "dense", "hybrid"]`.
  - Suggested change:

    ```python
    mode = raw_mode
    ```

## Recommended remediation order

1. Resolve the event model/API mismatch around the required `type` discriminator.
2. Add explicit event subtype narrowing or correct the event handler union annotations.
3. Fix the `permissions.py` literal assignment typing.
4. Correct the return annotation in `events/base.py`.
5. Remove the redundant cast in the search-papers skill.
6. Re-run `just type-check` and update this report with the new result.

## Source output

The raw command output is preserved in `type-check-diagnostic.txt`.
