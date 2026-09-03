# Fast-Probe Skill — Design

**Status:** Proposal
**Date:** 2026-10-10
**Reference:** Evictor implementation spec pattern (`docs/20261010-context-map-evictor-implementation.md`)

## Summary

Add a **fast-probe skill** that takes hypothesized code and validates it against the
workspace — type-checking, running tests, catching syntax errors, checking imports — all
without the agent having to manually orchestrate shell commands and parse their output. The
skill is a single tool that accepts code snippets and a validation target, runs the check
deterministically, and returns structured results.

This is the counterpart to the Evictor: where the Evictor is a deterministic stage in the
context-map pipeline that enforces budgets, a fast-probe is a deterministic tool that
enforces code validity. Both sit at the boundary between the agent's reasoning loop and the
workspace, providing fast, reliable checks that the agent can act on without guessing.

## What a "probe" is

A probe is a single-shot validation of hypothesized code against the live workspace. The
agent has an idea about what code might work, but instead of writing it blindly and
discovering problems in the next `uv run`, it asks the probe:

> "Here's a function. Would it type-check? Would it import? Would the existing tests still pass?"

The probe runs the check and returns:
- `{"valid": true, "output": "..."}` — it works.
- `{"valid": false, "errors": [...], "stage": "type_check"}` — it failed at a specific stage with specific errors the agent can correct.

### What a probe is *not*

- Not an LLM call. Probes are deterministic — `subprocess`, `ast.parse`, `sys.path` resolution.
- Not a sandbox. Probes run in the workspace. They import the workspace's modules, run the
  workspace's type checker, execute the workspace's test suite. This is their strength (they
  catch real errors) and their constraint (they mutate nothing).
- Not a general-purpose shell. The probe's command templates are fixed and parameterized
  only at safe points. The agent does not control the shell — it controls the code to
  validate and the validation mode.

### Why this skill is needed

Currently, when an agent hypothesizes code, it must:

1. Write the code to a temp file (via `write_file`).
2. Run `uv run ty check <file>` to type-check.
3. Read and parse the output.
4. Run `uv run pytest -xvs <test_file>` to test.
5. Read and parse the output.
6. Maybe clean up the temp file.

That's 3–6 tool calls, fragile output parsing, and a temp file to manage. A probe does it in
**one call** with structured, parseable results.

## Existing implementation and boundary

### What exists today

The harness provides `run_command` which gives the agent full shell access. The agent can
already type-check, test, lint, and compile — but it has to orchestrate those steps manually.

The test suite and type checker are already configured:
- `uv run ty check src/` — type checking (via pyproject.toml config)
- `uv run pytest tests/` — test running (via pyproject.toml config)
- `uv run ruff check .` — linting

The agent uses these today in ad-hoc patterns. There is no structured probe tool.

### What doesn't exist

- No tool that accepts a code snippet and validates it in one call.
- No structured error reporting (the agent parses CLI output text).
- No "here's a function, does the type checker accept it?" without writing a temp file.
- No "here's an edit to an existing file, do the tests still pass?" without manually staging
  the edit, running tests, and reverting.

## Decision

Adopt a single **fast_probe** tool (one `SKILL.md`, one `skill.py`) that accepts a validation
target and code snippet(s), runs the check, and returns structured results. The tool has
four modes:

| Mode | What it validates | How |
|---|---|---|
| `type_check` | Does the code type-check? | Writes to temp file, runs `ty check`, cleans up |
| `test` | Do the tests pass with this code? | Applies edit, runs `pytest`, reverts edit |
| `syntax` | Is the code valid Python? | `ast.parse` — no subprocess, pure stdlib |
| `import_resolve` | Would this import work at runtime? | Checks `sys.path`, module resolution, name exports |

### Why one tool, not separate tools per mode

These modes share:
- The same temp-file management logic.
- The same edit-apply/revert lifecycle.
- The same structured-result envelope.
- The same error-reporting format.

A single tool with a `mode` discriminator keeps the common machinery in one place, and the
agent chooses the mode with a string argument — the same pattern the Evictor uses internally
(`tag` as a discriminator, not a separate tool per tag).

### Constraint: write-only temp files, no mutation

The probe:
- **Writes temp files** for standalone code snippets (type-check, syntax).
- **Does NOT write to the workspace.** For `test` mode, it simulates the edit in-memory or
  uses a temp copy — but does not leave artifacts.
- **Cleans up after itself.** Temp files are removed before return.

This follows the workspace's existing temp-file discipline (no skill should leave write
artifacts in the workspace).

### Dead-end detection

When a probe fails, the agent receives structured errors it can act on:
- `"errors": ["/tmp/_probe_temp/abc.py:1:10: error[invalid-assignment] Object of type Literal['hello'] is not assignable to int"]`
- `"stage": "type_check"`

The agent can correct the code and re-probe. A failed probe is not a dead end — it's
feedback with the same structure each time, so the agent can parse it and iterate.

## Contracts

### FastProbeInput

```python
class FastProbeInput(TypedDict, total=False):
    mode: Literal["type_check", "test", "syntax", "import_resolve"]
    # The code snippet to validate.
    snippet: str
    # Optional: path to an existing file to validate (instead of a snippet).
    file: str
    # For test mode: which test to run (file or test name). Required for test mode.
    test_path: str
```

At least one of `snippet` or `file` is required.

### FastProbeResult

```python
class FastProbeResult(TypedDict):
    valid: bool
    stage: Literal["syntax", "type_check", "test", "import_resolve"]
    output: str  # Human-readable output (stdout/stderr from the tool)
    errors: list[str]  # Structured error messages, empty on success
    warnings: list[str]  # Warnings that didn't block validation
    duration_ms: float  # Wall-clock time for the probe
```

### Probe modes in detail

**`syntax`** — Fastest mode. No subprocess. Uses `ast.parse(snippet)`.

```python
# Pseudocode
try:
    ast.parse(snippet)
    return {"valid": True, "stage": "syntax", "errors": [], ...}
except SyntaxError as e:
    return {"valid": False, "stage": "syntax",
            "errors": [f"Line {e.lineno}: {e.msg}"], ...}
```

Use case: the agent has a code snippet and wants to confirm it's syntactically valid before
using it anywhere. Sub-millisecond for typical snippets.

**`type_check`** — Writes `snippet` to a temp `.py` file (or uses `file` directly), runs
`uv run ty check --no-progress --output-format concise <temp_file>`, parses the output into
structured errors.

The snippet is written into a temp file that imports from the workspace (so `from
corvid_harness.skills import SkillContext` resolves). The temp file sits inside the workspace
tree to ensure `ty` picks up the workspace's `pyproject.toml`, `.venv`, and type stubs.

```python
# temp file written to <workspace>/_probe_temp/probe_<uuid>.py
with open(temp_path, "w") as f:
    f.write(snippet)
result = await run_command(f"uv run ty check --no-progress --output-format concise {temp_path}")
cleanup(temp_path)
# Parse result.stdout for ty diagnostics
```

The `--output-format concise` flag makes `ty` output one line per diagnostic in the
format `/path/file.py:line:col: error[rule-name] message`, which is simple to parse.

**`test`** — For validating that a change to an existing file doesn't break tests. The
`file` parameter specifies the target file, `snippet` is the new content (full file replace
for simplicity — granular edit application is too fragile for a probe). The probe:

1. Reads the original file content (hash it for restore).
2. Writes `snippet` to the file.
3. Runs `uv run pytest <test_path> -x --no-header -q`.
4. Restores the original content from the hash.
5. Returns pass/fail with structured error output.

This is the highest-risk mode (mutates the workspace temporarily) and may need a
`preview_only` flag that just reports what *would* be tested without actually writing.

**`import_resolve`** — Checks whether an import would resolve at runtime without actually
importing it. Walks `sys.path` from the workspace's Python environment, checks file
existence, and optionally checks name exports via AST.

```python
module_path = _resolve_dotted(module_name, workspace_python_path)
if module_path is None:
    return {"valid": False, "errors": [f"No module named {module_name!r}"], ...}
if name:
    names_in_module = _top_level_names(module_path)
    if name not in names_in_module:
        return {"valid": False, "errors": [f"Module {module_name!r} has no attribute {name!r}"], ...}
```

## Rejected alternatives

### Per-probe tools (separate `SKILL.md` per mode)

Rejected. The four modes share temp-file lifecycle, result envelope, and edit/revert
orchestration. Splitting them would duplicate lifecycle code across four `skill.py` files
and require the agent to learn four tool schemas instead of one.

### Sandboxed execution (Docker, sub-interpreter)

Rejected. Running the type checker and test suite in the workspace is the whole point — they
need the workspace's dependencies, `pyproject.toml`, and import paths to give correct
results. A sandbox would lose all of that and produce false positives/negatives.

### Full `uv run pytest` without a `test_path` requirement

Rejected. Running the full test suite on every probe would take minutes. The caller must
specify which test or test file to run.

### Mutable edits (apply-and-leave)

Rejected. The probe must not leave artifacts. `test` mode restores the original file from a
hash. If the agent wants to persist an edit, it uses `write_file` or `edit_file` explicitly.

## Risks and settled decisions

1. **Temp file collisions.** Multiple concurrent probes writing to `_probe_temp/` could clash.
   Use `uuid4` for filenames. Clean up on `finally`, not just on success.

2. **Ty version mismatches.** The probe runs the workspace's `uv run ty check`, so it uses
   whatever version `uv.lock` pins. This is correct — the probe should validate against the
   workspace's toolchain, not a hardcoded version.

3. **Test mode mutates the workspace.** The edit is applied, tests run, then reverted. If the
   process crashes between write and restore, the workspace is left dirty. Mitigation: write a
   restore-hash file alongside the edit, and the first call on next session detects and
   cleans up stale restore markers. Acceptable for now — the window is milliseconds.

4. **Large snippet in `type_check` mode.** Type-checking a snippet that imports half the
   workspace will be slow (`ty` traces the full import graph). The agent is expected to
   probe small, focused snippets — the function body, not the whole module. If the agent
   probes a 2000-line snippet, it gets what it deserves.

5. **No `compile` mode.** Python compilation (`py_compile`) adds nothing over `ast.parse` for
   catching errors — both catch syntax errors, neither catch type errors. `syntax` mode covers
   the compile step implicitly.

6. **No `lint` mode.** Linting (ruff) is useful but introduces opinionated formatting rules
   that aren't the probe's job. The agent can call `run_command("uv run ruff check .")` if it
   wants lint feedback. This keeps the probe focused on correctness, not style.

## File map

| File | Responsibility |
|---|---|
| `src/corvid_harness/skills/system_skills/fast_probe/SKILL.md` | Tool manifest (name, description, parameters, type: skill) |
| `src/corvid_harness/skills/system_skills/fast_probe/skill.py` | `execute(ctx, arguments)` — dispatch by mode, temp file lifecycle, structured result |
| `src/corvid_harness/skills/system_skills/fast_probe/_ty_check.py` | `ty` output parser: parse CLI output into structured `{file, line, col, rule, message}` dicts |
| `src/corvid_harness/skills/system_skills/fast_probe/_temp.py` | Temp file lifecycle: `write_temp`, `safe_restore`, `cleanup_temp_dir` |
| `tests/test_fast_probe.py` | Contract tests for `_ty_check` parser, `_temp` lifecycle, all probe modes |
| `evals/datasets/fast-probe.yaml` | (Deferred) evaluation cases |

No changes to: `events/`, `context_map.py`, `config.py`, `agent.py`, `deps.py`.

## Verification plan

### Syntax mode tests

- `"x = 1"` returns `valid=True`.
- `"x = "` returns `valid=False` with error containing line number.
- Empty string returns `valid=False`.
- A valid class definition with methods passes syntax check.

### Import-resolve mode tests

- `import os` resolves to stdlib.
- `from corvid_harness.skills import SkillContext` resolves to workspace.
- `import nonexistent_module_xyz` returns `valid=False`.
- `from os import path` resolves with name.
- `from os import nonexistent_name` returns `valid=False`.

### Type-check mode tests

- `"x: int = 1"` passes `ty check` on a temp file.
- `"x: int = 'hello'"` fails `ty check` with a type-error diagnostic.
- Passing an existing file via `file` parameter type-checks the file directly.
- Temp files are cleaned up after probe.

### Test mode tests

- Apply-edits-revert lifecycle on an existing test file passes (no-op edit).
- Apply an edit that breaks a test, verify it's caught, verify the original is restored.
- After both passing and failing probes, the target file's hash matches the original.
- Missing `test_path` returns `valid=False`.

### Evaluation (deferred)

Add evaluation cases once the probe is live, measuring:

- **`probe-vs-manual-type-check`** — Agent asked "does `def foo(x: str) -> int: return x`
  type-check?" Resolves with 1 probe call vs. 3+ manual tool calls. Measure tool calls and
  wall time.
- **`probe-vs-manual-syntax`** — Same comparison for syntax validation.
- **`probe-regression-detect`** — Agent asked "does changing `x` to `y` in this test file
  break the test?" Probe detects regression in 1 call vs. manual orchestration.

## Implementation phases

### Phase 1: Core probe infrastructure

1. Create `src/corvid_harness/skills/system_skills/fast_probe/` directory.
2. Write `SKILL.md` with `mode` discriminator, `snippet`/`file` parameters.
3. Implement `_temp.py` — `write_temp`, `safe_restore`, `cleanup_temp_dir`.
4. Implement `skill.py` `execute()` dispatcher — mode dispatch, temp file lifecycle skeleton,
   result serialization.
5. Implement `syntax` mode — pure `ast.parse`, no subprocess.
6. Implement `import_resolve` mode — `sys.path` walk, module resolution, name check.
7. Write unit tests for `syntax` and `import_resolve` modes.

### Phase 2: Type-check probe

1. Implement `_ty_check.py` — run `uv run ty check --no-progress --output-format concise <temp_file>`,
   parse output into structured diagnostics.
2. Wire `type_check` mode in `execute()`.
3. Write unit tests for type-check (`_ty_check` parser + integration).

### Phase 3: Test probe

1. Implement apply-edit → run-test → revert lifecycle in `test` mode.
2. Add restore-hash safety (crash recovery).
3. Write unit tests for test mode.

### Phase 4: Polish and evaluation

1. Add `preview_only` flag for `test` mode (report what would be tested without writing).
2. Add evaluation cases.
3. Run full test suite: `uv run pytest -q`, `uv run ruff check .`, `uv run ty check src`.

## Relationship to the Evictor pattern

The Evictor implementation spec establishes a template: **design constraints → file map →
contracts → lifecycle integration → test plan → implementation tasks**. This document follows
that same structure, adapted for a skill (not a pipeline stage).

## Completion criteria

- Phase 1 passes: `syntax` and `import_resolve` modes work, unit tests pass.
- Phase 2 passes: `type_check` mode works, `ty` output parses correctly, unit tests pass.
- Phase 3 passes: `test` mode works, edit/revert lifecycle has no leaks, unit tests pass.
- Full test suite passes: `uv run pytest -q`.
- Ruff and `ty` pass: `uv run ruff check . && uv run ty check src`.