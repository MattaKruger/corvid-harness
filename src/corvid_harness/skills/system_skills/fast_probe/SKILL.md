---
name: fast_probe
description: >
  Validate hypothesized code against the workspace — syntax-check, type-check,
  run tests, or resolve an import — in a single structured call. Returns
  {"valid": bool, "stage": str, "output": str, "errors": [...], "warnings": [...],
  "duration_ms": float}. Deterministic — zero LLM calls.
type: skill
auto_invokable: true
parameters:
  type: object
  properties:
    mode:
      type: string
      enum: [syntax, type_check, test, import_resolve]
      description: >
        What to validate. `syntax` — is the code valid Python? Uses ast.parse, no
        subprocess. `type_check` — does the code pass ``ty check``? Writes to a temp file
        under the workspace, runs `uv run ty check`, parses diagnostics. `test` — do
        the tests pass with this code applied? Applies snippet as a full-file edit to
        `file`, runs `uv run pytest test_path`, restores the original. `import_resolve` —
        would an import resolve at runtime? Walks sys.path and checks module exports
        via AST, no subprocess.
    snippet:
      type: string
      description: >
        The code snippet to validate. Required unless `file` is provided. For `syntax`
        and `type_check` modes, this is standalone code written to a temp file. For
        `test` mode, this is the new full content of the file specified by `file`. For
        `import_resolve` mode, this is the import statement or dotted module path.
    file:
      type: string
      description: >
        Path to an existing workspace file to validate. Required for `test` mode and
        as an alternative to `snippet` for `type_check` mode. In `test` mode the file
        is temporarily overwritten with `snippet`, tests run, and the original is restored.
    test_path:
      type: string
      description: >
        Required for `test` mode. The test path (file or test name) to run, e.g.
        "tests/test_fast_probe.py::test_syntax_valid_statement". Must be specified —
        full-suite runs are too expensive for a probe.
  required: [mode]
entrypoint: {module: skill, function: execute}
permissions: {state: read_only}
aliases:
  - validate_code
  - code_probe
---

# Fast-Probe

Validate hypothesized code against the workspace in a single deterministic call.

## When to Use

- You have a code snippet and want to confirm it is syntactically valid Python (`syntax`).
- You have a function or class and want to check it type-checks against the workspace's
  type stubs and configuration (`type_check`).
- You are about to edit a file and want to confirm the change does not break existing
  tests (`test`).
- You want to know whether an import statement would resolve at runtime without actually
  importing the module (`import_resolve`).

## When Not to Use

- **Large snippets.** The probe is designed for focused validation — a function, a class, a
  single import. Type-checking a 2000-line snippet will be slow (ty traces the full
  import graph). Use `write_file` + `run_command("uv run ty check ...")` for large files.
- **Full test suite runs.** The probe requires an explicit `test_path`. If you want to run
  the full suite, use `run_command("uv run pytest")` directly.
- **Linting.** The probe does not have a `lint` mode. Use `run_command("uv run ruff check ...")`
  for style feedback.

## Arguments

- **mode** (required): One of `syntax`, `type_check`, `test`, `import_resolve`.
- **snippet** (required unless `file` is provided): The code to validate.
- **file** (optional): Path to an existing file. Required for `test` mode.
- **test_path** (required for `test` mode): The test to run.

## Returns

A JSON string matching this shape:

```json
{
  "valid": true,
  "stage": "type_check",
  "output": "No type errors found.",
  "errors": [],
  "warnings": [],
  "duration_ms": 342.1
}
```

On failure:

```json
{
  "valid": false,
  "stage": "type_check",
  "output": "...pyright output...",
  "errors": [
    "Cannot access attribute 'title' on type 'SkillManifest' (did you mean 'name'?)",
    "Expression of type 'str' cannot be assigned to return type 'int'"
  ],
  "warnings": [],
  "duration_ms": 410.8
}
```

## Examples

```python
# Syntax-check a function definition
await fast_probe(ctx, mode="syntax", snippet="def foo(x: str) -> int: return x")

# Type-check a snippet (writes to temp file, runs ty check, cleans up)
await fast_probe(ctx, mode="type_check", snippet="x: int = 'hello'")

# Test that an edit doesn't break existing tests (restores original after)
await fast_probe(ctx, mode="test",
    snippet="def foo(x: int) -> int: return x * 2",
    file="src/example.py",
    test_path="tests/test_example.py")

# Check whether an import resolves
await fast_probe(ctx, mode="import_resolve",
    snippet="from corvid_harness.skills import SkillContext")
```

## How It Works

The `execute()` function dispatches on `mode`:

1. **`syntax`** — calls `ast.parse(snippet)`. Fastest mode — no subprocess, no temp file.
2. **`import_resolve`** — walks `sys.path` from the workspace environment, checks module
   file existence, and optionally checks name exports via AST. Pure Python, no subprocess.
3. **`type_check`** — writes `snippet` to a temp file under `_probe_temp/` in the workspace,
   runs `uv run ty check --no-progress --output-format concise <temp_file>`, parses the CLI
   output into structured diagnostics, and cleans up the temp file.
4. **`test`** — hashes the original `file`, writes `snippet` as its new content, runs
   `uv run pytest <test_path> -x --no-header -q`, restores the original file from the hash,
   and returns pass/fail with pytest output.

All errors (including unexpected crashes) are returned as structured results — never raised
as exceptions. The result is always a JSON string the agent can parse and act on.