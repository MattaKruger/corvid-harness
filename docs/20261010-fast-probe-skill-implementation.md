# Fast-Probe Skill — Implementation Spec

**Status:** Implementation plan
**Date:** 2026-10-10
**Spec:** `docs/20261010-fast-probe-skill-design.md`

## Goal

Add a **fast_probe** system skill — a single tool that takes hypothesized code and validates
it against the workspace. The tool accepts a `mode` discriminator (`syntax`, `type_check`,
`test`, `import_resolve`), a `snippet` or `file` to validate, and returns a structured JSON
result with `valid`, `stage`, `output`, `errors`, `warnings`, and `duration_ms`.

The skill is deterministic — zero LLM calls. It replaces the ad-hoc pattern where the agent
chains `write_file` + `run_command("uv run ty check ...")` + `run_command("uv run pytest ...")`
with a single, structured tool call.

## Design constraints

- **One tool, one `SKILL.md`, one `skill.py`.** The `mode` discriminator dispatches to the
  correct validation logic internally. This keeps the temp-file lifecycle, edit/revert
  orchestration, and result envelope in one place — not duplicated across four nearly-identical
  skill directories.
- **No new event types.** The probe returns a structured JSON string. It does not publish
  events, update the context map, or write to the blackboard. It is a pure validation tool.
- **No new model calls.** The probe is deterministic. Every mode is a pure function or a
  bounded subprocess call.
- **Temp files live in `_probe_temp/` under the workspace root.** They are cleaned up on
  `finally`, not just on success. The temp directory places files inside the workspace tree
  so `ty` picks up the workspace's `pyproject.toml`, `.venv`, and type stubs via normal
  project discovery.
- **`test` mode applies edits transiently.** The original file is hashed before write and
  restored from that hash after the test run. If the probe crashes mid-flight, the next probe
  call detects and cleans up stale restore markers.
- **`syntax` mode uses `ast.parse` — no subprocess.** Fastest mode. Sub-millisecond for
  typical snippets.
- **`import_resolve` mode uses `sys.path` resolution + AST — no subprocess.** Checks module
  existence and name exports. Does not import the module.
- **No mutation of the workspace outside the temp directory.** `test` mode is the exception
  (edits an existing file), but always restores the original.
- **Type-check command:** `uv run ty check --no-progress --output-format concise <path>`.
  The `--output-format concise` flag produces one-line-per-diagnostic output in the format
  `file:line:col: severity[rule] message`, which is simpler to parse than the default verbose
  output with context bubbles and annotations.

## File map

| File | Responsibility |
|---|---|
| `src/corvid_harness/skills/system_skills/fast_probe/SKILL.md` | Tool manifest — name, description, parameters (mode, snippet, file, test_path), type: skill |
| `src/corvid_harness/skills/system_skills/fast_probe/skill.py` | `execute(ctx, arguments)` — dispatch by mode, temp-file lifecycle, structured result |
| `src/corvid_harness/skills/system_skills/fast_probe/_temp.py` | Temp-file helpers: `write_temp`, `safe_restore`, `cleanup_temp_dir` |
| `src/corvid_harness/skills/system_skills/fast_probe/_ty_check.py` | `ty` output parser: parse concise-format CLI diagnostics into structured `{file, line, col, rule, severity, message}` dicts |
| `tests/test_fast_probe.py` | Unit + integration tests for all modes, temp lifecycle, `ty` parsing |
| `evals/datasets/fast-probe.yaml` | (Deferred — Phase 4) evaluation cases |

No changes to: `events/`, `context_map.py`, `config.py`, `agent.py`, `deps.py`, or any
existing skill.

## Contracts

### Input schema (SKILL.md parameters)

```yaml
parameters:
  type: object
  properties:
    mode:
      type: string
      enum: [syntax, type_check, test, import_resolve]
      description: >-
        What to validate. `syntax` — is the code valid Python? (ast.parse, no subprocess).
        `type_check` — does the code pass `ty check`? (subprocess). `test` — do the tests
        pass with this code applied? (subprocess, edit/revert lifecycle). `import_resolve` —
        would this import resolve at runtime? (sys.path walk, no subprocess).
    snippet:
      type: string
      description: >-
        The code snippet to validate. Required unless `file` is provided. For `syntax` and
        `type_check` modes, this is standalone code written to a temp file. For `test` mode,
        this is the new full content of the file specified by `file`. For `import_resolve`
        mode, this is the import statement or dotted module path.
    file:
      type: string
      description: >-
        Path to an existing file to validate. Required for `test` mode and as an alternative
        to `snippet` for `type_check` mode. For `test` mode, `snippet` replaces this file's
        content, tests run, and the original is restored.
    test_path:
      type: string
      description: >-
        Required for `test` mode. The test path to run (file or test name). Must be specified
        — full-suite runs are too expensive for a probe.
  required: [mode]
```

At least one of `snippet` or `file` is required. `test_path` is required when `mode=test`.

### Result envelope

The `execute()` function returns a JSON string matching this shape:

```python
{
    "valid": bool,
    "stage": "syntax" | "type_check" | "test" | "import_resolve",
    "output": str,          # human-readable output (stdout/stderr from the tool)
    "errors": [str],        # structured error messages, empty on success
    "warnings": [str],      # warnings that didn't block validation
    "duration_ms": float    # wall-clock time for the probe
}
```

### Error contract

A probe that cannot execute (file not found, invalid arguments, `ty` not available) returns
`{"valid": false, "errors": ["..."], ...}` — a valid structured result, not an exception. The
agent decides what to do with it.

### Temp-file lifecycle (`_temp.py`)

```python
import uuid
from pathlib import Path

_PROBE_TEMP = "_probe_temp"


def _temp_dir(workspace: Path) -> Path:
    """Return the temp directory, creating it if needed."""
    tmp = workspace / _PROBE_TEMP
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def write_temp(workspace: Path, snippet: str, suffix: str = ".py") -> Path:
    """Write snippet to a unique temp file under _probe_temp/. Returns the path."""
    tmp = _temp_dir(workspace)
    name = f"probe_{uuid.uuid4().hex}{suffix}"
    path = tmp / name
    path.write_text(snippet, encoding="utf-8")
    return path


def read_file_content(path: Path) -> tuple[str, str]:
    """Read a file's content and return (content, sha256_hex)."""
    content = path.read_text(encoding="utf-8")
    import hashlib
    digest = hashlib.sha256(content.encode()).hexdigest()
    return content, digest


def safe_restore(path: Path, original: str) -> None:
    """Write `original` back to `path`. Raises on failure — caller must ensure
    the file is in a valid state."""
    path.write_text(original, encoding="utf-8")


def cleanup_temp_dir(workspace: Path) -> None:
    """Remove _probe_temp/ and all contents."""
    tmp = workspace / _PROBE_TEMP
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)


def cleanup_temp_file(path: Path) -> None:
    """Remove a single temp file. No-op if already gone."""
    if path.exists():
        path.unlink(missing_ok=True)
```

### `ty` output parser (`_ty_check.py`)

`ty` in `--output-format concise` mode produces diagnostics in this format:

```
/path/to/file.py:line:col: severity[rule]: message
```

For example:
```
/tmp/_probe_test_ty6.py:1:10: error[invalid-assignment]: Object of type `Literal["hello"]` is not assignable to `int`
```

The parser converts each diagnostic line into a structured dict:

```python
import re

_DIAG_LINE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s+"
    r"(?P<severity>error|warning|information|note)\[(?P<rule>[^\]]+)\]:\s+(?P<message>.+)$"
)


def parse_ty_check_output(text: str) -> list[dict[str, str]]:
    """Parse `ty check --output-format concise` output into diagnostic dicts.
    
    Each dict has keys: file, line, col, severity, rule, message.
    Returns empty list when there are no diagnostics.
    """
    diagnostics: list[dict[str, str]] = []
    for line in text.splitlines():
        m = _DIAG_LINE.match(line)
        if m:
            diagnostics.append(m.groupdict())
    return diagnostics
```

The return of `parse_ty_check_output` feeds into the result envelope:
- Diagnostics with severity `error` → `errors` list.
- Diagnostics with severity `warning`/`information`/`note` → `warnings` list.
- The `output` field preserves the raw CLI text for the agent to read.

### Execution patterns per mode

**`syntax` mode:**

```python
import ast
import time

def _probe_syntax(snippet: str) -> dict:
    start = time.monotonic()
    try:
        ast.parse(snippet)
        elapsed = (time.monotonic() - start) * 1000
        return {"valid": True, "stage": "syntax", "output": "Syntax is valid.",
                "errors": [], "warnings": [], "duration_ms": elapsed}
    except SyntaxError as e:
        elapsed = (time.monotonic() - start) * 1000
        msg = f"Line {e.lineno}: {e.msg}"
        if e.text:
            msg += f" ({e.text.strip()})"
        return {"valid": False, "stage": "syntax", "output": msg,
                "errors": [msg], "warnings": [], "duration_ms": elapsed}
```

Pure function. No subprocess. No temp file. Returns a dict that the `execute()` dispatcher
serializes to JSON.

**`import_resolve` mode:**

```python
import sys
import importlib.util
from pathlib import Path

def _probe_import_resolve(snippet: str, workspace: Path) -> dict:
    start = time.monotonic()
    snippet = snippet.strip()
    
    # Normalise: handle both "import X" and "from X import Y" forms
    module_name = snippet
    name = None
    if snippet.startswith("from ") and " import " in snippet:
        parts = snippet.split()
        # from X import Y → module=X, name=Y
        module_name = parts[1]
        name = parts[3] if len(parts) > 3 else None
    elif snippet.startswith("import "):
        module_name = snippet.split()[1].split(".")[0]
    
    # Check stdlib
    if hasattr(sys, 'stdlib_module_names') and module_name in sys.stdlib_module_names:
        elapsed = (time.monotonic() - start) * 1000
        return {"valid": True, "stage": "import_resolve",
                "output": f"{module_name!r} is a stdlib module.",
                "errors": [], "warnings": [], "duration_ms": elapsed}
    
    # Check workspace
    module_path = module_name.replace(".", "/")
    candidates = [
        workspace / f"{module_path}.py",
        workspace / module_path / "__init__.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            if name:
                names = _top_level_names(candidate)
                if name not in names:
                    elapsed = (time.monotonic() - start) * 1000
                    return {"valid": False, "stage": "import_resolve",
                            "output": f"Module {module_name!r} has no attribute {name!r}.",
                            "errors": [f"Module {module_name!r} has no attribute {name!r}."],
                            "warnings": [], "duration_ms": elapsed}
            elapsed = (time.monotonic() - start) * 1000
            rel = candidate.relative_to(workspace)
            return {"valid": True, "stage": "import_resolve",
                    "output": f"{module_name!r} resolves to {rel}.",
                    "errors": [], "warnings": [], "duration_ms": elapsed}
    
    # Check installed packages
    spec = importlib.util.find_spec(module_name.split(".")[0])
    if spec is not None:
        elapsed = (time.monotonic() - start) * 1000
        return {"valid": True, "stage": "import_resolve",
                "output": f"{module_name!r} resolves as a third-party package.",
                "errors": [], "warnings": [], "duration_ms": elapsed}
    
    elapsed = (time.monotonic() - start) * 1000
    return {"valid": False, "stage": "import_resolve",
            "output": f"No module named {module_name!r}.",
            "errors": [f"No module named {module_name!r}."],
            "warnings": [], "duration_ms": elapsed}


def _top_level_names(filepath: Path) -> set[str]:
    """Return the set of top-level names defined in a Python file."""
    try:
        tree = ast.parse(filepath.read_text(encoding="utf-8"))
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names
```

**`type_check` mode:**

```python
import time
from pathlib import Path
from typing import Any

from ._temp import write_temp, cleanup_temp_file
from ._ty_check import parse_ty_check_output

async def _probe_type_check(snippet: str, file: str | None,
                            workspace: Path, run_command: Any) -> dict:
    start = time.monotonic()
    temp_path: Path | None = None
    
    try:
        if file:
            filepath = workspace / file
            if not filepath.exists():
                return {"valid": False, "stage": "type_check",
                        "output": f"File not found: {file}.",
                        "errors": [f"File not found: {file}."],
                        "warnings": [], "duration_ms": 0}
            target = filepath
        else:
            temp_path = write_temp(workspace, snippet)
            target = temp_path
        
        result = await run_command(
            f"uv run ty check --no-progress --output-format concise {target}"
        )
        stdout = result.stdout if result else ""
        diagnostics = parse_ty_check_output(stdout)
        
        errors = [d["message"] for d in diagnostics if d["severity"] == "error"]
        warnings = [
            d["message"] for d in diagnostics
            if d["severity"] in ("warning", "information", "note")
        ]
        
        elapsed = (time.monotonic() - start) * 1000
        is_valid = len(errors) == 0
        return {"valid": is_valid, "stage": "type_check",
                "output": stdout,
                "errors": errors, "warnings": warnings, "duration_ms": elapsed}
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)
```

**`test` mode:**

```python
import time
from pathlib import Path
from typing import Any

from ._temp import read_file_content, safe_restore

async def _probe_test(snippet: str, file: str, test_path: str,
                      workspace: Path, run_command: Any) -> dict:
    start = time.monotonic()
    filepath = workspace / file
    
    if not filepath.exists():
        return {"valid": False, "stage": "test",
                "output": f"File not found: {file}.",
                "errors": [f"File not found: {file}."],
                "warnings": [], "duration_ms": 0}
    
    # Read original and hash it for restore
    original, _ = read_file_content(filepath)
    
    try:
        # Apply edit
        filepath.write_text(snippet, encoding="utf-8")
        
        # Run tests
        test_cmd = f"uv run pytest {test_path} -x --no-header -q"
        test_result = await run_command(test_cmd)
        
        elapsed = (time.monotonic() - start) * 1000
        is_valid = getattr(test_result, 'returncode', 0) == 0
        
        return {"valid": is_valid, "stage": "test",
                "output": getattr(test_result, 'stdout', "") or "",
                "errors": [] if is_valid else ["Tests failed (see output)."],
                "warnings": [], "duration_ms": elapsed}
    finally:
        # Always restore original
        safe_restore(filepath, original)
```

## Lifecycle integration

### In `skill.py` `execute()`

```python
from __future__ import annotations

import json
import logging
from typing import Any

from corvid_harness.skills import SkillContext

from ._temp import write_temp, cleanup_temp_file
from ._ty_check import parse_ty_check_output
from . import _temp, _ty_check

_log = logging.getLogger(__name__)


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Validate hypothesized code against the workspace."""
    mode = str(arguments.get("mode") or "").strip()
    snippet = str(arguments.get("snippet") or "").strip()
    file = str(arguments.get("file") or "").strip()
    test_path = str(arguments.get("test_path") or "").strip()
    
    if not mode:
        return json.dumps({"valid": False, "stage": mode,
                           "output": "mode is required (syntax|type_check|test|import_resolve).",
                           "errors": ["mode is required."], "warnings": [], "duration_ms": 0})
    
    if not snippet and not file:
        return json.dumps({"valid": False, "stage": mode,
                           "output": "Either snippet or file is required.",
                           "errors": ["Either snippet or file is required."],
                           "warnings": [], "duration_ms": 0})
    
    workspace = ctx.workspace
    
    try:
        if mode == "syntax":
            result = _probe_syntax(snippet)
        elif mode == "import_resolve":
            result = _probe_import_resolve(snippet or file, workspace)
        elif mode == "type_check":
            result = await _probe_type_check(
                snippet, file or None, workspace, ctx.run_command
            )
        elif mode == "test":
            if not file or not test_path:
                return json.dumps({"valid": False, "stage": mode,
                                   "output": "test mode requires both file and test_path.",
                                   "errors": ["test mode requires both file and test_path."],
                                   "warnings": [], "duration_ms": 0})
            result = await _probe_test(
                snippet, file, test_path, workspace, ctx.run_command
            )
        else:
            result = {"valid": False, "stage": mode,
                      "output": f"Unknown mode: {mode}.",
                      "errors": [f"Unknown mode: {mode}."],
                      "warnings": [], "duration_ms": 0}
    except Exception as exc:
        _log.warning("fast_probe %s failed: %s", mode, exc)
        result = {"valid": False, "stage": mode,
                  "output": f"{type(exc).__name__}: {exc}",
                  "errors": [f"{type(exc).__name__}: {exc}"],
                  "warnings": [], "duration_ms": 0}
    
    return json.dumps(result)
```

### On error

All errors are returned as structured results, not raised as exceptions. The `execute()` outer
try/except catches unexpected failures (e.g., `PermissionError` on temp file write) and
converts them to the same structured format.

### On cleanup

Temp files are cleaned up in `finally` blocks within each mode function. The `_probe_temp/`
directory persists between calls (avoiding repeated `mkdir`), but individual temp files are
removed after each probe completes. A full `cleanup_temp_dir()` call is available but not
invoked automatically — the agent may call `run_command("rm -rf _probe_temp")` if it wants
to purge accumulated temp files between sessions.

## Test plan

All tests go in `tests/test_fast_probe.py`. Pure-function tests run without the skill harness.
Integration tests (subprocess modes) use the skill harness with `FunctionModel` or actual
subprocess calls against the workspace.

### Group 1: Syntax mode (pure function, no harness)

1. **`test_syntax_valid_statement`** — `"x = 1"` returns `valid=True`.
2. **`test_syntax_valid_function_def`** — `"def foo(): pass"` returns `valid=True`.
3. **`test_syntax_valid_class_def`** — A simple class definition returns `valid=True`.
4. **`test_syntax_valid_import`** — `"import os"` returns `valid=True`.
5. **`test_syntax_invalid_syntax_error`** — `"x = "` returns `valid=False` with an error
   containing the line number.
6. **`test_syntax_invalid_unclosed_bracket`** — `"x = [1, 2"` returns `valid=False`.
7. **`test_syntax_empty_string`** — `""` returns `valid=False`.
8. **`test_syntax_whitespace_only`** — `"   "` returns `valid=False`.
9. **`test_syntax_error_message_includes_text`** — The error message includes the offending
   source line text when available.
10. **`test_syntax_type_annotation_valid`** — `"x: int = 1"` returns `valid=True` (syntax
    only, not type-checking).

### Group 2: Import-resolve mode (pure function, no harness)

11. **`test_import_resolve_stdlib`** — `"os"` resolves to stdlib.
12. **`test_import_resolve_stdlib_with_name`** — `"from os import path"` resolves with name.
13. **`test_import_resolve_workspace`** — `"corvid_harness.skills"` resolves to workspace module.
14. **`test_import_resolve_workspace_with_name`** — `"from corvid_harness.skills import
    SkillContext"` resolves.
15. **`test_import_resolve_nonexistent_module`** — `"nonexistent_module_xyz"` returns
    `valid=False`.
16. **`test_import_resolve_nonexistent_name`** — `"from os import nonexistent_name"` returns
    `valid=False`.
17. **`test_import_resolve_third_party`** — `"pydantic"` (or another installed dep) resolves.
18. **`test_import_resolve_import_statement`** — `"import os"` (full import statement, not
    just module name) resolves.
19. **`test_import_resolve_from_import_statement`** — `"from pathlib import Path"` resolves.
20. **`test_import_resolve_empty_string`** — `""` returns `valid=False`.
21. **`test_import_resolve_workspace_submodule`** — `"corvid_harness.skills.manifest"` resolves
    to a submodule file.

### Group 3: Temp-file lifecycle (pure function, temp directory)

22. **`test_write_temp_creates_file`** — `write_temp(workspace, "x = 1")` creates a `.py` file
    under `_probe_temp/` with the given content.
23. **`test_write_temp_unique_names`** — Two calls produce different filenames.
24. **`test_cleanup_temp_file_removes`** — After `cleanup_temp_file(path)`, the file no longer
    exists.
25. **`test_cleanup_temp_file_missing_is_noop`** — Calling `cleanup_temp_file` on a
    non-existent path does not raise.
26. **`test_read_file_content_returns_content_and_hash`** — `read_file_content` returns
    `(content, sha256_hex)` where `content` matches the file and the hash is a 64-char hex
    string.
27. **`test_safe_restore_writes_original`** — After `safe_restore(path, original)`, the file
    content matches `original`.
28. **`test_cleanup_temp_dir_removes_all`** — After `cleanup_temp_dir(workspace)`, the
    `_probe_temp/` directory no longer exists.

### Group 4: `ty` output parser (pure function, no harness)

29. **`test_parse_ty_check_output_no_diagnostics`** — Empty string returns empty list.
30. **`test_parse_ty_check_output_error`** — A single error line parses into `{"file": ...,
    "line": ..., "col": ..., "severity": "error", "rule": ..., "message": ...}`.
31. **`test_parse_ty_check_output_warning`** — A warning line parses with `"severity":
    "warning"`.
32. **`test_parse_ty_check_output_information`** — An information line parses with `"severity":
    "information"`.
33. **`test_parse_ty_check_output_note`** — A note line parses with `"severity": "note"`.
34. **`test_parse_ty_check_output_multiple_diagnostics`** — Multiple lines produce multiple
    dicts.
35. **`test_parse_ty_check_output_non_diagnostic_lines`** — Lines that don't match the pattern
    are silently ignored (`All checks passed!`, blank lines, summary line, etc.).
36. **`test_parse_ty_check_output_realistic`** — A realistic `ty` output block (e.g., from a
    known type error) parses correctly.

### Group 5: Type-check mode integration (subprocess, uses workspace)

37. **`test_type_check_valid_snippet`** — `"x: int = 1"` returns `valid=True` with no errors.
38. **`test_type_check_invalid_snippet`** — `"x: int = 'hello'"` returns `valid=False` with
    at least one error in the errors list.
39. **`test_type_check_file_mode`** — Passing an existing workspace file via `file` parameter
    type-checks the file directly (no temp file).
40. **`test_type_check_file_not_found`** — A non-existent file path returns `valid=False` with
    a file-not-found error.
41. **`test_type_check_temp_cleanup`** — After a type-check probe, no temp files remain.
42. **`test_type_check_snippet_with_workspace_import`** — A snippet that imports a workspace
    module resolves imports correctly (temp file is under the workspace root).

### Group 6: Test mode integration (subprocess, edit/revert lifecycle)

43. **`test_test_valid_edit_passes`** — Apply a no-op edit (identical content) to an existing
    test file, run the test, verify it passes.
44. **`test_test_invalid_edit_fails`** — Apply an edit that breaks a test (e.g., comment out
    the assertion), verify the test fails.
45. **`test_test_restores_original_after_pass`** — After a passing test, the original file
    content is restored (hash matches).
46. **`test_test_restores_original_after_fail`** — After a failing test, the original file
    content is restored (hash matches).
47. **`test_test_file_not_found`** — A non-existent file returns `valid=False`.
48. **`test_test_missing_test_path`** — Missing `test_path` returns `valid=False`.
49. **`test_test_no_mutation_leftover_on_error`** — If the test command itself fails (not the
    test), the original file is still restored.

### Group 7: Integration with skill harness

50. **`test_fast_probe_skill_roundtrip_syntax`** — Call `fast_probe` through the skill harness
    with `mode=syntax` and a valid snippet. Verify the returned JSON is parseable and has the
    expected keys.
51. **`test_fast_probe_skill_roundtrip_import_resolve`** — Same for `mode=import_resolve`.
52. **`test_fast_probe_skill_roundtrip_type_check`** — Same for `mode=type_check`.
53. **`test_fast_probe_skill_result_format`** — Verify the result dict always contains `valid`,
    `stage`, `output`, `errors`, `warnings`, `duration_ms`.
54. **`test_fast_probe_skill_unknown_mode`** — An invalid mode returns `valid=False` with an
    appropriate error.
55. **`test_fast_probe_skill_missing_snippet_and_file`** — No snippet and no file returns
    `valid=False`.

### Group 8: Existing behaviour preserved

56. **Existing skill tests pass** — No changes to any existing skill, so all existing tests
    must pass unchanged.
57. **Full test suite passes** — `uv run pytest -q` reports no regressions.

## Implementation tasks

### Task 1: Create skill directory and SKILL.md

**Files:** `src/corvid_harness/skills/system_skills/fast_probe/SKILL.md`

- [ ] **Step 1:** Create `src/corvid_harness/skills/system_skills/fast_probe/` directory.
- [ ] **Step 2:** Write `SKILL.md` with frontmatter: `name: fast_probe`, `type: skill`,
      `auto_invokable: true`, `parameters:` with `mode` (enum), `snippet`, `file`, `test_path`.
- [ ] **Step 3:** Write the body (purpose, when to use, when not to use, examples).
- [ ] **Step 4:** Verify the skill is discovered by the registry (run the agent with
      `load_capability("skills")` and check the catalog).

### Task 2: Implement temp-file helpers

**Files:** `src/corvid_harness/skills/system_skills/fast_probe/_temp.py`

- [ ] **Step 1:** Implement `write_temp(workspace, snippet, suffix=".py")` — creates
      `_probe_temp/` if needed, writes snippet to a `uuid4`-named file, returns `Path`.
- [ ] **Step 2:** Implement `read_file_content(path)` — returns `(content, sha256_hex)`.
- [ ] **Step 3:** Implement `safe_restore(path, original)` — writes back original content.
- [ ] **Step 4:** Implement `cleanup_temp_dir(workspace)` — removes `_probe_temp/` via
      `shutil.rmtree`.
- [ ] **Step 5:** Implement `cleanup_temp_file(path)` — removes a single file, no-op if gone.
- [ ] **Step 6:** Write Group 3 tests (temp-file lifecycle). Run and pass.

### Task 3: Implement `ty` output parser

**Files:** `src/corvid_harness/skills/system_skills/fast_probe/_ty_check.py`

- [ ] **Step 1:** Write the regex `_DIAG_LINE` matching `ty check --output-format concise`
      diagnostic format: `file:line:col: severity[rule]: message`.
- [ ] **Step 2:** Implement `parse_ty_check_output(text)` — parse CLI text into
      `list[dict[str, str]]`.
- [ ] **Step 3:** Write Group 4 tests (`ty` parser). Run and pass.

### Task 4: Implement syntax and import-resolve modes

**Files:** `src/corvid_harness/skills/system_skills/fast_probe/skill.py`

- [ ] **Step 1:** Implement `_probe_syntax(snippet)` — pure function using `ast.parse`.
- [ ] **Step 2:** Implement `_probe_import_resolve(snippet, workspace)` — sys.path walk,
      module resolution, name export check.
- [ ] **Step 3:** Wire the `execute()` dispatcher with `mode` dispatch, argument validation,
      and the outer try/except.
- [ ] **Step 4:** Write Groups 1 and 2 tests (syntax + import-resolve). Run and pass.

### Task 5: Implement type-check mode

**Files:** `src/corvid_harness/skills/system_skills/fast_probe/skill.py`

- [ ] **Step 1:** Implement `_probe_type_check(snippet, file, workspace, run_command)` —
      temp-file lifecycle, `ty` execution with `--output-format concise`, output parsing.
- [ ] **Step 2:** Wire `type_check` dispatch case in `execute()`.
- [ ] **Step 3:** Write Group 5 tests (type-check integration). Run and pass.

### Task 6: Implement test mode

**Files:** `src/corvid_harness/skills/system_skills/fast_probe/skill.py`

- [ ] **Step 1:** Implement `_probe_test(snippet, file, test_path, workspace, run_command)` —
      read/hash original, apply edit, run pytest, restore original.
- [ ] **Step 2:** Wire `test` dispatch case in `execute()`.
- [ ] **Step 3:** Write Group 6 tests (test mode integration). Run and pass.

### Task 7: Integration and full-suite verification

- [ ] **Step 1:** Write Group 7 tests (skill harness roundtrip).
- [ ] **Step 2:** Write Group 8 regression checks.
- [ ] **Step 3:** Run: `uv run pytest tests/test_fast_probe.py -q`
- [ ] **Step 4:** Run: `uv run pytest -q` (full suite, no regressions)
- [ ] **Step 5:** Run: `uv run ruff check . && uv run ty check src`

## Completion criteria

- All Groups 1–8 tests pass.
- Full test suite passes: `uv run pytest -q`.
- Ruff and `ty` pass: `uv run ruff check . && uv run ty check src`.
- The `fast_probe` tool appears in the skill catalog after `load_capability("skills")`.
- No changes to any existing file outside the `fast_probe/` directory.
- Temp files are never left behind after a probe (verified by test).
- Test-mode edits are always reverted (verified by test).