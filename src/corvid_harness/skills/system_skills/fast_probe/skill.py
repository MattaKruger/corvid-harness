"""The fast_probe system skill — validate hypothesized code against the workspace.

Modes:
- ``syntax`` — ``ast.parse`` (pure stdlib, no subprocess).
- ``import_resolve`` — ``sys.path`` walk + AST name-check (no subprocess).
- ``type_check`` — temp-file write + ``uv run ty check`` + diagnostic parse.
- ``test`` — hash original file, apply edit, run ``uv run pytest``, restore original.

Every mode returns a JSON string matching the ``FastProbeResult`` envelope:
``{"valid": bool, "stage": str, "output": str, "errors": [...], "warnings": [...],
"duration_ms": float}``. All errors (including unexpected crashes) are converted
to this structured format — never raised.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from corvid_harness.skills import SkillContext

from ._temp import cleanup_temp_file, read_file_content, safe_restore, write_temp
from ._ty_check import parse_ty_check_output, partition_diagnostics

_log = logging.getLogger(__name__)

_MAX_OUTPUT_CHARS = 24_000


# ---------------------------------------------------------------------------
# Result builder helpers
# ---------------------------------------------------------------------------

def _result(
    valid: bool,
    stage: str,
    output: str = "",
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
    duration_ms: float = 0.0,
) -> str:
    """Build a JSON result string matching the FastProbeResult envelope."""
    if len(output) > _MAX_OUTPUT_CHARS:
        output = output[:_MAX_OUTPUT_CHARS - 1] + "…"
    return json.dumps(
        {
            "valid": valid,
            "stage": stage,
            "output": output,
            "errors": errors or [],
            "warnings": warnings or [],
            "duration_ms": round(duration_ms, 1),
        },
        ensure_ascii=False,
    )


def _error_result(stage: str, message: str) -> str:
    """Shorthand for a failed result with a single error and no output."""
    return _result(valid=False, stage=stage, output=message, errors=[message])


# ---------------------------------------------------------------------------
# Subprocess helper (matches semble_search pattern)
# ---------------------------------------------------------------------------

async def _run_command(cmd: list[str], *, cwd: Path, timeout: float = 60.0) -> str:
    """Run a command with no shell, returning bounded stdout+stderr as text."""
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        env=os.environ.copy(),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        return "[command timed out]"
    output = stdout.decode("utf-8", errors="replace")
    err = stderr.decode("utf-8", errors="replace")
    if err.strip():
        output += ("\n" if output else "") + f"[stderr]\n{err.strip()}"
    if process.returncode and process.returncode != 0:
        output += ("\n" if output else "") + f"[exited with code {process.returncode}]"
    return output


# ---------------------------------------------------------------------------
# Mode: syntax
# ---------------------------------------------------------------------------

def _probe_syntax(snippet: str) -> str:
    """Check whether *snippet* is syntactically valid Python via ``ast.parse``.

    Pure function — no subprocess, no temp file, no I/O.
    """
    start = time.monotonic()
    snippet = snippet.strip()
    if not snippet:
        elapsed = (time.monotonic() - start) * 1000
        return _result(False, "syntax", "Empty snippet.",
                       errors=["Empty snippet."], duration_ms=elapsed)
    try:
        ast.parse(snippet)
        elapsed = (time.monotonic() - start) * 1000
        return _result(True, "syntax", "Syntax is valid.", duration_ms=elapsed)
    except SyntaxError as e:
        elapsed = (time.monotonic() - start) * 1000
        msg = f"Line {e.lineno}: {e.msg}"
        if e.text:
            msg += f" ({e.text.strip()})"
        return _result(False, "syntax", msg, errors=[msg], duration_ms=elapsed)


# ---------------------------------------------------------------------------
# Mode: import_resolve
# ---------------------------------------------------------------------------

def _probe_import_resolve(snippet: str, workspace: Path) -> str:
    """Check whether an import statement or dotted path resolves at runtime.

    Supports ``"import X"``, ``"from X import Y"``, or bare dotted paths like
    ``"corvid_harness.skills"``. No subprocess — uses ``sys.path`` and AST.
    """
    start = time.monotonic()
    snippet = snippet.strip()
    if not snippet:
        elapsed = (time.monotonic() - start) * 1000
        return _result(False, "import_resolve", "Empty snippet.",
                       errors=["Empty snippet."], duration_ms=elapsed)

    module_name: str = snippet
    name: str | None = None

    if snippet.startswith("from ") and " import " in snippet:
        # "from X import Y" → module_name = X, name = Y
        parts = snippet.split()
        if len(parts) >= 4:
            module_name = parts[1]
            name = parts[3]
    elif snippet.startswith("import "):
        # "import X.Y.Z" → module_name = X.Y.Z (but check top-level package)
        module_name = snippet.split(None, 1)[1]

    # Check stdlib
    is_stdlib = False
    try:
        if module_name in sys.stdlib_module_names:  # type: ignore[attr-defined]
            is_stdlib = True
    except AttributeError:
        pass  # Python < 3.10 — skip stdlib check

    # If we have a name to check, we need to actually inspect the module's exports.
    # For stdlib modules we can't easily AST-scan, so we fall through to importlib.
    if is_stdlib and not name:
        elapsed = (time.monotonic() - start) * 1000
        return _result(True, "import_resolve",
                       f"{module_name!r} is a stdlib module.",
                       duration_ms=elapsed)

    # Check workspace (support dotted paths for submodules)
    dotted_path = module_name.replace(".", "/")
    candidates = [
        workspace / f"{dotted_path}.py",
        workspace / dotted_path / "__init__.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            if name:
                names = _top_level_names(candidate)
                if name not in names:
                    elapsed = (time.monotonic() - start) * 1000
                    return _result(
                        False, "import_resolve",
                        f"Module {module_name!r} has no attribute {name!r}.",
                        errors=[f"Module {module_name!r} has no attribute {name!r}."],
                        duration_ms=elapsed,
                    )
            elapsed = (time.monotonic() - start) * 1000
            rel = candidate.relative_to(workspace)
            return _result(True, "import_resolve",
                           f"{module_name!r} resolves to {rel}.",
                           duration_ms=elapsed)

    # Check installed packages via importlib
    top_level = module_name.split(".")[0]
    spec = importlib.util.find_spec(top_level)
    if spec is not None:
        # If we have a name to check, try to verify it via importlib
        if name:
            try:
                mod = importlib.import_module(module_name)
                if not hasattr(mod, name):
                    elapsed = (time.monotonic() - start) * 1000
                    return _result(
                        False, "import_resolve",
                        f"Module {module_name!r} has no attribute {name!r}.",
                        errors=[f"Module {module_name!r} has no attribute {name!r}."],
                        duration_ms=elapsed,
                    )
            except ImportError:
                pass  # Can't check — assume it resolves and let runtime decide
        elapsed = (time.monotonic() - start) * 1000
        return _result(True, "import_resolve",
                       f"{module_name!r} resolves as a third-party or stdlib package.",
                       duration_ms=elapsed)

    elapsed = (time.monotonic() - start) * 1000
    return _result(False, "import_resolve",
                   f"No module named {module_name!r}.",
                   errors=[f"No module named {module_name!r}."],
                   duration_ms=elapsed)


def _top_level_names(filepath: Path) -> set[str]:
    """Return the set of top-level names (functions, classes, assignments) in *filepath*."""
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


# ---------------------------------------------------------------------------
# Mode: type_check
# ---------------------------------------------------------------------------

async def _probe_type_check(
    snippet: str,
    file: str | None,
    workspace: Path,
) -> str:
    """Write *snippet* to a temp file, run ``ty check``, parse diagnostics, clean up."""
    start = time.monotonic()
    temp_path: Path | None = None

    try:
        if file:
            filepath = workspace / file
            if not filepath.exists():
                return _error_result("type_check", f"File not found: {file}.")
            target = str(filepath)
        else:
            temp_path = write_temp(workspace, snippet)
            target = str(temp_path)

        output = await _run_command(
            ["uv", "run", "ty", "check", "--no-progress", "--output-format", "concise", target],
            cwd=workspace,
            timeout=120.0,
        )
        diagnostics = parse_ty_check_output(output)
        errors, warnings = partition_diagnostics(diagnostics)

        elapsed = (time.monotonic() - start) * 1000
        is_valid = len(errors) == 0
        return _result(is_valid, "type_check", output,
                       errors=errors, warnings=warnings, duration_ms=elapsed)
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)


# ---------------------------------------------------------------------------
# Mode: test
# ---------------------------------------------------------------------------

async def _probe_test(
    snippet: str,
    file: str,
    test_path: str,
    workspace: Path,
) -> str:
    """Apply *snippet* to *file*, run pytest on *test_path*, restore original."""
    start = time.monotonic()
    filepath = workspace / file

    if not filepath.exists():
        return _error_result("test", f"File not found: {file}.")

    if not test_path.strip():
        return _error_result("test", "test_path is required for test mode.")

    original, _ = read_file_content(filepath)

    try:
        safe_restore(filepath, snippet)

        output = await _run_command(
            ["uv", "run", "pytest", test_path, "-x", "--no-header", "-q"],
            cwd=workspace,
            timeout=120.0,
        )
        passed_match = re.search(r"(\d+) passed", output)
        failed_match = re.search(r"(\d+) failed", output)
        errors_match = re.search(r"(\d+) error", output)

        n_passed = int(passed_match.group(1)) if passed_match else 0
        n_failed = int(failed_match.group(1)) if failed_match else 0
        n_errors = int(errors_match.group(1)) if errors_match else 0
        is_valid = n_failed == 0 and n_errors == 0 and n_passed > 0

        elapsed = (time.monotonic() - start) * 1000
        if is_valid:
            return _result(True, "test", output, duration_ms=elapsed)
        else:
            return _result(False, "test", output,
                           errors=["Tests failed (see output)."],
                           duration_ms=elapsed)
    finally:
        safe_restore(filepath, original)


# ---------------------------------------------------------------------------
# Execute dispatcher
# ---------------------------------------------------------------------------

async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Validate hypothesized code against the workspace.

    Dispatches on *mode* (syntax, type_check, test, import_resolve). Returns a JSON
    string matching the FastProbeResult envelope in all cases, including errors.
    """
    mode = str(arguments.get("mode") or "").strip()
    snippet = str(arguments.get("snippet") or "").strip()
    file = str(arguments.get("file") or "").strip()
    test_path = str(arguments.get("test_path") or "").strip()
    workspace = Path(ctx.workspace).resolve()

    if not mode:
        return _error_result("", "mode is required (syntax|type_check|test|import_resolve).")
    if not snippet and not file:
        return _error_result(mode, "Either snippet or file is required.")

    try:
        if mode == "syntax":
            return _probe_syntax(snippet)
        elif mode == "import_resolve":
            return _probe_import_resolve(snippet or file, workspace)
        elif mode == "type_check":
            return await _probe_type_check(snippet, file or None, workspace)
        elif mode == "test":
            if not file:
                return _error_result(mode, "test mode requires a file.")
            if not test_path:
                return _error_result(mode, "test mode requires test_path.")
            return await _probe_test(snippet, file, test_path, workspace)
        else:
            return _error_result(mode, f"Unknown mode: {mode}.")
    except BaseException as exc:  # noqa: BLE001
        # All errors are converted to structured results — never raised.
        _log.warning("fast_probe %s failed with exception: %s", mode, exc)
        return _error_result(mode, f"{type(exc).__name__}: {exc}")


__all__ = ["execute"]