"""Tests for the fast_probe system skill.

Groups:
1. Syntax mode (pure function, no harness)
2. Import-resolve mode (pure function, no harness)
3. Temp-file lifecycle (temp directory, no harness)
4. ``ty check`` output parser (pure function, no harness)
5. Type-check mode integration (subprocess, uses workspace)
6. Test mode integration (subprocess, edit/revert lifecycle)
7. Skill discovery and manifest
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from corvid_harness.skills import SkillContext, SkillRegistry
from corvid_harness.skills.system_skills.fast_probe._temp import (
    cleanup_temp_dir,
    cleanup_temp_file,
    read_file_content,
    safe_restore,
    temp_dir,
    write_temp,
)
from corvid_harness.skills.system_skills.fast_probe._ty_check import (
    parse_ty_check_output,
    partition_diagnostics,
)
from corvid_harness.skills.system_skills.fast_probe.skill import (
    _probe_import_resolve,
    _probe_syntax,
    execute,
)

# ===================================================================
# Group 1 — Syntax mode
# ===================================================================

class TestSyntaxMode:
    """``_probe_syntax`` is a pure function — no harness, no subprocess."""

    def test_valid_statement(self):
        result = json.loads(_probe_syntax("x = 1"))
        assert result["valid"] is True
        assert result["stage"] == "syntax"
        assert len(result["errors"]) == 0

    def test_valid_function_def(self):
        result = json.loads(_probe_syntax("def foo(): pass"))
        assert result["valid"] is True

    def test_valid_class_def(self):
        result = json.loads(_probe_syntax("class Foo:\n    pass"))
        assert result["valid"] is True

    def test_valid_import(self):
        result = json.loads(_probe_syntax("import os"))
        assert result["valid"] is True

    def test_valid_type_annotation(self):
        result = json.loads(_probe_syntax("x: int = 1"))
        assert result["valid"] is True

    def test_invalid_syntax_error(self):
        result = json.loads(_probe_syntax("x = "))
        assert result["valid"] is False
        assert len(result["errors"]) >= 1
        assert "Line " in result["errors"][0]

    def test_invalid_unclosed_bracket(self):
        result = json.loads(_probe_syntax("x = [1, 2"))
        assert result["valid"] is False

    def test_empty_string(self):
        result = json.loads(_probe_syntax(""))
        assert result["valid"] is False
        assert len(result["errors"]) >= 1

    def test_whitespace_only(self):
        result = json.loads(_probe_syntax("   "))
        assert result["valid"] is False

    def test_error_message_includes_line_number(self):
        result = json.loads(_probe_syntax("def foo(\n  pass"))
        assert result["valid"] is False
        # The error should reference at least one line number
        assert any("Line " in e for e in result["errors"])

    def test_duration_ms_is_non_negative(self):
        result = json.loads(_probe_syntax("x = 1"))
        assert result["duration_ms"] >= 0


# ===================================================================
# Group 2 — Import-resolve mode
# ===================================================================

class TestImportResolveMode:
    """``_probe_import_resolve`` is a pure function — no harness, no subprocess."""

    def test_stdlib(self, tmp_path: Path):
        result = json.loads(_probe_import_resolve("os", tmp_path))
        assert result["valid"] is True
        assert result["stage"] == "import_resolve"

    def test_stdlib_with_name(self, tmp_path: Path):
        result = json.loads(_probe_import_resolve("from os import path", tmp_path))
        assert result["valid"] is True

    def test_workspace_module(self, tmp_path: Path):
        """Create a fake workspace module and verify it resolves."""
        mod_dir = tmp_path / "mypackage"
        mod_dir.mkdir()
        (mod_dir / "__init__.py").write_text("X = 1\n")
        result = json.loads(_probe_import_resolve("mypackage", tmp_path))
        assert result["valid"] is True

    def test_workspace_module_with_name(self, tmp_path: Path):
        mod_dir = tmp_path / "mypackage"
        mod_dir.mkdir()
        (mod_dir / "__init__.py").write_text("MY_CONST = 42\n")
        result = json.loads(_probe_import_resolve("from mypackage import MY_CONST", tmp_path))
        assert result["valid"] is True

    def test_workspace_module_missing_name(self, tmp_path: Path):
        mod_dir = tmp_path / "mypackage"
        mod_dir.mkdir()
        (mod_dir / "__init__.py").write_text("X = 1\n")
        result = json.loads(_probe_import_resolve("from mypackage import Y", tmp_path))
        assert result["valid"] is False
        assert "has no attribute" in result["errors"][0]

    def test_nonexistent_module(self, tmp_path: Path):
        result = json.loads(_probe_import_resolve("nonexistent_module_xyz", tmp_path))
        assert result["valid"] is False
        assert "No module named" in result["errors"][0]

    def test_nonexistent_name(self, tmp_path: Path):
        result = json.loads(
            _probe_import_resolve("from os import nonexistent_name", tmp_path)
        )
        assert result["valid"] is False

    def test_import_statement(self, tmp_path: Path):
        result = json.loads(_probe_import_resolve("import os", tmp_path))
        assert result["valid"] is True

    def test_from_import_statement(self, tmp_path: Path):
        result = json.loads(_probe_import_resolve("from pathlib import Path", tmp_path))
        assert result["valid"] is True

    def test_empty_string(self, tmp_path: Path):
        result = json.loads(_probe_import_resolve("", tmp_path))
        assert result["valid"] is False

    def test_workspace_submodule(self, tmp_path: Path):
        mod_dir = tmp_path / "mypackage"
        mod_dir.mkdir()
        (mod_dir / "__init__.py").write_text("")
        (mod_dir / "sub.py").write_text("SUB = 1\n")
        result = json.loads(_probe_import_resolve("mypackage.sub", tmp_path))
        assert result["valid"] is True


# ===================================================================
# Group 3 — Temp-file lifecycle
# ===================================================================

class TestTempLifecycle:
    """Temp-file helpers are pure functions — no harness needed."""

    def test_write_temp_creates_file(self, tmp_path: Path):
        path = write_temp(tmp_path, "x = 1")
        assert path.exists()
        assert path.read_text(encoding="utf-8") == "x = 1"
        assert path.suffix == ".py"

    def test_write_temp_unique_names(self, tmp_path: Path):
        a = write_temp(tmp_path, "x = 1")
        b = write_temp(tmp_path, "y = 2")
        assert a.name != b.name

    def test_cleanup_temp_file_removes(self, tmp_path: Path):
        path = write_temp(tmp_path, "x = 1")
        assert path.exists()
        cleanup_temp_file(path)
        assert not path.exists()

    def test_cleanup_temp_file_missing_is_noop(self, tmp_path: Path):
        path = tmp_path / "_probe_temp" / "ghost.py"
        cleanup_temp_file(path)  # should not raise

    def test_read_file_content_returns_content_and_hash(self, tmp_path: Path):
        path = write_temp(tmp_path, "hello")
        content, digest = read_file_content(path)
        assert content == "hello"
        assert len(digest) == 64  # sha256 hex
        import hashlib
        assert digest == hashlib.sha256(b"hello").hexdigest()

    def test_safe_restore_writes_original(self, tmp_path: Path):
        path = write_temp(tmp_path, "original")
        safe_restore(path, "new content")
        assert path.read_text(encoding="utf-8") == "new content"
        safe_restore(path, "original")
        assert path.read_text(encoding="utf-8") == "original"

    def test_cleanup_temp_dir_removes_all(self, tmp_path: Path):
        write_temp(tmp_path, "a")
        write_temp(tmp_path, "b")
        assert (tmp_path / "_probe_temp").exists()
        cleanup_temp_dir(tmp_path)
        assert not (tmp_path / "_probe_temp").exists()

    def test_temp_dir_creates_dir(self, tmp_path: Path):
        d = temp_dir(tmp_path)
        assert d.exists()
        assert d.name == "_probe_temp"

    def test_write_temp_inside_workspace(self, tmp_path: Path):
        path = write_temp(tmp_path, "x = 1")
        # Verify it's inside the workspace tree
        path.relative_to(tmp_path)  # should not raise


# ===================================================================
# Group 4 — ``ty check`` output parser
# ===================================================================

class TestTyCheckParser:
    """``parse_ty_check_output`` is a pure function — no harness."""

    def test_no_diagnostics(self):
        assert parse_ty_check_output("") == []
        assert parse_ty_check_output("All checks passed!") == []
        assert parse_ty_check_output("Found 0 diagnostics") == []

    def test_single_error(self):
        text = "/home/user/project/src/main.py:10:5: error[invalid-assignment] Cannot assign to 'int'"
        diags = parse_ty_check_output(text)
        assert len(diags) == 1
        assert diags[0]["file"].endswith("main.py")
        assert diags[0]["line"] == "10"
        assert diags[0]["col"] == "5"
        assert diags[0]["severity"] == "error"
        assert diags[0]["rule"] == "invalid-assignment"
        assert "Cannot assign" in diags[0]["message"]

    def test_warning(self):
        text = "/path/file.py:5:1: warning[unused-import] Redefinition of 'x'"
        diags = parse_ty_check_output(text)
        assert len(diags) == 1
        assert diags[0]["severity"] == "warning"
        assert diags[0]["rule"] == "unused-import"

    def test_information(self):
        text = "/path/file.py:3:1: information[type] Type of 'x' is 'int'"
        diags = parse_ty_check_output(text)
        assert len(diags) == 1
        assert diags[0]["severity"] == "information"

    def test_note(self):
        text = "/path/file.py:5:1: note[import] Import from `collections.abc`"
        diags = parse_ty_check_output(text)
        assert len(diags) == 1
        assert diags[0]["severity"] == "note"

    def test_multiple_diagnostics(self):
        text = (
            "/a.py:1:1: error[first] First\n"
            "/b.py:2:2: warning[second] Second\n"
            "/c.py:3:3: note[third] Third\n"
        )
        diags = parse_ty_check_output(text)
        assert len(diags) == 3

    def test_non_diagnostic_lines_ignored(self):
        text = (
            "ty 0.1.0\n"
            "/a.py:1:1: error[thing] Thing\n"
            "Found 1 diagnostic\n"
        )
        diags = parse_ty_check_output(text)
        assert len(diags) == 1
        assert diags[0]["message"] == "Thing"

    def test_realistic_output(self):
        text = (
            "/workspace/_probe_temp/probe_abc123.py:3:7: error[invalid-assignment] "
            "Object of type `Literal['hello']` is not assignable to `int`\n"
            "/workspace/_probe_temp/probe_abc123.py:5:1: warning[unused-import] "
            "'x' is not accessed\n"
        )
        diags = parse_ty_check_output(text)
        assert len(diags) == 2
        assert diags[0]["severity"] == "error"
        assert diags[0]["rule"] == "invalid-assignment"
        assert diags[1]["severity"] == "warning"
        assert diags[1]["rule"] == "unused-import"

    def test_partition_diagnostics(self):
        diags = [
            {"file": "a.py", "line": "1", "col": "1", "severity": "error", "rule": "e1", "message": "E1"},
            {"file": "b.py", "line": "2", "col": "2", "severity": "warning", "rule": "w1", "message": "W1"},
            {"file": "c.py", "line": "3", "col": "3", "severity": "information", "rule": "i1", "message": "I1"},
            {"file": "d.py", "line": "4", "col": "4", "severity": "note", "rule": "n1", "message": "N1"},
        ]
        errors, warnings = partition_diagnostics(diags)
        assert errors == ["E1"]
        assert warnings == ["W1", "I1", "N1"]

    def test_partition_no_diagnostics(self):
        errors, warnings = partition_diagnostics([])
        assert errors == []
        assert warnings == []


# ===================================================================
# Helpers
# ===================================================================

def _has_uv() -> bool:
    """Check whether ``uv`` is available on PATH."""
    import shutil
    return shutil.which("uv") is not None


# ===================================================================
# Group 5 — Type-check mode (integration, subprocess)
# ===================================================================

class TestTypeCheckModeIntegration:
    """Type-check mode writes temp files and runs ``ty check``."""

    @pytest.mark.skipif(
        not _has_uv(),
        reason="uv is not available in this environment",
    )
    async def test_type_check_valid_snippet(self, skill_ctx):
        ctx, _ = skill_ctx
        result = json.loads(
            await execute(ctx, {"mode": "type_check", "snippet": "x: int = 1"})
        )
        assert result["valid"] is True, f"Expected valid, got: {result}"
        assert result["stage"] == "type_check"

    @pytest.mark.skipif(
        not _has_uv(),
        reason="uv is not available in this environment",
    )
    async def test_type_check_invalid_snippet(self, skill_ctx):
        ctx, _ = skill_ctx
        result = json.loads(
            await execute(ctx, {"mode": "type_check", "snippet": "x: int = 'hello'"})
        )
        assert result["valid"] is False
        assert len(result["errors"]) >= 1

    def test_type_check_file_not_found(self, skill_ctx):
        ctx, sync_execute = skill_ctx
        result = json.loads(
            sync_execute(
                execute, {"mode": "type_check", "file": "nonexistent_file.py"}
            )
        )
        assert result["valid"] is False
        assert "File not found" in result["errors"][0]

    @pytest.mark.skipif(
        not _has_uv(),
        reason="uv is not available in this environment",
    )
    async def test_type_check_temp_cleanup(self, skill_ctx):
        ctx, _ = skill_ctx
        temp_dir_path = Path(ctx.workspace) / "_probe_temp"
        # Count files before
        before = set(temp_dir_path.iterdir()) if temp_dir_path.exists() else set()
        await execute(ctx, {"mode": "type_check", "snippet": "x: int = 1"})
        after = set(temp_dir_path.iterdir()) if temp_dir_path.exists() else set()
        # No new files should remain after cleanup
        assert after == before, f"Temp files leaked: {after - before}"


# ===================================================================
# Group 6 — Test mode (integration, subprocess)
# ===================================================================

class TestTestModeIntegration:
    """Test mode applies an edit, runs pytest, and restores the original."""

    @pytest.mark.skipif(
        not _has_uv(),
        reason="uv is not available in this environment",
    )
    async def test_test_no_mutation_leftover(self, skill_ctx):
        ctx, _ = skill_ctx
        """After a test probe, the target file must match its original content."""
        # Pick a real test file from the workspace
        test_file = self._find_test_file(Path(ctx.workspace))
        if not test_file:
            pytest.skip("No suitable test file found in workspace")
        original = test_file.read_text(encoding="utf-8")
        _ = await execute(
            ctx,
            {
                "mode": "test",
                "file": str(test_file.relative_to(Path(ctx.workspace))),
                "snippet": original,  # identity edit
                "test_path": "passes",
            },
        )
        assert test_file.read_text(encoding="utf-8") == original, "File was mutated"

    @staticmethod
    def _find_test_file(workspace: Path) -> Path | None:
        """Return a small test file to use for test-mode probes."""
        candidates = [
            workspace / "tests/test_skills.py",
            workspace / "tests/test_logging.py",
            workspace / "tests/test_blackboard.py",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None


# ===================================================================
# Group 7 — Skill discovery and manifest
# ===================================================================

class TestSkillDiscovery:
    """The fast_probe skill is discovered and resolved correctly."""

    def test_manifest_resolves(self, deps_from_tmp: Any):
        """The skill resolves from the system-skills root via the registry."""
        manifest = deps_from_tmp.skills.resolve("fast_probe")
        assert manifest.name == "fast_probe"
        assert manifest.type == "skill"
        assert manifest.entrypoint == ("skill", "execute")

    def test_appears_in_catalog(self, deps_from_tmp: Any):
        """The skill appears in the catalog text."""
        catalog = deps_from_tmp.skills.catalog_text()
        assert "fast_probe" in catalog
        assert "syntax" in catalog or "validate" in catalog

    def test_resolves_by_alias(self, deps_from_tmp: Any):
        """The skill resolves by its aliases."""
        manifest = deps_from_tmp.skills.resolve("validate_code")
        assert manifest.name == "fast_probe"
        manifest2 = deps_from_tmp.skills.resolve("code_probe")
        assert manifest2.name == "fast_probe"

    def test_result_format(self, skill_ctx):
        ctx, sync_execute = skill_ctx
        """The result always contains the expected keys."""
        result = json.loads(
            sync_execute(execute, {"mode": "syntax", "snippet": "x = 1"})
        )
        for key in ("valid", "stage", "output", "errors", "warnings", "duration_ms"):
            assert key in result, f"Missing key: {key}"

    def test_unknown_mode(self, skill_ctx):
        ctx, sync_execute = skill_ctx
        result = json.loads(
            sync_execute(execute, {"mode": "unknown_mode", "snippet": "x = 1"})
        )
        assert result["valid"] is False
        assert "Unknown mode" in result["errors"][0]

    def test_missing_snippet_and_file(self, skill_ctx):
        ctx, sync_execute = skill_ctx
        result = json.loads(
            sync_execute(execute, {"mode": "syntax"})
        )
        assert result["valid"] is False
        assert "Either snippet or file is required" in result["errors"][0]

    def test_missing_mode(self, skill_ctx):
        ctx, sync_execute = skill_ctx
        result = json.loads(
            sync_execute(execute, {"snippet": "x = 1"})
        )
        assert result["valid"] is False
        assert "mode is required" in result["errors"][0]


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def deps_from_tmp(tmp_path: Path):
    """Build a minimal Deps with a SkillRegistry that discovers the fast_probe skill.

    This skips the full agent harness and builds just enough to resolve manifests.
    """
    from dataclasses import dataclass, field

    from corvid_harness.skills import SkillRegistry

    # Discover from the package's system-skills root (where fast_probe now lives)
    sys_skills = Path(__file__).resolve().parents[1] / "src" / "corvid_harness" / "skills" / "system_skills"

    # Create a minimal Deps-like object with just what we need
    reg = SkillRegistry(roots=[sys_skills] if sys_skills.is_dir() else [])
    reg.discover()

    @dataclass
    class _FakeDeps:
        workspace: Any = tmp_path
        skills: SkillRegistry = field(default_factory=lambda: reg)

    return _FakeDeps()


@pytest.fixture
def skill_ctx(tmp_path: Path):
    """Build a minimal SkillContext for fast_probe tests.

    Uses a synchronous execute wrapper (``_sync_execute``) that callers in this
    module use for both sync and async execute calls via a simple run helper.
    """
    from unittest.mock import MagicMock

    sys_skills = Path(__file__).resolve().parents[1] / "src" / "corvid_harness" / "skills" / "system_skills"
    registry = SkillRegistry(roots=[sys_skills] if sys_skills.is_dir() else [])
    registry.discover()

    # Build SkillContext fields
    bus = MagicMock()
    state = MagicMock()
    blackboard = MagicMock()
    retrieval = MagicMock()

    ctx = SkillContext(
        workspace=tmp_path,
        bus=bus,
        state=state,
        skills=registry,
        run_id="test-run",
        skill_name="fast_probe",
        arguments={},
        blackboard=blackboard,
        retrieval=retrieval,
        doc_retrieval=retrieval,
    )

    import asyncio

    def sync_execute(func, args):
        async def _run():
            return await func(ctx, args)
        return asyncio.run(_run())

    return (ctx, sync_execute)