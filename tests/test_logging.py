"""File logging setup.

Covers what the TUI crash needed: a file handler under ``<workspace>/corvid-harness/logs/``,
idempotent reconfiguration, and environment overrides.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import pytest

from corvid_harness import log as log_mod


@pytest.fixture(autouse=True)
def _reset_logging():
    """Isolate each test: clear the module cache + any handler we attached."""
    saved_path = log_mod._configured_path
    logger = logging.getLogger("corvid_harness")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    yield
    for h in logger.handlers:
        with contextlib.suppress(Exception):
            h.close()
    logger.handlers = saved_handlers
    logger.setLevel(saved_level)
    logger.propagate = saved_propagate
    log_mod._configured_path = saved_path


def test_configure_logging_writes_to_workspace_log(tmp_path: Path):
    """configure_logging writes a record to <workspace>/corvid-harness/logs/corvid-harness.log."""
    path = log_mod.configure_logging(tmp_path)
    assert path == tmp_path / "corvid-harness" / "logs" / "corvid-harness.log"
    assert path.parent.is_dir()

    logging.getLogger("corvid_harness.skills.test_thing").info("hello from a child logger")

    # Flush the file handler so the write is visible.
    for h in logging.getLogger("corvid_harness").handlers:
        h.flush()
    text = path.read_text(encoding="utf-8")
    assert "hello from a child logger" in text
    assert "logging configured" in text  # the bootstrap line configure_logging emits


def test_configure_logging_is_idempotent(tmp_path: Path):
    """A second call returns the same path and does not add a second handler."""
    p1 = log_mod.configure_logging(tmp_path)
    before = len(logging.getLogger("corvid_harness").handlers)
    p2 = log_mod.configure_logging(tmp_path)
    after = len(logging.getLogger("corvid_harness").handlers)
    assert p1 == p2
    assert before == after == 1


def test_configure_logging_respects_env_path(tmp_path: Path, monkeypatch):
    """CORVID_HARNESS_LOG_FILE overrides the workspace default; CORVID_HARNESS_LOG_LEVEL sets level."""
    custom = tmp_path / "custom" / "other.log"
    monkeypatch.setenv("CORVID_HARNESS_LOG_FILE", str(custom))
    monkeypatch.setenv("CORVID_HARNESS_LOG_LEVEL", "DEBUG")
    path = log_mod.configure_logging(tmp_path)  # workspace arg ignored when env is set
    assert path == custom
    assert logging.getLogger("corvid_harness").level == logging.DEBUG
