"""File logging setup — configure_logging + the uncaught-exception hook.

Covers what the TUI crash needed: a file handler under ``<workspace>/deverino/logs/``,
idempotent reconfiguration, env overrides, and an excepthook that records a full
traceback (Textual suppresses stderr, so the file is the post-mortem record).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from deverino_v2 import log as log_mod


@pytest.fixture(autouse=True)
def _reset_logging():
    """Isolate each test: clear the module cache + any handler we attached."""
    saved_path = log_mod._configured_path
    logger = logging.getLogger("deverino_v2")
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    saved_excepthook = __import__("sys").excepthook
    yield
    for h in logger.handlers:
        try:
            h.close()
        except Exception:
            pass
    logger.handlers = saved_handlers
    logger.setLevel(saved_level)
    logger.propagate = saved_propagate
    log_mod._configured_path = saved_path
    __import__("sys").excepthook = saved_excepthook


def test_configure_logging_writes_to_workspace_log(tmp_path: Path):
    """configure_logging writes a record to <workspace>/deverino/logs/deverino.log."""
    path = log_mod.configure_logging(tmp_path)
    assert path == tmp_path / "deverino" / "logs" / "deverino.log"
    assert path.parent.is_dir()

    logging.getLogger("deverino_v2.skills.test_thing").info("hello from a child logger")

    # Flush the file handler so the write is visible.
    for h in logging.getLogger("deverino_v2").handlers:
        h.flush()
    text = path.read_text(encoding="utf-8")
    assert "hello from a child logger" in text
    assert "logging configured" in text  # the bootstrap line configure_logging emits


def test_configure_logging_is_idempotent(tmp_path: Path):
    """A second call returns the same path and does not add a second handler."""
    p1 = log_mod.configure_logging(tmp_path)
    before = len(logging.getLogger("deverino_v2").handlers)
    p2 = log_mod.configure_logging(tmp_path)
    after = len(logging.getLogger("deverino_v2").handlers)
    assert p1 == p2
    assert before == after == 1


def test_configure_logging_respects_env_path(tmp_path: Path, monkeypatch):
    """DEVERINO_LOG_FILE overrides the workspace default; DEVERINO_LOG_LEVEL sets level."""
    custom = tmp_path / "custom" / "other.log"
    monkeypatch.setenv("DEVERINO_LOG_FILE", str(custom))
    monkeypatch.setenv("DEVERINO_LOG_LEVEL", "DEBUG")
    path = log_mod.configure_logging(tmp_path)  # workspace arg ignored when env is set
    assert path == custom
    assert logging.getLogger("deverino_v2").level == logging.DEBUG


def test_install_excepthook_logs_traceback(tmp_path: Path):
    """The installed excepthook writes a full traceback to the log file."""
    log_mod.configure_logging(tmp_path)
    log_mod.install_excepthook()

    import sys

    try:
        raise ValueError("boom: simulated crash")
    except ValueError:
        sys.excepthook(*sys.exc_info())

    for h in logging.getLogger("deverino_v2").handlers:
        h.flush()
    text = (tmp_path / "deverino" / "logs" / "deverino.log").read_text(encoding="utf-8")
    assert "uncaught exception" in text
    assert "ValueError: boom: simulated crash" in text
    assert "Traceback" in text


def test_install_excepthook_swallows_keyboard_interrupt(tmp_path: Path):
    """A KeyboardInterrupt (user quitting) is logged at INFO, not as a traceback."""
    log_mod.configure_logging(tmp_path)
    log_mod.install_excepthook()

    import sys

    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)

    for h in logging.getLogger("deverino_v2").handlers:
        h.flush()
    text = (tmp_path / "deverino" / "logs" / "deverino.log").read_text(encoding="utf-8")
    assert "interrupted by user" in text
    assert "Traceback" not in text
