"""File logging setup for the corvid-harness agent.

Configures the ``corvid_harness`` logger with a file handler at
``<workspace>/corvid-harness/logs/corvid-harness.log``. The REPL and TUI entry points log crashes
with full tracebacks at their exception boundaries.

Conventions:
- The log lives under ``<workspace>/corvid-harness/`` alongside ``personas/`` and ``skills/``
  (the workspace is ``Path.cwd()`` at the CLI entry point).
- Override the path with ``CORVID_HARNESS_LOG_FILE`` (absolute) and the level with
  ``CORVID_HARNESS_LOG_LEVEL`` (e.g. ``DEBUG``); defaults are the workspace path + ``INFO``.
- Idempotent: calling :func:`configure_logging` more than once reuses the existing
  handler (no duplicate lines), so it is safe to call from every entry point.

Only the ``corvid_harness`` logger tree is captured at INFO; third-party libraries
(httpx, pydantic-ai, textual) surface only at WARNING+ via the root logger, so the file
stays focused on our code + crashes, not transport noise.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

_LOG_NAME = "corvid_harness"
_DEFAULT_FILENAME = "corvid-harness.log"

# Reused across calls so configure_logging is idempotent (attached once, retuned on
# later calls). ``None`` means "not yet configured".
_configured_path: Path | None = None


def _resolve_log_path(workspace: Path | None) -> Path:
    """Resolve the log file path: ``CORVID_HARNESS_LOG_FILE`` env, else workspace default."""
    env = os.environ.get("CORVID_HARNESS_LOG_FILE")
    if env:
        return Path(env).expanduser()
    base = workspace if workspace is not None else Path.cwd()
    return base / "corvid-harness" / "logs" / _DEFAULT_FILENAME


def _resolve_level() -> int:
    env = os.environ.get("CORVID_HARNESS_LOG_LEVEL", "").upper()
    if env:
        # ``getattr`` lets us accept ``DEBUG``/``INFO``/... by name; fall back to INFO.
        return getattr(logging, env, logging.INFO)
    return logging.INFO


def configure_logging(workspace: Path | None = None) -> Path:
    """Attach a file handler to the ``corvid_harness`` logger; return the log path.

    Idempotent — a second call returns the existing path without adding another handler.
    The log directory is created if missing. Sets the ``corvid_harness`` logger level so
    child loggers (``corvid_harness.skills.registry``, etc.) inherit INFO and propagate to
    this handler; the root logger is left untouched (third-party WARNING+ still reaches
    stderr as before, but the file is our-code-focused).
    """
    global _configured_path
    if _configured_path is not None:
        return _configured_path

    path = _resolve_log_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(_resolve_level())
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    logger = logging.getLogger(_LOG_NAME)
    # Children without an explicit level inherit this, so INFO records from
    # ``corvid_harness.skills.registry`` reach the handler instead of being filtered.
    logger.setLevel(handler.level)
    logger.addHandler(handler)
    # Keep propagating off so records don't also hit a (noisy) root handler twice once
    # one is attached elsewhere; our handler is the file destination.
    logger.propagate = False

    _configured_path = path
    logger.info("logging configured → %s (level=%s)", path, logging.getLevelName(handler.level))
    return path


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under ``corvid_harness`` (use ``__name__``)."""
    return logging.getLogger(name)


__all__ = ["configure_logging", "get_logger"]
