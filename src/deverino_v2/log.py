"""File logging setup for the deverino agent.

Configures the ``deverino_v2`` logger with a file handler at
``<workspace>/deverino/logs/deverino.log`` and installs an uncaught-exception hook so a
TUI/REPL crash is captured with a full traceback in the file. Textual suppresses
stderr, so without this a crash leaves no trace — the file is the post-mortem record.

Conventions:
- The log lives under ``<workspace>/deverino/`` alongside ``personas/`` and ``skills/``
  (the workspace is ``Path.cwd()`` at the CLI entry point).
- Override the path with ``DEVERINO_LOG_FILE`` (absolute) and the level with
  ``DEVERINO_LOG_LEVEL`` (e.g. ``DEBUG``); defaults are the workspace path + ``INFO``.
- Idempotent: calling :func:`configure_logging` more than once reuses the existing
  handler (no duplicate lines), so it is safe to call from every entry point.

Only the ``deverino_v2`` logger tree is captured at INFO; third-party libraries
(httpx, pydantic-ai, textual) surface only at WARNING+ via the root logger, so the file
stays focused on our code + crashes, not transport noise.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_LOG_NAME = "deverino_v2"
_DEFAULT_FILENAME = "deverino.log"

# Reused across calls so configure_logging is idempotent (attached once, retuned on
# later calls). ``None`` means "not yet configured".
_configured_path: Path | None = None


def _resolve_log_path(workspace: Path | None) -> Path:
    """Resolve the log file path: ``DEVERINO_LOG_FILE`` env, else workspace default."""
    env = os.environ.get("DEVERINO_LOG_FILE")
    if env:
        return Path(env).expanduser()
    base = workspace if workspace is not None else Path.cwd()
    return base / "deverino" / "logs" / _DEFAULT_FILENAME


def _resolve_level() -> int:
    env = os.environ.get("DEVERINO_LOG_LEVEL", "").upper()
    if env:
        # ``getattr`` lets us accept ``DEBUG``/``INFO``/... by name; fall back to INFO.
        return getattr(logging, env, logging.INFO)
    return logging.INFO


def configure_logging(workspace: Path | None = None) -> Path:
    """Attach a file handler to the ``deverino_v2`` logger; return the log path.

    Idempotent — a second call returns the existing path without adding another handler.
    The log directory is created if missing. Sets the ``deverino_v2`` logger level so
    child loggers (``deverino_v2.skills.registry``, etc.) inherit INFO and propagate to
    this handler; the root logger is left untouched (third-party WARNING+ still reaches
    stderr as before, but the file is our-code-focused).
    """
    global _configured_path  # noqa: PLW0603 - module-level cache, idempotent guard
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
    # ``deverino_v2.skills.registry`` reach the handler instead of being filtered.
    logger.setLevel(handler.level)
    logger.addHandler(handler)
    # Keep propagating off so records don't also hit a (noisy) root handler twice once
    # one is attached elsewhere; our handler is the file destination.
    logger.propagate = False

    _configured_path = path
    logger.info("logging configured → %s (level=%s)", path, logging.getLevelName(handler.level))
    return path


def install_excepthook() -> None:
    """Log uncaught exceptions on the main thread with a full traceback.

    Pairs with the ``try/except`` in the CLI ``main()`` entry points: that catches
    exceptions that propagate out of the run, this catches anything that escapes to the
    interpreter (e.g. a crash deep in the event loop). Textual suppresses stderr, so the
    traceback would otherwise be lost — the file is where to look.
    """

    def _hook(exc_type, exc_value, exc_tb) -> None:
        # KeyboardInterrupt is the user quitting; don't log a traceback for it.
        if issubclass(exc_type, KeyboardInterrupt):
            logging.getLogger(_LOG_NAME).info("interrupted by user (KeyboardInterrupt)")
            return
        logging.getLogger(_LOG_NAME).error(
            "uncaught exception", exc_info=(exc_type, exc_value, exc_tb)
        )
        # Still call the default hook so stderr (when not under Textual) shows it too.
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under ``deverino_v2`` (use ``__name__``)."""
    return logging.getLogger(name)


__all__ = ["configure_logging", "install_excepthook", "get_logger"]
