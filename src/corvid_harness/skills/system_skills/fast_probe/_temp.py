"""Temp-file lifecycle helpers for the fast-probe skill.

Every probe that writes to disk uses these helpers to ensure:
- Temp files are always cleaned up (``finally``, not just success).
- Temp filenames are unique (``uuid4``) to avoid collisions.
- The ``test`` mode's edit/restore lifecycle is recoverable.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path

_PROBE_TEMP = "_probe_temp"


def temp_dir(workspace: Path) -> Path:
    """Return the ``_probe_temp/`` directory under ``workspace``, creating it if needed."""
    tmp = workspace / _PROBE_TEMP
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def write_temp(workspace: Path, snippet: str, suffix: str = ".py") -> Path:
    """Write *snippet* to a unique file under ``_probe_temp/``.

    Returns the path to the newly created temp file.
    """
    tmp = temp_dir(workspace)
    name = f"probe_{uuid.uuid4().hex}{suffix}"
    path = tmp / name
    path.write_text(snippet, encoding="utf-8")
    return path


def read_file_content(path: Path) -> tuple[str, str]:
    """Read *path* and return ``(file_content, sha256_hex_digest)``."""
    content = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(content.encode()).hexdigest()
    return content, digest


def safe_restore(path: Path, original: str) -> None:
    """Write *original* back to *path*.

    Raises ``OSError`` on failure. The caller must ensure the file is in a valid
    state before this is called.
    """
    path.write_text(original, encoding="utf-8")


def cleanup_temp_dir(workspace: Path) -> None:
    """Remove the ``_probe_temp/`` directory and all its contents."""
    tmp = workspace / _PROBE_TEMP
    if tmp.exists():
        shutil.rmtree(tmp)


def cleanup_temp_file(path: Path) -> None:
    """Remove a single temp file. No-op if the file is already gone."""
    if path.exists():
        path.unlink(missing_ok=True)


__all__ = [
    "cleanup_temp_dir",
    "cleanup_temp_file",
    "read_file_content",
    "safe_restore",
    "temp_dir",
    "write_temp",
]