"""``ty check --output-format concise`` CLI output parser.

Converts ``ty``'s one-line-per-diagnostic output into structured dicts that feed
directly into the fast-probe result envelope's ``errors`` and ``warnings`` lists.

``ty``'s concise format::

    /path/to/file.py:line:col: severity[rule] message

Examples::

    /tmp/probe_abc.py:1:10: error[invalid-assignment] Object of type `Literal["hello"]` is not assignable to `int`
    /tmp/probe_abc.py:3:5: warning[unused-import] Import `os` is unused
    /tmp/probe_abc.py:5:1: note[import] Import from `collections.abc`
"""

from __future__ import annotations

import re

# ty concise diagnostic format:
#   /path/to/file.py:line:col: severity[rule] message
_DIAG_LINE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s+"
    r"(?P<severity>error|warning|information|note)\[(?P<rule>[^\]]+)\]\s+(?P<message>.+)$"
)


def parse_ty_check_output(text: str) -> list[dict[str, str]]:
    """Parse ``ty check --output-format concise`` output into diagnostic dicts.

    Each dict has keys: ``file``, ``line``, ``col``, ``severity``, ``rule``, ``message``.
    Returns an empty list when there are no diagnostics.

    Lines that don't match the diagnostic pattern (summary line, "All checks passed!",
    blank lines, etc.) are silently ignored.
    """
    diagnostics: list[dict[str, str]] = []
    for line in text.splitlines():
        m = _DIAG_LINE.match(line)
        if m:
            diagnostics.append(m.groupdict())
    return diagnostics


def partition_diagnostics(
    diagnostics: list[dict[str, str]],
) -> tuple[list[str], list[str]]:
    """Split diagnostics into ``(errors, warnings)`` by severity.

    Diagnostics with ``severity == "error"`` go to *errors*; all others
    (``warning``, ``information``, ``note``) go to *warnings*.
    """
    errors: list[str] = []
    warnings: list[str] = []
    for d in diagnostics:
        msg = d.get("message", "")
        if d.get("severity") == "error":
            errors.append(msg)
        else:
            warnings.append(msg)
    return errors, warnings


__all__ = ["parse_ty_check_output", "partition_diagnostics"]