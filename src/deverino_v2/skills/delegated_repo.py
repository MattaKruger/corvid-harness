"""Bounded, read-only repository tools for delegated agents."""

from __future__ import annotations

import asyncio
import codecs
import fnmatch
import os
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePath, PureWindowsPath
from typing import Annotated

from pydantic import Field
from pydantic_ai import RunContext, Tool
from pydantic_ai.exceptions import ToolFailed

from .delegation import CapabilityProfile, DelegatedDeps, DelegatedToolPolicy

_DENIED_PATTERNS = (
    ".git",
    ".git/**",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "**/secrets*",
)
_MAX_ARGUMENT_CHARS = 256
_MAX_LIST_FIND_ITEMS = 500
_MAX_SEARCH_ITEMS = 100
_MAX_READ_FILE_CHARS = 40_000
_MAX_READ_FILE_ITEMS = 2_000
_MAX_RESULT_CHARS = 20_000
_READ_CHUNK_BYTES = 8_192
_GENERATED_PREFIXES = (
    "// Code generated ",
    "# Code generated ",
    "/* Code generated ",
    "// @generated",
    "# @generated",
    "/* @generated",
)


class _Traversal:
    """Bound filesystem work before any candidate reaches a tool result."""

    def __init__(self, policy: DelegatedToolPolicy) -> None:
        self._entry_limit = policy.max_traversal_entries
        self._byte_limit = policy.max_traversal_bytes
        self.entries = 0
        self.bytes = 0
        self.truncated = False

    def include(self, size: int) -> bool:
        if self.entries >= self._entry_limit or self.bytes + size > self._byte_limit:
            self.truncated = True
            return False
        self.entries += 1
        self.bytes += size
        return True


def resolve_relative_path(root: Path, raw_path: str) -> Path:
    """Resolve a repository-relative path without allowing it to leave ``root``."""
    candidate = PurePath(raw_path)
    windows_candidate = PureWindowsPath(raw_path)
    if (
        candidate.is_absolute()
        or windows_candidate.is_absolute()
        or ".." in candidate.parts
        or ".." in windows_candidate.parts
    ):
        raise ToolFailed("path must be relative and may not contain '..'")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve(strict=False)
    if not resolved.is_relative_to(resolved_root):
        raise ToolFailed("path resolves outside the delegated workspace")
    return resolved


def is_denied(relative_path: PurePath) -> bool:
    """Return whether a path matches the fixed secret and VCS denylist."""
    value = relative_path.as_posix()
    return value == ".git" or any(
        fnmatch.fnmatch(value, pattern)
        or (pattern.startswith("**/") and fnmatch.fnmatch(value, pattern[3:]))
        for pattern in _DENIED_PATTERNS
    )


def bounded_text(lines: Iterable[str], *, char_limit: int, item_limit: int) -> tuple[str, bool]:
    """Join complete rows without exceeding the result's item or character budget."""
    emitted: list[str] = []
    used = 0
    for line in lines:
        if len(emitted) == item_limit or used + len(line) > char_limit:
            return "".join(emitted), True
        emitted.append(line)
        used += len(line)
    return "".join(emitted), False


def _policy_inputs(ctx: RunContext[DelegatedDeps]) -> tuple[Path, DelegatedToolPolicy]:
    policy = ctx.deps.tool_policy
    if policy.effective_profile is not CapabilityProfile.repo_read:
        raise ToolFailed("repository tools require the repo_read capability profile")
    if ctx.deps.workspace_root is None:
        raise ToolFailed("delegated workspace root is unavailable")
    return ctx.deps.workspace_root, policy


def _validated_root(workspace_root: Path, policy: DelegatedToolPolicy) -> Path:
    root = policy.workspace_root.resolve()
    if not root.is_dir():
        raise ToolFailed("delegated workspace root is not a directory")
    if workspace_root.resolve() != root:
        raise ToolFailed("delegated workspace roots do not match")
    return root


def _is_policy_denied(relative_path: PurePath, policy: DelegatedToolPolicy) -> bool:
    value = relative_path.as_posix()
    return is_denied(relative_path) or any(
        fnmatch.fnmatch(value, pattern)
        or (pattern.startswith("**/") and fnmatch.fnmatch(value, pattern[3:]))
        for pattern in policy.denied_patterns
    )


def _relative_display_path(raw_path: str) -> str:
    value = PurePath(raw_path).as_posix()
    return "." if value in ("", ".") else value


def _resolve_request_path(
    root: Path, raw_path: str, policy: DelegatedToolPolicy
) -> tuple[Path, str]:
    if len(raw_path) > _MAX_ARGUMENT_CHARS:
        raise ToolFailed("path must be at most 256 characters")
    requested = PurePath(raw_path)
    if _is_policy_denied(requested, policy):
        raise ToolFailed("path is denied by delegated repository policy")
    resolved = resolve_relative_path(root, raw_path)
    relative = resolved.relative_to(root)
    if _is_policy_denied(relative, policy):
        raise ToolFailed("path is denied by delegated repository policy")
    return resolved, _relative_display_path(raw_path)


def _confined_entry(
    root: Path, entry_path: Path, policy: DelegatedToolPolicy
) -> tuple[Path, PurePath]:
    lexical_relative = entry_path.relative_to(root)
    if _is_policy_denied(lexical_relative, policy):
        raise ToolFailed("path is denied by delegated repository policy")

    resolved = entry_path.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ToolFailed("path resolves outside the delegated workspace")
    relative = resolved.relative_to(root)
    if _is_policy_denied(relative, policy):
        raise ToolFailed("path is denied by delegated repository policy")
    return resolved, relative


def _generated_line(line: str) -> bool:
    return line.lstrip().startswith(_GENERATED_PREFIXES)


def _format_result(
    path: str,
    rows: Iterable[str],
    *,
    truncated: bool,
    char_limit: int = _MAX_RESULT_CHARS,
    item_limit: int = _MAX_LIST_FIND_ITEMS,
) -> str:
    """Format a bounded result whose header consumes its output budget."""
    provisional_text, provisional_output_truncated = bounded_text(
        rows, char_limit=char_limit, item_limit=item_limit
    )
    provisional_header = (
        f"path={path} returned={provisional_text.count(chr(10))} "
        f"truncated={str(truncated or provisional_output_truncated).lower()}\n"
    )
    text, output_truncated = bounded_text(
        rows,
        char_limit=max(0, char_limit - len(provisional_header)),
        item_limit=item_limit,
    )
    was_truncated = truncated or output_truncated
    header = f"path={path} returned={text.count(chr(10))} truncated={str(was_truncated).lower()}\n"
    return f"{header}{text}"


def _entry_size(entry: os.DirEntry[str]) -> int:
    try:
        return entry.stat(follow_symlinks=True).st_size
    except OSError as error:
        raise ToolFailed(f"cannot stat repository entry: {error}") from error


def _files_under(
    root: Path, directory: Path, policy: DelegatedToolPolicy, traversal: _Traversal
) -> Iterator[tuple[Path, PurePath]]:
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            iterator = os.scandir(current)
        except OSError as error:
            raise ToolFailed(f"cannot list repository directory: {error}") from error

        with iterator:
            for entry in iterator:
                entry_path = Path(entry.path)
                lexical_relative = entry_path.relative_to(root)
                if _is_policy_denied(lexical_relative, policy):
                    continue
                resolved, relative = _confined_entry(root, entry_path, policy)
                size = _entry_size(entry)
                if not traversal.include(size):
                    return
                try:
                    if entry.is_dir(follow_symlinks=True):
                        stack.append(resolved)
                    elif entry.is_file(follow_symlinks=True):
                        yield resolved, relative
                    else:
                        raise ToolFailed(
                            "repository entry is neither a regular file nor a directory"
                        )
                except OSError as error:
                    raise ToolFailed(f"cannot inspect repository entry: {error}") from error


def _text_lines(path: Path, *, byte_limit: int, line_limit: int) -> Iterator[tuple[int, str]]:
    """Yield decoded, bounded lines while rejecting binary and generated files."""
    buffered = ""
    decoder = codecs.getincrementaldecoder("utf-8")()
    line_number = 1
    read_bytes = 0
    try:
        handle = path.open("rb")
    except OSError as error:
        raise ToolFailed(f"cannot open repository file: {error}") from error

    with handle:
        while read_bytes < byte_limit:
            chunk = handle.read(min(_READ_CHUNK_BYTES, byte_limit - read_bytes))
            if not chunk:
                break
            read_bytes += len(chunk)
            if b"\x00" in chunk:
                raise ToolFailed("binary files are not available to delegated tools")
            try:
                buffered += decoder.decode(chunk)
            except UnicodeDecodeError as error:
                raise ToolFailed("binary files are not available to delegated tools") from error

            while "\n" in buffered:
                line, buffered = buffered.split("\n", 1)
                line = line.removesuffix("\r")
                if _generated_line(line):
                    raise ToolFailed("generated files are not available to delegated tools")
                yield line_number, line
                line_number += 1

            if len(buffered) > line_limit:
                raise ToolFailed("repository file contains a line exceeding the output limit")

        if read_bytes == byte_limit and handle.read(1):
            raise ToolFailed("repository file exceeds the delegated traversal byte limit")
        try:
            buffered += decoder.decode(b"", final=True)
        except UnicodeDecodeError as error:
            raise ToolFailed("binary files are not available to delegated tools") from error
        if len(buffered) > line_limit:
            raise ToolFailed("repository file contains a line exceeding the output limit")
        if buffered:
            if _generated_line(buffered):
                raise ToolFailed("generated files are not available to delegated tools")
            yield line_number, buffered.removesuffix("\r")


def _read_file_rows(
    path: Path, *, byte_limit: int, offset: int, limit: int
) -> tuple[list[str], bool]:
    rows: list[str] = []
    used = 0
    for line_number, line in _text_lines(
        path, byte_limit=byte_limit, line_limit=_MAX_READ_FILE_CHARS
    ):
        if line_number <= offset:
            continue
        if len(rows) == limit:
            return rows, True
        row = f"{line_number}:{line}\n"
        if used + len(row) > _MAX_READ_FILE_CHARS:
            return rows, True
        rows.append(row)
        used += len(row)
    return rows, False


def _list_directory(root: Path, raw_path: str, policy: DelegatedToolPolicy) -> str:
    directory, display_path = _resolve_request_path(root, raw_path, policy)
    if not directory.is_dir():
        raise ToolFailed("list_directory requires a directory path")

    traversal = _Traversal(policy)
    rows: list[str] = []
    try:
        iterator = os.scandir(directory)
    except OSError as error:
        raise ToolFailed(f"cannot list repository directory: {error}") from error

    with iterator:
        for entry in iterator:
            entry_path = Path(entry.path)
            lexical_relative = entry_path.relative_to(root)
            if _is_policy_denied(lexical_relative, policy):
                continue
            resolved, relative = _confined_entry(root, entry_path, policy)
            size = _entry_size(entry)
            if not traversal.include(size):
                break
            try:
                suffix = "/" if entry.is_dir(follow_symlinks=True) else ""
                if not suffix and not entry.is_file(follow_symlinks=True):
                    raise ToolFailed("repository entry is neither a regular file nor a directory")
            except OSError as error:
                raise ToolFailed(f"cannot inspect repository entry: {error}") from error
            rows.append(f"{relative.as_posix()}{suffix}\n")
            if len(rows) > _MAX_LIST_FIND_ITEMS:
                traversal.truncated = True
                break

    return _format_result(display_path, rows, truncated=traversal.truncated)


def _find_files(root: Path, raw_path: str, pattern: str, policy: DelegatedToolPolicy) -> str:
    if len(pattern) > _MAX_ARGUMENT_CHARS:
        raise ToolFailed("pattern must be at most 256 characters")
    directory, display_path = _resolve_request_path(root, raw_path, policy)
    if not directory.is_dir():
        raise ToolFailed("find_files requires a directory path")

    traversal = _Traversal(policy)
    rows: list[str] = []
    for _path, relative in _files_under(root, directory, policy, traversal):
        if fnmatch.fnmatch(relative.as_posix(), pattern):
            rows.append(f"{relative.as_posix()}\n")
            if len(rows) > _MAX_LIST_FIND_ITEMS:
                traversal.truncated = True
                break
    return _format_result(display_path, rows, truncated=traversal.truncated)


def _read_file(
    root: Path, raw_path: str, offset: int, limit: int, policy: DelegatedToolPolicy
) -> str:
    if offset < 0:
        raise ToolFailed("offset must be non-negative")
    if not 0 < limit <= _MAX_READ_FILE_ITEMS:
        raise ToolFailed("limit must be between 1 and 2000")
    path, display_path = _resolve_request_path(root, raw_path, policy)
    if not path.is_file():
        raise ToolFailed("read_file requires a regular file path")
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ToolFailed(f"cannot stat repository file: {error}") from error
    if size > policy.max_traversal_bytes:
        return _format_result(
            display_path,
            (),
            truncated=True,
            char_limit=_MAX_READ_FILE_CHARS,
            item_limit=limit,
        )

    rows, truncated = _read_file_rows(
        path,
        byte_limit=policy.max_traversal_bytes,
        offset=offset,
        limit=limit,
    )
    return _format_result(
        display_path,
        rows,
        truncated=truncated,
        char_limit=_MAX_READ_FILE_CHARS,
        item_limit=limit,
    )


def _search_files(
    root: Path,
    raw_path: str,
    pattern: str,
    include_glob: str,
    policy: DelegatedToolPolicy,
) -> str:
    if len(pattern) > _MAX_ARGUMENT_CHARS:
        raise ToolFailed("pattern must be at most 256 characters")
    if len(include_glob) > _MAX_ARGUMENT_CHARS:
        raise ToolFailed("include_glob must be at most 256 characters")
    directory, display_path = _resolve_request_path(root, raw_path, policy)
    if not directory.is_dir():
        raise ToolFailed("search_files requires a directory path")

    traversal = _Traversal(policy)
    rows: list[str] = []
    for path, relative in _files_under(root, directory, policy, traversal):
        if not fnmatch.fnmatch(relative.as_posix(), include_glob):
            continue
        for line_number, line in _text_lines(
            path, byte_limit=path.stat().st_size, line_limit=_MAX_RESULT_CHARS
        ):
            if pattern in line:
                rows.append(f"{relative.as_posix()}:{line_number}:{line}\n")
                if len(rows) > _MAX_SEARCH_ITEMS:
                    traversal.truncated = True
                    return _format_result(
                        display_path,
                        rows,
                        truncated=True,
                        item_limit=_MAX_SEARCH_ITEMS,
                    )
    return _format_result(
        display_path,
        rows,
        truncated=traversal.truncated,
        item_limit=_MAX_SEARCH_ITEMS,
    )


def _run_operation(
    operation, workspace_root: Path, policy: DelegatedToolPolicy, arguments: tuple[object, ...]
) -> str:
    return operation(_validated_root(workspace_root, policy), *arguments, policy)


async def _run_tool(ctx: RunContext[DelegatedDeps], operation, *arguments: object) -> str:
    try:
        workspace_root, policy = _policy_inputs(ctx)
        return await asyncio.to_thread(_run_operation, operation, workspace_root, policy, arguments)
    except ToolFailed as error:
        raise ToolFailed(f"failed: {error}") from None


async def list_directory(ctx: RunContext[DelegatedDeps], path: str = ".") -> str:
    """List immediate repository entries under a delegated relative directory."""
    return await _run_tool(ctx, _list_directory, path)


async def find_files(ctx: RunContext[DelegatedDeps], pattern: str, path: str = ".") -> str:
    """Find repository files below a delegated relative directory by glob pattern."""
    return await _run_tool(ctx, _find_files, path, pattern)


async def read_file(
    ctx: RunContext[DelegatedDeps],
    path: str,
    offset: Annotated[int, Field(ge=0)] = 0,
    limit: Annotated[int, Field(ge=1, le=_MAX_READ_FILE_ITEMS)] = _MAX_READ_FILE_ITEMS,
) -> str:
    """Read a bounded UTF-8 repository file at a delegated relative path."""
    return await _run_tool(ctx, _read_file, path, offset, limit)


async def search_files(
    ctx: RunContext[DelegatedDeps],
    pattern: str,
    path: str = ".",
    include_glob: str = "*",
) -> str:
    """Search literal text in matching repository files below a relative directory."""
    return await _run_tool(ctx, _search_files, path, pattern, include_glob)


def build_repo_read_tools() -> list[Tool[DelegatedDeps]]:
    """Build the complete delegated repository-read capability surface."""
    return [
        Tool(list_directory, name="list_directory", timeout=15),
        Tool(find_files, name="find_files", timeout=15),
        Tool(read_file, name="read_file", timeout=15),
        Tool(search_files, name="search_files", timeout=15),
    ]


__all__ = ["build_repo_read_tools"]
