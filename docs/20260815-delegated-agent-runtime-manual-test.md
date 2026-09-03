# Delegated-agent runtime manual test

Run these checks from the feature worktree. They leave no tracked files behind.

```sh
cd /Users/matthijskruger/work/corvid-harness-main-integration
uv sync
```

## Interactive smoke test

This exercises the public `delegate_task` skill through the normal REPL. It
requires a configured model provider in `.env`.

```sh
uv run corvid-harness
```

At the prompt, send this request:

```text
Call delegate_task exactly once with persona="researcher", objective="Return the word ready in your summary.", and access="repo_read". Report the tool result verbatim.
```

Expected result: the tool returns a JSON envelope whose nested `model_output`
has `status: "blocked"` and summary `Delegated task blocked by capability
policy.` The child must not start.

The current trusted persona map is deliberately empty. Every shipped persona
therefore defaults to `context_only`; persona frontmatter cannot grant
`repo_read`. This blocked result is the expected production behavior until the
persona-capability assignment follow-up lands.

Send a second request:

```text
Call delegate_task exactly once with persona="researcher", objective="Return the word ready in your summary.", and access="context_only". Report the tool result verbatim.
```

Expected result: the returned envelope has nested `model_output.status` equal
to `completed`. It contains the delegated objective and no repository-tool
output. The outer result is also stored under the blackboard memory key
`delegate_task:researcher` when the configured blackboard permits writes.

Exit with `exit`.

## Deterministic `repo_read` tool probe

The following standalone probe simulates a child that calls each permitted
tool. It does not require model credentials and it never gives the child shell,
write, memory, or parent dependencies. It creates a disposable repository in
the operating-system temporary directory and removes it afterward.

```sh
uv run python - <<'PY'
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from corvid_harness.skills.delegated_repo import build_repo_read_tools
from corvid_harness.skills.delegation import (
    CapabilityProfile,
    DelegatedDeps,
    DelegatedTaskOutput,
    DelegatedToolPolicy,
)


def deps(root: Path) -> DelegatedDeps:
    return DelegatedDeps(
        workspace_root=root,
        run_id="manual-child",
        parent_run_id="manual-parent",
        tool_policy=DelegatedToolPolicy(
            workspace_root=root,
            effective_profile=CapabilityProfile.repo_read,
            denied_patterns=(
                ".git", ".git/**", ".env", ".env.*", "*.pem", "*.key", "**/secrets*",
            ),
        ),
    )


async def call(root: Path, tool_name: str, args: dict[str, object]) -> str:
    step = 0

    def model(_messages, _info):
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args)])
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"done"}')])

    agent = Agent(
        FunctionModel(model),
        deps_type=DelegatedDeps,
        output_type=DelegatedTaskOutput,
        tools=build_repo_read_tools(),
    )
    result = await agent.run("manual probe", deps=deps(root))
    return next(
        part.content
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "notes.txt").write_text("alpha\nbeta\n")
        (root / "src").mkdir()
        (root / "src" / "main.py").write_text("needle = 1\n")
        (root / ".env").write_text("SECRET=never-visible\n")

        for tool_name, args in [
            ("list_directory", {"path": "."}),
            ("find_files", {"pattern": "*.py", "path": "."}),
            ("read_file", {"path": "notes.txt", "offset": 1, "limit": 1}),
            ("search_files", {"pattern": "needle", "path": ".", "include_glob": "*.py"}),
            ("read_file", {"path": ".env"}),
            ("read_file", {"path": "../outside"}),
        ]:
            print(f"{tool_name} {args}\n{await call(root, tool_name, args)}\n")


asyncio.run(main())
PY
```

Check these results:

- `list_directory` and `find_files` return only relative paths.
- `read_file` returns only line 2 (`2:beta`) because the request used `offset=1`
  and `limit=1`.
- `search_files` returns `src/main.py:1:needle = 1`; `needle` is a literal,
  not a regular expression.
- Reads of `.env` and a path containing `..` return a failed tool result and
  never expose the secret value or any host path.

To probe symlink confinement on systems that permit symlinks, create a symlink
inside the temporary root that targets a file outside it, then call `read_file`
on the symlink. The result must fail without returning the target content.

## What this does not test yet

A public `delegate_task` run with effective `repo_read` needs a trusted persona
assignment. The runtime deliberately ships with no such assignment. Add that
assignment only in the persona-capability follow-up, then repeat the interactive
smoke test with its assigned persona and `access="repo_read"`. The child should
be able to use only the four tools shown above; it must still fail on `.git`,
`.env`, secrets, binary/generated files, path traversal, and symlink escapes.
