# History Compaction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bound primary-agent context with the installed harness’s tiered, incremental history compaction while preserving the current frontend history flow.

**Architecture:** `build_agent()` will register one `TieredCompaction` after context-map injection. Its first tier clears stale tool results without a model call; its second tier incrementally summarizes old dialogue only if clearing cannot reach the configured context target. Pydantic settings supply the four deployment values, and Pydantic AI continues to own request accounting and provider-valid history.

**Tech Stack:** Python 3.14, Pydantic Settings, Pydantic AI 2.27, pydantic-ai-harness 0.18.1, pytest, FunctionModel.

**Spec:** `docs/superpowers/specs/2026-08-16-history-compaction-design.md`

## Global Constraints

- Use only `pydantic_ai_harness.compaction` capabilities; do not write a custom `ProcessHistory` hook or summary implementation.
- Require `pydantic-ai-harness>=0.18.1`; 0.18.0 crashes when deferred capability loading adds `ToolAvailabilityDeltaPart` to the message history.
- Register `TieredCompaction` after `_context_map_hooks()` and before event or policy hooks.
- The only history target is `history_compaction_target_fraction`; tiers are invoked by `TieredCompaction`, not by independent thresholds.
- `SummarizingCompaction(model=None, incremental=True)` must inherit the active request model.
- Keep no transcript persistence, output-limit capability, manual compact command, custom tokenizer, or secondary summary-model configuration.
- Preserve `result.all_messages()` as the only frontend continuation path.
- Use `FunctionModel` for tests that touch FileSystem or Shell capabilities.

---

### Task 1: Define compaction settings and truthful policy text

**Files:**
- Modify: `src/corvid_harness/config.py:51-65`
- Modify: `src/corvid_harness/prompts/blocks.py:57-61`
- Modify: `.env.example:40-48`
- Test: `tests/test_compaction.py`

**Interfaces:**
- Consumes: `Settings` as the deployment configuration model.
- Produces: `Settings.history_compaction_target_fraction: float`, `Settings.history_compaction_keep_messages: int`, `Settings.history_compaction_keep_tool_pairs: int`, and `Settings.history_compaction_fallback_context_window: int`.

- [ ] **Step 1: Write failing settings and policy tests**

```python
from pydantic import ValidationError

from corvid_harness.config import Settings
from corvid_harness.prompts.blocks import TRUNCATION_POLICY


def test_history_compaction_settings_have_conservative_defaults():
    configured = Settings()

    assert configured.history_compaction_target_fraction == 0.75
    assert configured.history_compaction_keep_messages == 20
    assert configured.history_compaction_keep_tool_pairs == 3
    assert configured.history_compaction_fallback_context_window == 200_000


def test_history_compaction_settings_reject_invalid_values():
    with pytest.raises(ValidationError):
        Settings(history_compaction_target_fraction=1.0)
    with pytest.raises(ValidationError):
        Settings(history_compaction_keep_messages=-1)
    with pytest.raises(ValidationError):
        Settings(history_compaction_keep_tool_pairs=-1)
    with pytest.raises(ValidationError):
        Settings(history_compaction_fallback_context_window=0)


def test_history_policy_describes_harness_compaction():
    assert "clears older tool results" in TRUNCATION_POLICY
    assert "summarizes older conversation" in TRUNCATION_POLICY
    assert "older turns beyond the token budget are dropped" not in TRUNCATION_POLICY
```

- [ ] **Step 2: Run the settings and policy tests to verify they fail**

Run: `uv run pytest tests/test_compaction.py -q`

Expected: failure because the fields and policy wording do not exist.

- [ ] **Step 3: Add the validated settings and exact policy**

```python
history_compaction_target_fraction: float = Field(default=0.75, gt=0, lt=1)
history_compaction_keep_messages: int = Field(default=20, ge=0)
history_compaction_keep_tool_pairs: int = Field(default=3, ge=0)
history_compaction_fallback_context_window: int = Field(default=200_000, gt=0)
```

```python
TRUNCATION_POLICY = """## History Policy
- The harness measures each outbound conversation against the active model's context window.
- When it reaches the configured context target, the harness first clears older tool results and then summarizes older conversation if needed.
- Recent turns and recent tool results remain available, but restate details that must survive a long conversation.
"""
```

- [ ] **Step 4: Run the settings and policy tests to verify they pass**

Run: `uv run pytest tests/test_compaction.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness/config.py src/corvid_harness/prompts/blocks.py .env.example tests/test_compaction.py
git commit -m "Configure history compaction"
```

### Task 2: Wire the dependency-native capability

**Files:**
- Modify: `src/corvid_harness/agent.py:322-348`
- Modify: `tests/test_smoke.py:53-69`
- Test: `tests/test_compaction.py`

**Interfaces:**
- Consumes: the four `Settings` fields from Task 1 and the existing `_context_map_hooks()` capability.
- Produces: one `TieredCompaction` with `ClearToolResults` followed by `SummarizingCompaction` in every primary agent.

- [ ] **Step 1: Write failing agent-assembly tests**

```python
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    SummarizingCompaction,
    TieredCompaction,
)


def _capabilities(agent):
    return agent.root_capability.capabilities


def test_primary_agent_registers_configured_tiered_compaction(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_target_fraction", 0.6)
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 7)
    monkeypatch.setattr(settings, "history_compaction_keep_tool_pairs", 2)
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 4_096)

    agent = build_agent(make_deps(tmp_path), model="test")
    compactors = [cap for cap in _capabilities(agent) if isinstance(cap, TieredCompaction)]

    assert len(compactors) == 1
    compactor = compactors[0]
    assert compactor.target_fraction == 0.6
    assert compactor.fallback_context_window == 4_096
    assert isinstance(compactor.tiers[0], ClearToolResults)
    assert compactor.tiers[0].keep_pairs == 2
    assert isinstance(compactor.tiers[1], SummarizingCompaction)
    assert compactor.tiers[1].keep_messages == 7
    assert compactor.tiers[1].model is None
    assert compactor.tiers[1].incremental is True
```

- [ ] **Step 2: Run the assembly tests to verify they fail**

Run: `uv run pytest tests/test_compaction.py tests/test_smoke.py -q`

Expected: failure because no compaction capability is registered.

- [ ] **Step 3: Register the harness capability after context-map injection**

```python
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    SummarizingCompaction,
    TieredCompaction,
)

history_compaction = TieredCompaction(
    tiers=[
        ClearToolResults(
            max_messages=1,
            keep_pairs=settings.history_compaction_keep_tool_pairs,
        ),
        SummarizingCompaction(
            max_messages=1,
            keep_messages=settings.history_compaction_keep_messages,
            model=None,
            incremental=True,
        ),
    ],
    target_fraction=settings.history_compaction_target_fraction,
    fallback_context_window=settings.history_compaction_fallback_context_window,
)

capabilities = [
    FileSystem(root_dir=deps.workspace),
    Shell(cwd=deps.workspace),
    _event_replay_hooks(),
    _context_map_hooks(),
    history_compaction,
    _event_hooks(),
    enforcement_hooks(deps.tool_policy),
    stop_signal_hooks(),
    circuit_breaker_hooks(),
]
```

Extend the smoke assertion so `"TieredCompaction"` is present in `agent.root_capability.capabilities`.

- [ ] **Step 4: Run the assembly tests to verify they pass**

Run: `uv run pytest tests/test_compaction.py tests/test_smoke.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness/agent.py tests/test_compaction.py tests/test_smoke.py
git commit -m "Add tiered history compaction"
```

### Task 3: Prove runtime retention behavior

**Files:**
- Modify: `tests/test_compaction.py`
- Test: `tests/test_compaction.py`

**Interfaces:**
- Consumes: the configured primary agent from Task 2 and `FunctionModel` callbacks.
- Produces: contracts for unchanged short history, cheap tool-result clearing, structured summary generation, and incremental summary updates.

- [ ] **Step 1: Write the failing runtime contracts**

```python
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import ModelRequest, ToolCallPart, ToolReturnPart, UserPromptPart


def _message_text(messages) -> str:
    return "\n".join(
        str(getattr(part, "content", "")) for message in messages for part in message.parts
    )


def _tool_history() -> list[ModelRequest | ModelResponse]:
    history = []
    for index in range(4):
        call_id = f"call-{index}"
        history.extend(
            [
                ModelRequest(parts=[UserPromptPart(content=f"old request {index}")]),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="read",
                            args={"index": index},
                            tool_call_id=call_id,
                        )
                    ]
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="read",
                            content="result " * 200,
                            tool_call_id=call_id,
                        )
                    ]
                ),
            ]
        )
    return history


def test_short_history_reaches_model_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 10_000)
    seen = []
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    def model(messages, _info):
        seen.extend(messages)
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("short", deps=deps)

    assert "Summary of previous conversation:" not in _message_text(seen)
    assert "[tool result cleared]" not in _message_text(seen)


def test_stale_tool_results_clear_without_summary_request(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 1_000)
    monkeypatch.setattr(settings, "history_compaction_target_fraction", 0.7)
    monkeypatch.setattr(settings, "history_compaction_keep_tool_pairs", 1)
    summary_requests = 0
    primary_requests = []
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    def model(messages, _info):
        nonlocal summary_requests
        text = _message_text(messages)
        if "You are a context summarization assistant." in text:
            summary_requests += 1
            return ModelResponse(parts=[TextPart(content="unused summary")])
        primary_requests.append(messages)
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("continue", deps=deps, message_history=_tool_history())

    assert summary_requests == 0
    assert "[tool result cleared]" in _message_text(primary_requests[-1])


def test_old_dialogue_becomes_incremental_harness_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 1_000)
    monkeypatch.setattr(settings, "history_compaction_target_fraction", 0.7)
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 2)
    summary_requests = []
    primary_requests = []
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    def model(messages, _info):
        text = _message_text(messages)
        if "You are a context summarization assistant." in text:
            summary_requests.append(text)
            number = len(summary_requests)
            return ModelResponse(
                parts=[
                    TextPart(
                        content=(
                            f"## Intent\nintent {number}\n\n"
                            f"## Key decisions\ndecision {number}\n\n"
                            "## Artifacts\nnone\n\n"
                            "## Current state\nworking\n\n"
                            "## Next steps\ncontinue\n\n"
                            "## Open questions\nnone"
                        )
                    )
                ]
            )
        primary_requests.append(text)
        return ModelResponse(parts=[TextPart(content="done")])

    oversized_history = [
        ModelRequest(parts=[UserPromptPart(content="old request " + "x" * 2_000)]),
        ModelResponse(parts=[TextPart(content="old response " + "y" * 2_000)]),
        ModelRequest(parts=[UserPromptPart(content="recent request " + "z" * 2_000)]),
        ModelResponse(parts=[TextPart(content="recent response " + "q" * 2_000)]),
    ]
    with agent.override(model=FunctionModel(model)):
        first = agent.run_sync("continue", deps=deps, message_history=oversized_history)
        second_history = [
            *first.all_messages(),
            ModelRequest(parts=[UserPromptPart(content="new request " + "n" * 2_000)]),
            ModelResponse(parts=[TextPart(content="new response " + "m" * 2_000)]),
        ]
        second = agent.run_sync("continue again", deps=deps, message_history=second_history)

    assert len(summary_requests) == 2
    assert "<previous-summary>" in summary_requests[1]
    assert "Summary of previous conversation:" in primary_requests[-1]
    call_ids = {
        part.tool_call_id
        for message in second.all_messages()
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    return_ids = {
        part.tool_call_id
        for message in second.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    assert return_ids <= call_ids
```

- [ ] **Step 2: Run the runtime contracts to verify they fail**

Run: `uv run pytest tests/test_compaction.py -q`

Expected: failure because the primary agent does not yet register the compaction capability.

- [ ] **Step 3: Keep implementation changes limited to behavior exposed by the failing tests**

Do not add custom compactors, a summary prompt, direct history mutation, or frontend-specific pruning. Task 2’s composed harness capability is the complete runtime implementation.

- [ ] **Step 4: Run the runtime contracts to verify they pass**

Run: `uv run pytest tests/test_compaction.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tests/test_compaction.py
git commit -m "Test history compaction behavior"
```

### Task 4: Update status documentation and verify unchanged frontend contracts

**Files:**
- Modify: `README.md:23-25`
- Verify: `tests/test_smoke.py:148-173`
- Verify: `src/corvid_harness/tui.py:326-365`

**Interfaces:**
- Consumes: compacted `result.all_messages()` produced by Task 2.
- Produces: accurate project status while retaining the established REPL and TUI continuation path.

- [ ] **Step 1: Update status documentation**

Replace README’s pending compaction item with wording that distinguishes implemented history compaction from still-pending planning and step persistence:

```markdown
Not built yet: automatic memory extraction (a record exists because a skill wrote it,
nothing distills memory from a conversation), pgvector-backed document storage, and the
framework orchestration capabilities planning and step persistence.
```

- [ ] **Step 2: Run the established frontend continuation tests**

Run: `uv run pytest tests/test_smoke.py tests/test_tui.py -q`

Expected: PASS. `test_repl_threads_history_across_turns` proves the REPL consumes returned history; `CorvidHarnessTUI._execute` assigns `self.history = result.all_messages()` at its end node and requires no production modification.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "Document history compaction"
```

### Task 5: Final verification and review

**Files:**
- Verify: `src/corvid_harness/config.py`
- Verify: `src/corvid_harness/agent.py`
- Verify: `src/corvid_harness/prompts/blocks.py`
- Verify: `tests/test_compaction.py`

**Interfaces:**
- Consumes: every prior task and the acceptance criteria in the specification.
- Produces: evidence that the delivered behavior matches the specification.

- [ ] **Step 1: Run the focused compaction suite**

Run: `uv run pytest tests/test_compaction.py tests/test_smoke.py tests/test_tui.py -q`

Expected: PASS with compaction wiring, runtime behavior, REPL continuity, and TUI continuity covered.

- [ ] **Step 2: Run the project verification commands**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run ty check src
```

Expected: all commands exit successfully.

- [ ] **Step 3: Review against the specification**

Verify every acceptance criterion in `docs/superpowers/specs/2026-08-16-history-compaction-design.md` against a source location or test assertion. Correct any mismatch before delivery.

- [ ] **Step 4: Request code review**

Provide a reviewer with the design document, plan, final diff, and focused verification results. Resolve every critical or important finding before final delivery.

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness tests README.md docs/superpowers
git commit -m "Complete history compaction"
```
