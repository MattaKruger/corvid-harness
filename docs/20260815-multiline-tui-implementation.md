# Multiline TUI Prompt — Implementation Spec

## Scope

Implement multiline prompt entry in `src/corvid_harness/tui.py` using Textual `TextArea`. Do not change the non-Textual REPL, agent execution, prompt history, or rendering pipeline.

## Behavior

- `Enter` inserts a newline through native `TextArea` behavior.
- `Ctrl+Enter` submits the current buffer.
- Submission trims only for empty/`exit`/`quit` detection; non-command prompt content is passed to `_execute` unchanged.
- The prompt and model selector are disabled during execution and restored afterward.
- The prompt is cleared after a submission is accepted.
- Existing focus and status refresh behavior remains intact.

## Code changes

1. Import `TextArea` and replace the `Input` prompt widget while retaining `id="prompt"`.
2. Add an app binding for `ctrl+enter` that invokes an async submission action.
3. Move submission logic into a helper that reads `TextArea.text`, clears it, handles exit commands, disables controls, awaits `_execute`, refreshes status, and restores focus.
4. Keep the existing model selector handler and `_execute` unchanged except for prompt-widget type references.
5. Set an explicit compact editor height in CSS so the multiline widget does not consume the transcript area.

## Tests

Extend `tests/test_tui.py` with headless Textual tests proving native newline insertion, exact multiline submission, and blank/exit submission behavior. Existing direct `_execute` tests remain the regression coverage for agent behavior.

## Validation

Run the focused TUI tests, then `uv run ruff check src/corvid_harness/tui.py tests/test_tui.py` and the full test suite. Report unrelated baseline failures separately.
