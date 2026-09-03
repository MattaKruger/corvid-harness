# Multiline TUI Prompt Input

## Status

Proposed. No implementation changes are included in this design.

## Goal

Allow the Textual TUI to accept multiline prompts without hand-rolling an editor. Preserve the existing agent execution, history, status, model selection, pause, and error behavior.

## Decision

Replace the prompt `textual.widgets.Input` with Textual's native `textual.widgets.TextArea`.

Textual owns editing behavior: newline insertion, cursor movement, selection, clipboard operations, scrolling, undo, and redo. The harness only defines how a completed prompt is submitted.

## Interaction

- `Enter` inserts a newline.
- `Ctrl+Enter` submits the complete buffer.
- `Ctrl+C`, `Ctrl+X`, `Ctrl+V`, and undo/redo retain Textual's native behavior.
- Blank or whitespace-only submission retains the current exit behavior.
- Literal `exit` and `quit` retain their current meaning after trimming.

The editor remains disabled while a turn executes, as the current `Input` is. The model selector is disabled during the same period.

## Implementation shape

Changes are limited to `src/corvid_harness/tui.py`:

1. Import `TextArea` instead of `Input` for the prompt widget.
2. Keep the prompt widget ID as `prompt` so focus and CSS selectors remain stable.
3. Add a Textual `Ctrl+Enter` binding/action for submission.
4. Read the prompt from `TextArea.text`.
5. Clear the editor when a submission is accepted, then call the existing `_execute(prompt)` coroutine.
6. Restore focus and enabled state in the existing completion path.
7. Give the editor an explicit compact height and adjust the bottom layout only if required to prevent overlap with status text.

No custom text buffer, cursor handling, paste handling, or newline parsing is required.

## Verification

A fast-probe against the installed Textual `8.2.8` verified:

- Native `TextArea` editing produces `"a\nb"` when `Enter` is pressed.
- Cursor movement follows the inserted newline.
- A Textual `Ctrl+Enter` binding receives the complete multiline buffer.
- `Enter` remains newline insertion rather than submission.

Add focused TUI tests for:

- `Enter` inserting a newline.
- `Ctrl+Enter` passing the exact multiline text to `_execute`.
- Newlines and surrounding meaningful whitespace being preserved.
- Blank submission retaining exit behavior.
- The editor and model selector being disabled during execution.

Existing `_execute` rendering and agent-stream tests should remain unchanged.

## Non-goals

- Modal editor support.
- Custom keybinding schemes beyond `Ctrl+Enter` submission.
- Markdown editing or syntax highlighting.
- Changes to the non-Textual REPL.
- Changes to prompt persistence or agent history semantics.
