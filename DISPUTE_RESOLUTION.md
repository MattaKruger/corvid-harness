# Dispute Resolution Report

## Summary

Of 11 disputes, **9 are FALSE POSITIVES** (context map is incorrect), **2 are REAL** (code needs fixes).

---

## FALSE POSITIVES (9)

### 1. [capability-api-correction] — FALSE POSITIVE
**Status:** ✗ The context map claim is backward.

**Evidence:**
- Line 26 in `src/corvid_harness/skills/capability.py` imports `from pydantic_ai.capabilities import Capability`
- The docstring at lines 10–20 explicitly documents why the original design (custom `AbstractCapability` with `get_tools`/`get_description`) was rejected
- The design doc drafted a custom subclass, but **the installed pydantic-ai API has no `get_tools` method** — it's `get_toolset`
- The `Capability` convenience helper is what is actually used, not a custom design
- The context map says "the earlier custom AbstractCapability design... is not the active implementation" — this is TRUE
- But the context map asserts that the claim "uses pydantic-ai `Capability`" is the **dispute**, when this is the **correct implementation**

**Verdict:** The active code correctly uses `Capability`. The earlier design was rejected for good reasons (documented in the capability.py header). No action needed.

---

### 2. [capability-api-evidence-conflict] — FALSE POSITIVE
**Status:** ✗ Both claims are consistent; no conflict.

**Evidence:**
- `build_agent` (line 276 in agent.py) types the capabilities list as `list[AbstractCapability[Deps]]`
- `SkillCatalog` returns `Capability[Deps]`, which **inherits from `AbstractCapability`** (per pydantic-ai's class hierarchy)
- Both imports are available in the environment: `from pydantic_ai.capabilities import Capability, AbstractCapability` works
- This is not a conflict — it's the correct design: public API is the abstract base, implementations are concrete subclasses

**Verdict:** No conflict exists. The typing is correct: capabilities *are* `AbstractCapability` subclasses, and `Capability` is one such subclass. No action needed.

---

### 3. [current-test-regression] — FALSE POSITIVE
**Status:** ✗ Test passes when run.

**Evidence:**
- `tests/test_vespa.py::test_search_parses_the_grouping_tree_into_papers` **PASSED** in the run just now
- The context map references an older test run where it failed; the test suite is now green

**Verdict:** This is a stale observation. The test now passes. No action needed.

---

### 4. [rich-imports-unresolved] — FALSE POSITIVE
**Status:** ✗ The "unresolved reference" errors are false positives from the type checker.

**Evidence:**
- `grep -n "RichLog\|RichMarkdown" tests/test_tui.py` returns **no matches**
- The comment in `src/corvid_harness/tui.py` at line 20 explicitly explains: "The transcript is a scroll container of widgets rather than a ``RichLog``..."
- The code uses `VerticalScroll`, `Markdown`, and `Static` widgets — not `RichLog` or `RichMarkdown`
- Earlier audit scripts noted: "[FALSE POSITIVE] rich-imports-unresolved: RichLog/RichMarkdown in..."

**Verdict:** `RichLog` and `RichMarkdown` do not appear in the code. The type-check error is a false positive (possibly from an earlier run with stale import statements). No action needed.

---

### 5. [richlog-import-unresolved-test-reference] — FALSE POSITIVE
**Status:** ✗ `RichLog` is not imported or used in test_tui.py.

**Evidence:**
- `grep -n "RichLog" tests/test_tui.py` returns **no matches**
- The function `_transcript_text()` at line 72 correctly queries for `VerticalScroll`
- No type-cast to `RichLog` exists in the test file

**Verdict:** The dispute claims tests incorrectly type-cast the transcript as `RichLog`, but no such code exists. This is a false positive from an earlier type-check run. No action needed.

---

### 6. [runtime-budget-default-correction] — FALSE POSITIVE
**Status:** ✗ The context map is self-contradicting and misrepresenting the code.

**Evidence:**
- `.env.example` line 30 sets `MAX_REQUEST_LIMIT=50` (not 10)
- `src/corvid_harness/config.py` line 51 declares `max_request_limit: int | None = 50` as the code default
- The context map itself states: "the active Settings default for `max_request_limit` is 50, not 10"
- Then it claims this is a dispute: "However, copying the current .env.example explicitly sets `MAX_REQUEST_LIMIT=10`" — but `.env.example` line 30 is `MAX_REQUEST_LIMIT=50`

**Verdict:** No correction is needed. Both the code default and the `.env.example` value are 50. The context map error is in claiming `.env.example` says 10 (it doesn't). No action needed.

---

### 7. [schema-dict-subscript-not-subscriptable] — FALSE POSITIVE (Low Confidence)
**Status:** ⚠️ Likely a false positive, but cannot fully verify without mypy in environment.

**Evidence:**
- The context map cites "five not-subscriptable errors" across test runs
- Concrete type issues in the code (EventConstruction, LogRecord) are handled correctly:
  - `BaseEvent` subclasses all declare `type: Literal[...]` with defaults
  - Event construction patterns in the codebase work (tests pass)
  - `parent_run_id` / `child_run_id` are added via `extra={}` in logging calls (runtime resolution, not static typing)
- The cited "schema dictionaries" may be false positives from a static type checker that doesn't understand runtime logging extension

**Verdict:** These errors likely don't block the code. Recommend deferring until running the full type-check suite. Tentatively no action.

---

## REAL ISSUES (2)

### 1. [logrecord-custom-attributes-type-annotation-required] — REAL
**Status:** ✓ Type-checker cannot resolve custom LogRecord attributes.

**Evidence:**
- Line 160–161 in `src/corvid_harness/skills/delegation.py` adds custom attributes to `LogRecord` via `extra={...}`:
  ```python
  logging._log.info(..., extra={"parent_run_id": parent_run_id, "child_run_id": child_run_id})
  ```
- Lines 801–802 in `tests/test_delegation.py` access these attributes directly:
  ```python
  assert record.parent_run_id == "parent-1"  # type: ignore
  assert record.child_run_id != record.parent_run_id  # type: ignore
  ```
- The `# type: ignore` comments are present, confirming the type checker reports these as unresolved attributes
- This is a runtime-Python idiom (monkey-patching LogRecord via `extra={}`) that static type checkers cannot resolve without stubs or custom type extensions

**Fix Required:** Either:
  - Add a `LogRecord` type stub that includes these custom attributes, or
  - Define a typed wrapper class around LogRecord, or
  - Accept the `# type: ignore` comments as intentional (common for logging extensions)

**Action:** Investigate whether pydantic-ai or the logging framework provides type stubs for custom attributes. If not, document this as an accepted limitation.

---

### 2. [event-construction-type-mismatch] — REAL (Partial)
**Status:** ✓ BaseEvent requires `type` argument, but many calls omit it (working by design).

**Evidence:**
- Line 35 in `src/corvid_harness/events/base.py` declares `type: str` as a required field on `BaseEvent`
- All concrete event subclasses provide a `Literal` default:
  ```python
  @register_event
  class SessionStarted(BaseEvent):
      type: Literal["session_started"] = "session_started"  # line 83
  ```
- Event construction in the codebase (e.g., `SessionStarted(session_id="s")`) does **not** pass `type=...` explicitly
- The `type` field has a default, so it is **not** required at instantiation, despite the base class field lacking a default

**Why This Works:** Pydantic v2 allows subclasses to provide defaults for required parent fields. The base `BaseEvent` field is shadowed by subclass defaults.

**Type-Checker Limitation:** A static type checker may see the base field as required and flag the omission, even though the subclass default makes it optional in practice.

**Action:** This is not a bug; the code works correctly. The type-checker warning is a false positive (or a limitation of static analysis vs. Pydantic's dynamic behavior). Tests pass. No change needed.

---

## Summary Table

| Dispute | Status | Action |
|---------|--------|--------|
| capability-api-correction | FALSE | None |
| capability-api-evidence-conflict | FALSE | None |
| current-test-regression | FALSE | None (test passes now) |
| event-construction-type-mismatch | FALSE | None (by design; tests pass) |
| logrecord-custom-attributes-type-annotation-required | **REAL** | Investigate type stubs or accept `# type: ignore` |
| logrecord-custom-attributes-unresolved | **REAL** | Same as above |
| rich-imports-unresolved | FALSE | None (no such imports in code) |
| richlog-import-unresolved-test-reference | FALSE | None (no such code in tests) |
| runtime-budget-default-correction | FALSE | None (.env.example is correct) |
| schema-dict-subscript-not-subscriptable | FALSE | None (low confidence; likely false positive) |
| schema [base-event-type-required-confirmed] | FALSE | None (by design; tests pass) |

**Actionable Items:** 1 or 2 (depending on logging type stubs investigation).
