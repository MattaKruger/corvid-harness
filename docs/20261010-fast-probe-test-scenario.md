# Fast-Probe — Fresh Session Test Scenarios

Test the `fast_probe` skill after loading it with `load_capability("skills")`.

---

## 1. Syntax mode — valid snippet

**Input:**
```
mode: "syntax"
snippet: "def foo(x: str) -> int: return len(x)"
```

**Expected:**
- `valid: true`
- `stage: "syntax"`
- `errors: []`
- Fast — no subprocess, returns within milliseconds.

---

## 2. Syntax mode — invalid snippet

**Input:**
```
mode: "syntax"
snippet: "x = "
```

**Expected:**
- `valid: false`
- `errors` contains `"Line 1: ..."` (mentions line number and syntax error)

---

## 3. Type-check mode — valid snippet

**Input:**
```
mode: "type_check"
snippet: "x: int = 1"
```

**Expected:**
- `valid: true`
- `stage: "type_check"`
- Temp file written to `_probe_temp/`, cleaned up after run.

**Check after:** Confirm `_probe_temp/` has no leftover files (or doesn't exist).

---

## 4. Type-check mode — invalid snippet

**Input:**
```
mode: "type_check"
snippet: "x: int = 'hello'"
```

**Expected:**
- `valid: false`
- `errors` is non-empty with at least one `ty` type-error diagnostic message (e.g. "not assignable to `int`" or similar).

---

## 5. Type-check mode — existing file

**Input:**
```
mode: "type_check"
file: "src/corvid_harness/skills/system_skills/fast_probe/_ty_check.py"
```

**Expected:**
- `valid: true`
- No temp file created (probes the file in place).

---

## 6. Import-resolve mode — stdlib

**Input:**
```
mode: "import_resolve"
snippet: "from pathlib import Path"
```

**Expected:**
- `valid: true`
- `stage: "import_resolve"`

Try also: `snippet: "os"`, `snippet: "import sys"`.

---

## 7. Import-resolve mode — workspace module

**Input:**
```
mode: "import_resolve"
snippet: "from corvid_harness.skills import SkillContext"
```

**Expected:**
- `valid: true`
- Output mentions resolution to a file path in the workspace.

---

## 8. Import-resolve mode — nonexistent module

**Input:**
```
mode: "import_resolve"
snippet: "import nonexistent_package_xyz_123"
```

**Expected:**
- `valid: false`
- `errors` contains `"No module named ..."`

---

## 9. Import-resolve mode — nonexistent attribute

**Input:**
```
mode: "import_resolve"
snippet: "from os import NonExistentName"
```

**Expected:**
- `valid: false`
- `errors` contains "has no attribute"

---

## 10. Test mode — identity edit (passes)

Pick a real test file and an identity edit (same content):

**Input:**
```
mode: "test"
file: "tests/test_fast_probe.py"
snippet: "<original content of test_fast_probe.py>"
test_path: "tests/test_fast_probe.py::TestSyntaxMode::test_valid_statement"
```

**Expected:**
- `valid: true`
- `stage: "test"`
- File content is restored to original (verify with `read_file` after).

---

## 11. Error — missing mode

**Input:**
```
snippet: "x = 1"
```
(no `mode`)

**Expected:**
- `valid: false`
- `errors` contains "mode is required"

---

## 12. Error — missing snippet and file

**Input:**
```
mode: "syntax"
```
(no `snippet` or `file`)

**Expected:**
- `valid: false`
- `errors` contains "Either snippet or file is required"

---

## 13. Error — test mode without file

**Input:**
```
mode: "test"
snippet: "x = 1"
test_path: "tests/test_fast_probe.py"
```
(no `file`)

**Expected:**
- `valid: false`
- `errors` contains "test mode requires a file"

---

## 14. Error — test mode without test_path

**Input:**
```
mode: "test"
file: "tests/test_fast_probe.py"
snippet: "x = 1"
```
(no `test_path`)

**Expected:**
- `valid: false`
- `errors` contains "test mode requires test_path"

---

## 15. Error — unknown mode

**Input:**
```
mode: "compile"
snippet: "x = 1"
```

**Expected:**
- `valid: false`
- `errors` contains "Unknown mode: compile"

---

## 16. Result envelope shape

Verify any call returns JSON with exactly these keys:

```
valid: bool
stage: str
output: str
errors: list[str]
warnings: list[str]
duration_ms: float
```

Example quick check:

```
mode: "syntax"
snippet: "x = 1"
```

Parse the result and confirm all six keys are present.