# Paper-to-Implementation Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make an indexed paper readable and interrogable, and write down the procedure that
carries one to a dated design doc.

**Architecture:** Three files of product code, no new runtime machinery. `read_paper` is a new
system skill that reads the manifest and the parsed-document cache ingestion already writes;
`search_papers` gains the `paper_ids` filter its client already supports; `paper_to_implementation`
is a `type: knowledge` manifest whose body is the procedure, served by the existing `read_skill`.
No new events, no projection, no `Deps` field, no Python orchestrator.

**Tech Stack:** Python 3.14, Pydantic v2, PydanticAI 2.27, `pytest`, `pytest-asyncio`, `FunctionModel`.

**Spec:** `docs/20260815-paper-to-implementation-workflow.md`

## Model assignment

Every file this plan creates is written out verbatim below, and every assertion is pinned to a
literal string in that content. Tasks 1 through 4 are transcription plus a red/green loop and are
sized for Haiku. Task 5 is not: it needs a live Vespa index, a judgement about whether a real
paper's outline actually reads well, and reconciliation against the spec.

| Task | Model | Why |
|---|---|---|
| 1. `paper_ids` on `search_papers` | Haiku | Two literal edits, two literal tests. |
| 2. `read_paper` outline | Haiku | Full file given; the tests pin the render format. |
| 3. `read_paper` section read | Haiku | Full diff given; the tests pin addressing and the cap. |
| 4. `paper_to_implementation` | Haiku | The manifest body is given verbatim. Do not paraphrase it. |
| 5. Verification | Opus, or a human | Live REPL run, output-quality judgement, doc reconciliation. |

A Haiku worker must not invent a message string, a render format, or a helper the plan does not
name. If a test fails against the code as written, the plan is wrong and it is worth stopping to
say so rather than editing the assertion.

## Global Constraints

- `read_paper` reads only `CorpusManifest` (`documents/manifest.py:56`) and the parsed cache under
  `corpus_root(workspace)` (`documents/ingest.py:57`). No embedder, no Vespa, no network. It must
  keep working while the index is down. Importing `documents.ingest` pulls in `httpx` and nothing
  heavier; `pymupdf4llm` stays unimported.
- Every path `read_paper` prints or accepts is the *rendered* path: the shared first segment
  stripped when all section paths share one, a section whose whole path is that segment labelled
  `Front Matter`, and a repeat of an already-used path suffixed ` (2)`, ` (3)`. Never mutate
  `documents/parsing.py`; the stored `section_path` feeds `embedding_input`
  (`documents/chunking.py:40`) and 87 papers' embeddings depend on it.
- **The rendered paths are the address space, so they must be unique.** Without the disambiguator,
  85 sections across 8 corpus papers share a path with another section and are permanently
  unreachable: an exact-path call returns the candidate list, and every candidate in it does the
  same. With it, all 2,560 sections are reachable by the exact path the outline prints.
- A section is capped at 8,000 characters, truncated with a marker naming the cut. The cap is a
  module constant with a justifying comment, following `_PASSAGE_CHARS = 400`
  (`search_papers/skill.py:29`).
- Section addressing is exact path first, then case-insensitive suffix on the rendered path. More
  than one suffix match returns the candidates in the outline's own format and reads nothing.
- A bare `paper_id` resolves against the manifest and the output states the version read. Two
  versions return the list and read nothing.
- Every failure is a returned string, never a raise: unknown paper, no cached parse, ambiguous
  section, unknown section. The register is `search_papers/skill.py:73-86`, where an unreachable
  index is an answer rather than a crash. An empty required argument is the one exception and
  raises `ValueError`, matching `search_papers/skill.py:52-55`.
- `read_paper`'s `description` is its search index (§4.2 of the spec). It must read as "read the
  full text of a paper already in the local arXiv corpus, section by section".
- `paper_to_implementation` declares `type: knowledge` and nothing executable: no `skill.py`, no
  `parameters`, no `entrypoint`, no `permissions`. It must produce no tool from
  `registry.build_tools()`.
- Neither new skill grants a blackboard repo. `read_paper` reads the filesystem through
  `ctx.workspace`; the workflow's memory write goes through the existing `remember` skill.
- Tests are `FunctionModel` under `agent.override`, never `TestModel` (CLAUDE.md). Skill unit tests
  follow the `_search_ctx` / `_StubRetrieval` pattern already in `tests/test_skills.py:1286-1321`.
- Fixture papers are written to a `tmp_path` corpus root. No test reads `deverino/corpus/`.
- Two skills join the system root. No existing test asserts a tool count or an exact
  `catalog_text()` string, and `read_skill` is already registered unconditionally
  (`skills/capability.py:90`), so the existing suite is unaffected. If something in
  `tests/test_skills.py` does break, that is a finding, not a test to adjust.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/deverino_v2/skills/system_skills/search_papers/SKILL.md` | Advertise `paper_ids` in the parameter schema. |
| `src/deverino_v2/skills/system_skills/search_papers/skill.py` | Pass `paper_ids` into the existing `QueryFilters` construction. |
| `src/deverino_v2/skills/system_skills/read_paper/SKILL.md` | New manifest: `paper_id` required, `section` optional. |
| `src/deverino_v2/skills/system_skills/read_paper/skill.py` | Version resolution, path rendering, outline, section addressing, cap. |
| `src/deverino_v2/skills/system_skills/paper_to_implementation/SKILL.md` | New `type: knowledge` manifest; the body is the eight-step procedure. |
| `tests/test_skills.py` | Extend the `search_papers` section; add a `read_paper` section and the knowledge-serving assertions. |

### Task 1: Scope a search to named papers

**Model:** Haiku.

**Files:**
- Modify: `src/deverino_v2/skills/system_skills/search_papers/SKILL.md:22-29`
- Modify: `src/deverino_v2/skills/system_skills/search_papers/skill.py:66-67`
- Modify: `tests/test_skills.py`, in the existing `# --- search_papers ---` section

**Interfaces:**
- Consumes `QueryFilters.paper_ids` (`vespa/models.py:68`), already applied by
  `_filter_clauses` (`vespa/client.py:65-66`).
- Produces no new symbol. `execute` keeps its `(ctx, arguments) -> str` signature.

- [ ] **Step 1: Write the pass-through and schema tests**

Append to the `search_papers` section of `tests/test_skills.py`, reusing the `_search_ctx`,
`_StubRetrieval`, and `_paper_result` helpers already defined there:

```python
async def test_search_papers_scopes_a_query_to_named_papers(tmp_path: Path):
    """paper_ids is what turns corpus search into interrogation of one paper.

    The versioned id is the only form the model ever holds: results render
    ``arXiv:2409.00872v2`` and ``read_paper`` requires it. The index keys chunks by the bare
    id, so passing the versioned form through unchanged matched nothing against a real
    corpus. The skill strips the version, and this asserts the form that reaches the index.
    """
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(
        _search_ctx(deps, retrieval),
        {"query": "memory eviction", "paper_ids": ["2409.00872v2"]},
    )

    filters = retrieval.calls[0]["filters"]
    assert filters.paper_ids == ("2409.00872",)
    assert filters.categories == ()


async def test_search_papers_accepts_a_bare_paper_id_unchanged(tmp_path: Path):
    """Stripping must not eat an id that never carried a version."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(
        _search_ctx(deps, retrieval),
        {"query": "memory eviction", "paper_ids": ["2409.00872"]},
    )

    assert retrieval.calls[0]["filters"].paper_ids == ("2409.00872",)


async def test_search_papers_sends_no_filters_when_none_are_given(tmp_path: Path):
    """An empty QueryFilters would put an empty where-clause on every plain search."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(_search_ctx(deps, retrieval), {"query": "memory eviction"})

    assert retrieval.calls[0]["filters"] is None


def test_search_papers_manifest_advertises_paper_ids(tmp_path: Path):
    """The model can only send an argument the frontmatter schema declares."""
    manifest = make_deps(tmp_path).skills.resolve("search_papers")

    assert manifest is not None
    assert "paper_ids" in manifest.parameters["properties"]
```

The third test fails when the `SKILL.md` change alone is reverted; the first fails when the
`skill.py` change alone is reverted.

- [ ] **Step 2: Run the focused tests and observe the failures**

Run: `uv run pytest tests/test_skills.py -q -k 'search_papers'`

Expected: FAIL. `filters` is `None` in the first test (categories were the only trigger) and
`paper_ids` is absent from the parsed schema in the third.

- [ ] **Step 3: Declare and pass the filter**

In `SKILL.md`, insert into `parameters.properties` between `categories` and `top_k`:

```yaml
    paper_ids:
      type: array
      items: {type: string}
      description: >-
        Restrict the search to specific papers by versioned arXiv id, e.g.
        ["2409.00872v2"]. Use this to put a question to one paper whose outline you have
        already read with `read_paper`.
```

In `skill.py`, add `import re` to the imports and this constant below `_PASSAGE_CHARS`:

```python
# The index stores the bare id in ``paper_id`` and the version beside it in ``version``
# (``vespa/app/schemas/paper_chunk.sd:9-19``), but every id the model has seen is versioned:
# results render ``arXiv:2605.19337v1`` and ``read_paper`` requires that form. Passing one
# through unchanged matched nothing at all, so the version is stripped here, at the boundary
# where a model-supplied id arrives.
_VERSION_SUFFIX = re.compile(r"v\d+$")
```

Then replace lines 66-67 with:

```python
    categories = tuple(str(item) for item in arguments.get("categories") or ())
    # ponytail: the version is dropped, not filtered on. The corpus holds one version per
    # paper, and a hit renders its own versioned id, so a scoped search that crossed versions
    # would say so. Add `version` to the clause if a second version is ever ingested.
    paper_ids = tuple(
        _VERSION_SUFFIX.sub("", str(item)) for item in arguments.get("paper_ids") or ()
    )
    filters = (
        QueryFilters(categories=categories, paper_ids=paper_ids)
        if categories or paper_ids
        else None
    )
```

Add one bullet to the `## When to use` block of `SKILL.md`:

```markdown
- Interrogating one paper you have already outlined with `read_paper`: pass its versioned id
  as `paper_ids` and ask where a specific idea lives in it.
```

- [ ] **Step 4: Run the focused tests**

Run: `uv run pytest tests/test_skills.py -q -k 'search_papers'`

Expected: PASS, including the four pre-existing `search_papers` tests.

- [ ] **Step 5: Commit the filter**

```bash
git add src/deverino_v2/skills/system_skills/search_papers tests/test_skills.py
git commit -m "Expose paper_ids on search_papers"
```

### Task 2: Outline a paper

**Model:** Haiku.

**Files:**
- Create: `src/deverino_v2/skills/system_skills/read_paper/SKILL.md`
- Create: `src/deverino_v2/skills/system_skills/read_paper/skill.py`
- Modify: `tests/test_skills.py`

**Interfaces:**
- Consumes `corpus_root()` (`documents/ingest.py:57`), `CorpusManifest.load/get/entries/read_parsed`
  (`documents/manifest.py:77, :96, :99, :159`), and `ParsedDocument` (`documents/models.py:67`).
- Produces `async execute(ctx: SkillContext, arguments: dict[str, Any]) -> str` plus the
  module-private `_resolve_entry`, `_rendered_paths`, `_listing`, `_header`, and `_outline`
  helpers Task 3 extends.
- Both reads are needed: `ParsedDocument` carries no title and no abstract
  (`documents/models.py:67-86`); those live on the manifest entry's `PaperMetadata`.

- [ ] **Step 1: Write the fixture builder and the outline tests**

Open a new `# --- read_paper ---` section in `tests/test_skills.py` after the `search_papers`
section. `_corpus` writes a manifest entry and a parsed cache to a `tmp_path` corpus root, with
every section path sharing a title root so the strip is exercised:

```python
# --- read_paper --------------------------------------------------------------

_TITLE = "SAGE: Self-evolving Agents"


def _corpus(tmp_path: Path, *, sections=None, versions=(2,), abstract="An abstract."):
    """Write a manifest + parsed cache under tmp_path's corpus root.

    Section paths are given as the part *after* the shared title root; the fixture prefixes
    the title so the render-side strip has something to remove. An empty path means the
    title-only section every real paper opens with.
    """
    from deverino_v2.documents.ingest import corpus_root
    from deverino_v2.documents.manifest import CorpusManifest
    from deverino_v2.documents.models import PaperMetadata, ParsedDocument, Section

    pairs = sections or [("", "Title block."), ("1 Introduction", "Intro.")]
    manifest = CorpusManifest(corpus_root(tmp_path))
    for version in versions:
        paper = PaperMetadata(
            paper_id="2409.00872",
            version=version,
            title=_TITLE,
            categories=("cs.CL",),
            abstract=abstract,
        )
        manifest.add(paper)
        manifest.advance(paper.versioned_id, "parsed", parser="pymupdf4llm")
        manifest.write_parsed(
            paper.versioned_id,
            ParsedDocument(
                paper_id=paper.paper_id,
                version=version,
                sections=tuple(
                    Section(path=_TITLE if not path else f"{_TITLE} > {path}", text=text)
                    for path, text in pairs
                ),
            ),
        )
    manifest.save()
    return manifest


def _read_paper_ctx(deps: Deps, **arguments):
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext

    return SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="read_paper",
        arguments=arguments,
        blackboard=SkillBlackboard(deps.blackboard, SkillPermissions.from_mapping(None)),
        retrieval=deps.retrieval,
    )


async def test_read_paper_outline_strips_the_shared_title_prefix(tmp_path: Path):
    """An outline of 36 lines each carrying a 70-char title prefix is unreadable."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title block."), ("3 Method > 3.1 Memory", "Mem.")])

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "3 Method > 3.1 Memory" in result
    assert f"{_TITLE} > 3 Method" not in result
    assert "Front Matter" in result  # the title-only section keeps an addressable label
    assert "arXiv:2409.00872v2" in result
    assert "An abstract." in result
    assert "(4 chars)" in result  # per-section counts are the parse-quality signal


async def test_read_paper_outline_disambiguates_repeated_paths(tmp_path: Path):
    """85 sections in 8 corpus papers share a path; without this they are unreachable."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("D Reference > }", "First."), ("D Reference > }", "Second.")])

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "D Reference > } (2)" in result


async def test_read_paper_resolves_a_bare_id_and_states_the_version(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872"})

    assert "arXiv:2409.00872v2" in result


async def test_read_paper_lists_versions_rather_than_guessing(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, versions=(1, 2))

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872"})

    assert "2409.00872v1" in result
    assert "2409.00872v2" in result
    assert "An abstract." not in result  # nothing was read


async def test_read_paper_reports_an_unknown_paper_without_raising(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(_read_paper_ctx(deps), {"paper_id": "1234.56789"})

    assert "not in the corpus" in result
    assert "search_papers" in result


async def test_read_paper_reports_a_missing_parse_and_points_at_the_index(tmp_path: Path):
    from deverino_v2.documents.ingest import corpus_root
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)
    (corpus_root(tmp_path) / "parsed" / "2409.00872v2.json").unlink()

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "no parsed text" in result
    assert "paper_ids" in result


async def test_read_paper_requires_a_paper_id(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    with pytest.raises(ValueError, match="paper_id"):
        await execute(_read_paper_ctx(make_deps(tmp_path)), {"paper_id": " "})
```

- [ ] **Step 2: Run the read_paper tests and observe the missing-module failure**

Run: `uv run pytest tests/test_skills.py -q -k 'read_paper'`

Expected: FAIL because `deverino_v2.skills.system_skills.read_paper` does not exist.

- [ ] **Step 3: Create the manifest**

`src/deverino_v2/skills/system_skills/read_paper/SKILL.md`, with exactly this content. The
description is the skill's search index, so it names the corpus and the two-step shape:

```markdown
---
name: read_paper
description: >-
  Read the full text of a paper already in the local arXiv corpus, section by section. Call
  it with a paper id alone for the outline: every section path with its size, plus the title
  and abstract. Call it again with `section` to read one of them. Use it after search_papers
  has named a paper worth reading properly.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    paper_id:
      type: string
      description: >-
        An arXiv id, versioned (`2409.00872v2`) or bare (`2409.00872`). A bare id resolves to
        the version held in the corpus, and the reply always states which version it read.
    section:
      type: string
      description: >-
        A section path copied from the outline. Omit it for the outline. An exact path wins;
        otherwise the value is matched as a case-insensitive suffix, so `3.1 Memory` reaches
        `3 Method > 3.1 Memory`.
  required: [paper_id]
entrypoint: {module: skill, function: execute}
---

# Skill: Read Paper (System)

## Purpose

Read a paper the corpus already holds. `search_papers` finds papers and shows the passages
that matched; this reads the paper itself, from the parsed text `deverino-ingest` cached on
disk. It needs no index and no network, so it works when Vespa is down.

## How to use it

Call it twice. The first call takes a paper id alone and returns the outline: the title, the
abstract, and every section path with its character count. The second call adds `section` and
returns that section's text.

Read two or three sections, not the whole paper. Papers in this corpus run 12,000 to 203,000
characters; the outline plus the sections that carry the mechanism is about 5,000.

## Reading the outline

The character counts are the parse-quality signal. A paper whose sections are evenly sized
parsed well. One section holding most of the text means the heading detection failed on that
PDF, and the outline is not a reliable map of it. Fall back to `search_papers` with
`paper_ids` set to this paper and let the index find the passage.

## Output

Section paths are printed with the paper's own title prefix removed, because the extractor
leaves it on every path. A repeated path is suffixed `(2)`, `(3)`. Pass back exactly what the
outline printed.

A section over 8,000 characters is truncated with a marker saying so. Use `search_papers` with
`paper_ids` to reach the rest.

## Notes

The corpus is a fixed snapshot. A paper that is not in it cannot be read here, and no amount
of retrying will fetch it.
```

- [ ] **Step 4: Create the skill module**

`src/deverino_v2/skills/system_skills/read_paper/skill.py`, with exactly this content. The
helpers are validated against all 87 corpus papers: the strip fires on 53 of them, the
disambiguator makes all 2,560 sections addressable by their exact printed path, and no path
renders empty.

```python
"""read_paper — read a paper the corpus already holds, section by section.

The two things ingestion writes are the two things this reads: the manifest entry (title,
abstract, categories) and the cached :class:`ParsedDocument` under ``<corpus>/parsed/``. No
embedder, no Vespa, no network. The paper on disk is the evidence and the index is only how it
was found, so this keeps answering while the index is down.

Two steps, the shape ``read_skill`` already establishes: a listing that names the addressable
parts, then a call that fetches one. Corpus papers run 12k to 203k characters over 3 to 107
sections, so the whole thing does not fit in a tool return.

Paths are rendered, not stored. ``drop_shared_root`` (``documents/parsing.py:84``) bails
whenever any section path lacks a ``" > "``, which is 85 of the 87 corpus papers, so the
paper's own title survives as a prefix on every other path. Repairing the parser would change
``section_path``, which feeds ``embedding_input`` (``documents/chunking.py:40``), and
invalidate embeddings already in the index. See
``docs/20260815-paper-to-implementation-workflow.md`` §4.2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deverino_v2.documents.ingest import corpus_root
from deverino_v2.documents.manifest import CorpusManifest, ManifestEntry
from deverino_v2.documents.models import ParsedDocument
from deverino_v2.skills import SkillContext

_OUTLINE_HINT = "call read_paper again with `section=` to read one"


def _resolve_entry(
    manifest: CorpusManifest, raw: str
) -> tuple[ManifestEntry | None, tuple[str, ...]]:
    """Resolve a versioned or bare arXiv id. Returns ``(entry, ambiguous_keys)``.

    A model supplies a bare id most of the time, so rejecting one would reject the common
    case. The traceability §5 step 2 asks for is met by the reply stating the version it read.
    """
    entry = manifest.get(raw)
    if entry is not None:
        return entry, ()
    matches = [e for e in manifest.entries() if e.paper.paper_id == raw]
    if len(matches) == 1:
        return matches[0], ()
    return None, tuple(sorted(e.key for e in matches))


def _rendered_paths(document: ParsedDocument) -> list[str]:
    """The addressable path per section: shared root stripped, repeats disambiguated.

    The rendered paths are the address space, so they have to be unique. 85 sections across 8
    corpus papers repeat a path (``}`` six times in ``2605.01920v1``, ``Base prompt:`` ten
    times in ``2605.10516v1``); without the suffix each of them answers an exact-path call
    with a candidate list whose every candidate does the same, and the section is unreachable.
    """
    paths = [section.path for section in document.sections]
    roots = {path.split(" > ", 1)[0] for path in paths}
    if len(roots) == 1 and len(paths) >= 2:
        paths = [
            path.split(" > ", 1)[1] if " > " in path else "Front Matter" for path in paths
        ]
    seen: dict[str, int] = {}
    rendered: list[str] = []
    for path in paths:
        seen[path] = seen.get(path, 0) + 1
        rendered.append(path if seen[path] == 1 else f"{path} ({seen[path]})")
    return rendered


def _listing(
    document: ParsedDocument, paths: Sequence[str], indices: Sequence[int]
) -> str:
    """One line per section: the addressable path and its size.

    Shared by the outline, the no-match reply, and the ambiguous reply, so a reply that lists
    candidates is directly usable as the next call's argument.
    """
    return "\n".join(
        f"  {paths[i]}  ({len(document.sections[i].text):,} chars)" for i in indices
    )


def _header(entry: ManifestEntry) -> str:
    categories = ", ".join(entry.paper.categories[:3])
    header = f"{entry.paper.title}\n  arXiv:{entry.key}"
    if categories:
        header += f" [{categories}]"
    return header


def _outline(entry: ManifestEntry, document: ParsedDocument, paths: Sequence[str]) -> str:
    total = sum(len(section.text) for section in document.sections)
    lines = [f"{_header(entry)} · {len(paths)} sections · {total:,} chars"]
    if document.diagnostic is not None:
        # One line, and no branching beyond it. No paper in the corpus carries a diagnostic,
        # so the branch that matters is the per-section counts below: a parse that failed
        # structurally shows up there as one section holding most of the text.
        lines.append(f"  parse diagnostic: {document.diagnostic}")
    if entry.paper.abstract:
        lines.append(f"\n{entry.paper.abstract}")
    lines.append(f"\nSections ({_OUTLINE_HINT}):")
    lines.append(_listing(document, paths, range(len(paths))))
    return "\n".join(lines)


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Return a paper's outline, or one of its sections."""
    paper_id = str(arguments.get("paper_id") or "").strip()
    if not paper_id:
        msg = "read_paper requires paper_id"
        raise ValueError(msg)

    manifest = CorpusManifest(corpus_root(ctx.workspace)).load()
    entry, versions = _resolve_entry(manifest, paper_id)
    if versions:
        listed = "\n".join(f"  {key}" for key in versions)
        return (
            f"read_paper: {paper_id} is in the corpus under more than one version. Pass one "
            f"of these exactly:\n{listed}"
        )
    if entry is None:
        return (
            f"read_paper: {paper_id} is not in the corpus ({len(manifest.entries())} "
            "papers). Find papers with search_papers; the corpus is a fixed snapshot of what "
            "was ingested."
        )

    raw = manifest.read_parsed(entry.key)
    if raw is None:
        return (
            f"read_paper: no parsed text cached for arXiv:{entry.key} (stage: {entry.stage})."
            " Run `deverino-ingest` to parse it, or use search_papers with "
            f'paper_ids=["{entry.key}"] for whatever is indexed.'
        )
    document = ParsedDocument.model_validate(raw)
    paths = _rendered_paths(document)

    return _outline(entry, document, paths)


__all__ = ["execute"]
```

- [ ] **Step 5: Run the read_paper tests**

Run: `uv run pytest tests/test_skills.py -q -k 'read_paper'`

Expected: PASS for the strip, the `Front Matter` label, the disambiguator, the bare-id
resolution and version echo, the two-version list, the unknown paper, the missing parse, and the
empty-argument raise. The `section` argument is accepted by the schema and ignored by `execute`
until Task 3.

- [ ] **Step 6: Commit the outline**

```bash
git add src/deverino_v2/skills/system_skills/read_paper tests/test_skills.py
git commit -m "Add read_paper with a paper outline"
```

### Task 3: Read one section

**Model:** Haiku.

**Files:**
- Modify: `src/deverino_v2/skills/system_skills/read_paper/skill.py`
- Modify: `tests/test_skills.py`

**Interfaces:**
- Extends `execute` with the `section` branch. Adds `_match_section` and the `_SECTION_CHARS`
  constant. No change to `_resolve_entry`, `_rendered_paths`, `_listing`, `_header`, or `_outline`.

- [ ] **Step 1: Write the addressing and cap tests**

Append to the `# --- read_paper ---` section:

```python
async def test_read_paper_reads_a_section_by_exact_path(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method > 3.1 Memory", "Slots evict on age.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3 Method > 3.1 Memory"}
    )

    assert "Slots evict on age." in result
    assert "arXiv:2409.00872v2" in result  # the version is stated on a section read too


async def test_read_paper_matches_a_section_by_case_insensitive_suffix(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method > 3.1 Memory", "Slots evict on age.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3.1 memory"}
    )

    assert "Slots evict on age." in result


async def test_read_paper_lists_candidates_rather_than_picking_one(tmp_path: Path):
    """Suffix collisions occur in 11 of 87 corpus papers; guessing would be silent."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(
        tmp_path,
        sections=[("2 Related > Memory", "Prior work."), ("3 Method > Memory", "Ours.")],
    )

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "Memory"}
    )

    assert "2 Related > Memory" in result
    assert "3 Method > Memory" in result
    assert "Prior work." not in result
    assert "Ours." not in result


async def test_read_paper_reaches_a_disambiguated_section(tmp_path: Path):
    """The path the outline printed is the path that reads it, repeats included."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("D Reference > }", "First."), ("D Reference > }", "Second.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "D Reference > } (2)"}
    )

    assert "Second." in result
    assert "First." not in result


async def test_read_paper_reports_an_unknown_section(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "Appendix C"}
    )

    assert "no section" in result
    assert "1 Introduction" in result  # the outline's own format, so the model can retry


async def test_read_paper_caps_a_runaway_section(tmp_path: Path):
    """The largest section in the corpus is 96,562 chars, about 24k tokens in one return."""
    from deverino_v2.skills.system_skills.read_paper.skill import _SECTION_CHARS, execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method", "x" * (_SECTION_CHARS + 500))])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3 Method"}
    )

    assert len(result) < _SECTION_CHARS + 1_000
    assert "truncated" in result
    assert "paper_ids" in result  # the marker names the way to get the rest
```

- [ ] **Step 2: Run the section tests and observe the ignored argument**

Run: `uv run pytest tests/test_skills.py -q -k 'read_paper'`

Expected: FAIL. `execute` still returns the outline for every call, so the section body, the
candidate list, the unknown-section message, and the truncation marker are all absent. Task 2's
tests still pass.

- [ ] **Step 3: Add the constant, the matcher, and the branch**

Add the constant below `_OUTLINE_HINT`:

```python
# One section, capped. The largest section in the local corpus is 96,562 characters, roughly
# 24k tokens in a single tool return, and 97.3% of sections are under this. `_MAX_PAYLOAD`
# (`events/base.py:27`) does not cover it: that truncates what reaches the event log, and the
# model still receives the whole string.
_SECTION_CHARS = 8_000
```

Add the matcher after `_rendered_paths`:

```python
def _match_section(paths: Sequence[str], wanted: str) -> list[int]:
    """Exact path first, then case-insensitive suffix on the rendered path.

    Exact wins outright so a path that is also the tail of a longer one stays addressable.
    Ordinals were measured and rejected: fewer than half the corpus's section leaves carry a
    numeric label, so ``"3.1"`` is unavailable in most papers.
    """
    exact = [i for i, path in enumerate(paths) if path == wanted]
    if exact:
        return exact
    needle = wanted.casefold()
    return [i for i, path in enumerate(paths) if path.casefold().endswith(needle)]
```

Replace the final `return _outline(entry, document, paths)` in `execute` with:

```python
    wanted = str(arguments.get("section") or "").strip()
    if not wanted:
        return _outline(entry, document, paths)

    matches = _match_section(paths, wanted)
    if not matches:
        listing = _listing(document, paths, range(len(paths)))
        return (
            f"read_paper: no section of arXiv:{entry.key} matches {wanted!r}. "
            f"Sections ({_OUTLINE_HINT}):\n{listing}"
        )
    if len(matches) > 1:
        return (
            f"read_paper: {wanted!r} matches more than one section of arXiv:{entry.key}. "
            f"Pass one of these paths exactly:\n{_listing(document, paths, matches)}"
        )

    index = matches[0]
    body = document.sections[index].text
    if len(body) > _SECTION_CHARS:
        body = (
            f"{body[:_SECTION_CHARS]}\n\n[truncated at {_SECTION_CHARS:,} of {len(body):,} "
            f'characters. Use search_papers with paper_ids=["{entry.key}"] to reach the rest '
            "of this section.]"
        )
    return f"{_header(entry)}\n\n{paths[index]}\n\n{body}"
```

- [ ] **Step 4: Run the read_paper tests**

Run: `uv run pytest tests/test_skills.py -q -k 'read_paper'`

Expected: PASS for exact path, suffix, case-insensitivity, the disambiguated path, the candidate
list, the unknown section, the cap and its marker, and every Task 2 test unchanged.

- [ ] **Step 5: Commit section reading**

```bash
git add src/deverino_v2/skills/system_skills/read_paper tests/test_skills.py
git commit -m "Read one paper section with bounded output"
```

### Task 4: Write down the procedure

**Model:** Haiku. The body below is the deliverable; transcribe it, do not rewrite it.

**Files:**
- Create: `src/deverino_v2/skills/system_skills/paper_to_implementation/SKILL.md`
- Modify: `tests/test_skills.py`

**Interfaces:**
- Consumes the 4d serving path: `SkillRegistry._register` (`skills/registry.py:121-130`),
  `SkillRegistry.knowledge` (`:178`), and `read_skill` (`skills/capability.py:52`).
- Produces no tool. This is the first `type: knowledge` manifest in the repo.

- [ ] **Step 1: Write the serving and non-tool tests**

Append a `# --- paper_to_implementation ---` section to `tests/test_skills.py`:

```python
# --- paper_to_implementation -------------------------------------------------


def test_paper_to_implementation_is_knowledge_not_a_tool(tmp_path: Path):
    """A knowledge skill is served by read_skill and never registered as a tool."""
    deps = make_deps(tmp_path)

    manifest = deps.skills.knowledge("paper_to_implementation")

    assert manifest is not None
    assert manifest.type == "knowledge"
    assert "paper_to_implementation" not in {t.name for t in deps.skills.build_tools()}
    assert "read_skill(name)" in deps.skills.catalog_text()


def test_paper_to_implementation_names_the_tool_at_every_step(tmp_path: Path):
    """The procedure is only useful if it names what to call; assert on the body directly."""
    manifest = make_deps(tmp_path).skills.knowledge("paper_to_implementation")

    assert manifest is not None
    for named in ("search_papers", "read_paper", "paper_ids", "remember", "docs/"):
        assert named in manifest.body


def test_read_skill_serves_the_paper_workflow(tmp_path: Path):
    """The 4d path reaches the procedure with no callable tool involved."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="read_skill", args={"name": "paper_to_implementation"}
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("how do I turn a paper into a design doc", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    # `ToolReturned.result` is truncated at `_MAX_PAYLOAD = 2000` (`events/base.py:27`), so
    # assert on the opening of the body here and on the whole of it in the test above.
    assert "search_papers" in returns[0].result
```

- [ ] **Step 2: Run the knowledge tests and observe the missing manifest**

Run: `uv run pytest tests/test_skills.py -q -k 'paper_to_implementation or paper_workflow'`

Expected: FAIL because `deps.skills.knowledge("paper_to_implementation")` returns `None`.

- [ ] **Step 3: Create the manifest**

`src/deverino_v2/skills/system_skills/paper_to_implementation/SKILL.md`, with exactly this
content. No `skill.py`, no `parameters`, no `entrypoint`, no `permissions`:

```markdown
---
name: paper_to_implementation
description: >-
  The procedure for carrying a paper from the indexed corpus through to a dated design doc in
  this workspace: locate it, outline it, read the mechanism, test it against this codebase,
  record the lead, write the doc, stop.
version: "1.0"
type: knowledge
---

# Paper to implementation

A paper becomes a change here the same way every other feature did: a dated design doc in
`docs/`, a human decision, then code. This is the procedure for the first half. It ends at the
doc.

One rule runs through all of it. **A retrieved passage is evidence, and a design decision is a
decision.** Nothing below turns a paper's claim into this repo's position. The doc you write
says what a paper claims and what adopting it would cost here.

## 1. Locate the paper

`search_papers` with the topic. Read the matched passages, not just the titles.

If nothing relevant comes back, say so and stop. The corpus is a fixed snapshot of what was
ingested, so an empty result is a coverage gap and not evidence that no such work exists.
Vector ranking always returns its nearest documents, so low scores across the board mean the
same thing as an empty result.

## 2. Pin the identity

Record the versioned id `read_paper` echoes back, `2409.00872v2` rather than `2409.00872`. A
claim about a paper is a claim about a version, and v1 and v2 of the same paper can disagree
about the thing you are quoting.

## 3. Outline it

`read_paper(paper_id)`. You get the abstract and every section path with its size.

Decide from that list which two or three sections carry the mechanism. Skip related work and
evaluation unless the question is about them.

Read the character counts as a parse-quality signal. Evenly sized sections parsed well. One
section holding most of the text means heading detection failed on that PDF and the outline is
not a reliable map of it; use `search_papers` with `paper_ids` set to this paper instead and
let the index find the passage.

## 4. Read the mechanism

`read_paper(paper_id, section=...)` for each section you chose, passing back exactly the path
the outline printed.

For anything the outline did not localise, `search_papers` with `paper_ids` set to this paper.
The outline tells you what a paper contains; a filtered query tells you where a specific idea
lives in it. Use both.

## 5. Test it against this workspace

This is the step that decides whether the idea survives, and it is the one worth spending time
on.

Read the code the idea would touch. Read the workspace's own `CLAUDE.md` and `AGENTS.md`, not
a remembered version of some other project's conventions. Then state plainly what the paper
assumes that this codebase does not provide: a component it needs, a scale it was measured at,
a guarantee it relies on, a cost it never had to pay.

An idea that needs three new subsystems to be worth anything here is a finding. Write it down
as one.

## 6. Record the lead

`remember` with a stable key in the `papers.harness.<feature>` namespace. Three things: the
versioned ids, one sentence on the mechanism, and the condition under which this becomes
relevant again.

Use the stable key so a later pass over the same paper supersedes this record instead of
accumulating beside it.

## 7. Write the design doc

`docs/YYYYMMDD-<idea>.md`, in the shape this repo already uses: what exists and where it stops,
the decision, what was rejected and why, what is still open, a verification plan.

Cite file paths with line numbers for every claim about this codebase, and versioned arXiv ids
for every claim about the paper. A claim with neither is a guess, and it will read like one.

## 8. Stop

The human decides. Do not start implementing, and do not treat writing the doc as approval to
write the code.
```

- [ ] **Step 4: Run the knowledge tests**

Run: `uv run pytest tests/test_skills.py -q -k 'paper_to_implementation or paper_workflow or catalog or read_skill'`

Expected: PASS, and the pre-existing catalog and `read_skill` tests still pass with one more
knowledge skill in the system root.

- [ ] **Step 5: Commit the procedure**

```bash
git add src/deverino_v2/skills/system_skills/paper_to_implementation tests/test_skills.py
git commit -m "Add the paper-to-implementation knowledge skill"
```

### Task 5: Verify through a realistic path

**Model:** Opus, or a human. This task judges whether the output is any good, which no assertion
in Tasks 1 through 4 covers, and it needs a running Vespa index.

**Files:**
- Modify: `docs/20260815-paper-to-implementation-workflow.md` only if implementation contradicts a
  stated decision
- Modify: `README.md` only if the skill inventory it lists is now wrong

**Interfaces:**
- Consumes every preceding task. Produces a verified feature and no doc drift.

- [ ] **Step 1: Drive the whole path against the real corpus**

Bring the index up (`docker compose up -d vespa`), run `uv run deverino-v2`, and follow the
procedure end to end on a paper the corpus actually holds:

```text
read_skill("paper_to_implementation")
search_papers(query=..., top_k=5)
read_paper(paper_id=<a versioned id from the results>)
read_paper(paper_id=..., section=<a mechanism section>)
search_papers(query=..., paper_ids=[<the same id>])
remember(kind="fact", stable_key="papers.harness.<feature>", content=...)
```

Judge three things by eye, none of which a unit test covers: whether a real 26-section outline
reads as a usable map of the paper, whether the section that comes back is the one the path
promised, and whether the filtered search returns passages from that paper alone. Pick a paper
with a known-bad parse too (`2605.15721v1` holds 56% of its text in one section) and confirm the
outline makes that visible without being told.

- [ ] **Step 2: Confirm the event sequence**

```bash
uv run python -c "
from pathlib import Path
from deverino_v2.deps import make_deps
deps = make_deps(Path('.'))
deps.bus.replay()
print([type(e.event).__name__ for e in deps.bus.store._events][-20:])
"
```

Expected: alternating `ToolCalled`/`ToolReturned` for each call above and a `MemoryRecorded` from
`remember`. No new event type appears, which is the design holding.

- [ ] **Step 3: Run the full suite and the checks**

Run: `uv run pytest -q`

Expected: PASS.

Run: `uv run ruff check .`

Expected: PASS at zero. No `noqa` without a stated reason.

Run: `uv run ty check src`

Expected: zero errors. The two nullable returns are the ones to watch: `manifest.get` gives
`ManifestEntry | None` and `read_parsed` gives `dict | None`, and both are narrowed before use.

- [ ] **Step 4: Review the diff and reconcile the docs**

Run `git diff main --stat`, then read every changed line. Confirm no unused import, no leftover
diagnostic print, and that `read_paper/skill.py` matches `search_papers/skill.py` in comment
density and error register.

Update `docs/20260815-paper-to-implementation-workflow.md` where implementation contradicted it.
One correction is already known and belongs in the same pass: §4.2's addressing rule needs the
uniqueness requirement that Tasks 2 and 3 implement, since exact-path addressing alone leaves 85
sections across 8 papers unreachable.

- [ ] **Step 5: Commit the verification**

```bash
git add docs src tests
git commit -m "Verify the paper-to-implementation workflow"
```

## Plan Self-Review

- Every §4.2 rule in the spec maps to a task: the strip and the version echo to Task 2, the cap and
  the addressing rules to Task 3, the description-as-search-index rule to Task 2's manifest.
- Path uniqueness is the one rule this plan adds to the spec. It was found by running the strip and
  the matcher over all 87 corpus papers, and it is a correctness fix rather than a refinement: 85
  sections are otherwise unreachable by any argument.
- Every rejected alternative in §6 stays rejected. No task adds an event type, a projection, a
  service, a `Deps` field, an orchestrator skill, or a change to `documents/parsing.py`.
- Each task's tests fail when only that task's product change is reverted. Task 1 splits into two
  product tests for exactly that reason: the manifest and the pass-through fail independently.
- No task builds shared test infrastructure beyond `_corpus` and `_read_paper_ctx`, both used by
  more than six tests, matching the existing `_search_ctx`/`_StubRetrieval` pair.
- The delegation gap (§7) stays untouched, and nothing here depends on it being fixed.

## Execution Handoff

Task 1 goes first because it is two lines and it is the fallback every `read_paper` failure message
points at, so shipping it first means no message in Tasks 2 and 3 advertises something that does not
yet work. Task 3 depends on Task 2's helpers. Task 4 is independent of all three and can run in
parallel with them. Task 5 depends on everything and changes model.
