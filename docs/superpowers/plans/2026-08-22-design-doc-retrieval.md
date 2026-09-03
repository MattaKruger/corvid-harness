# Design-Doc Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hybrid BM25 + dense retrieval over this repository's 67 markdown design documents, reachable by the agent through a `search_docs` skill.

**Architecture:** A second Vespa document type (`design_doc`) alongside `paper_chunk`, with the existing `HttpVespaIndex`, `build_query_body`, and `RetrievalService` parameterised by a `CorpusSpec` rather than duplicated. The parameter is defaulted to `PAPERS` at every call site, so the arXiv path and its tests are behaviourally unchanged.

**Tech Stack:** Python 3.14, `uv`, Pydantic v2, Vespa (Docker), vLLM on the host serving `mlx-community/Qwen3-Embedding-0.6B-8bit` at 1024 dimensions, pytest.

**Spec:** `docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md`

## Global Constraints

- Python 3.14. `from __future__ import annotations` as the first statement in every module.
- PEP 604 unions (`str | None`) and PEP 585 generics (`list[str]`). No `Optional`, `List`, `Dict`, `Tuple`.
- ruff line-length 100. `uv run ruff check .` must end at zero findings; the baseline is zero.
- `uv run ty check src` must report zero errors. Suppressions are `# ty: ignore` with a same-line reason, reserved for deliberately unsound code.
- Pydantic `BaseModel` with `ConfigDict(frozen=True)` for anything serialized or persisted. Frozen slotted dataclass for in-process wiring values.
- Never `dict[str, Any]` across an internal boundary.
- All state changes go through `EventBus.publish()`. Nothing appends to a store or mutates a projection directly.
- Tests use `FunctionModel` under `agent.override(model=...)`. **Never `TestModel`** — it auto-calls every registered tool and with `FileSystem`/`Shell` attached that writes to the real workspace.
- Embedding width is 1024 and must equal `Settings.embedding_dimension` and the schema's tensor width.
- Module docstrings in this repo are architecture documentation. Every new module gets one stating the decision it encodes.
- Mark deliberate simplifications with a `ponytail:` comment naming the ceiling.

---

### Task 1: `CorpusSpec` and the parameterised Vespa boundary

Papers only. This task must change no observable behaviour; it exists so Task 2 has somewhere to plug in.

**Files:**
- Create: `src/corvid_harness/vespa/corpus.py`
- Modify: `src/corvid_harness/vespa/client.py` (lines 20-33, 55-66, 69-127, 130-141, 143-236)
- Modify: `src/corvid_harness/vespa/models.py` (add `clauses()` to `QueryFilters`; add `id_field` to `PaperResult.from_group`)
- Modify: `src/corvid_harness/vespa/__init__.py`
- Test: `tests/test_vespa.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `CorpusSpec[R]` (frozen slotted dataclass, fields `document_type: str`, `id_field: str`, `result: type[R]`); `PAPERS: CorpusSpec[PaperResult]`; protocols `GroupParser`, `Filters`, `FeedDocument`; `build_query_body(..., corpus: CorpusSpec = PAPERS)`; `HttpVespaIndex(base_url, *, client=None, corpus: CorpusSpec = PAPERS)`; `VespaIndex[R]`; `QueryFilters.clauses() -> tuple[str, ...]`; `PaperResult.from_group(group, *, rank_profile, id_field="paper_id")`.

- [ ] **Step 1: Write the failing regression test**

Add to `tests/test_vespa.py`:

```python
from corvid_harness.vespa.corpus import DESIGN_DOCS, PAPERS


def test_the_default_corpus_leaves_the_paper_query_unchanged():
    """Every existing call site omits `corpus`; the paper YQL must not move."""
    explicit = build_query_body(
        "x", embedding=[0.1], rank_profile="hybrid", filters=None, top_k=5, corpus=PAPERS
    )
    implicit = build_query_body(
        "x", embedding=[0.1], rank_profile="hybrid", filters=None, top_k=5
    )

    assert explicit == implicit
    assert "from paper_chunk where" in implicit["yql"]
    assert "group(paper_id)" in implicit["yql"]


def test_filters_render_their_own_yql_fragments():
    assert QueryFilters(categories=("cs.IR",)).clauses() == ('(categories contains "cs.IR")',)
    assert QueryFilters().clauses() == ()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_vespa.py -k "default_corpus or own_yql" -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corvid_harness.vespa.corpus'`

- [ ] **Step 3: Create `vespa/corpus.py`**

```python
"""Which corpus a Vespa query addresses.

The index, the query builder, and the result models must agree on three things: the Vespa
document type, the field the grouping clause keys on, and the model a group node parses
into. They travel together so ``HttpVespaIndex`` stays corpus-neutral without three loose
constructor arguments that could disagree with each other.

A frozen slotted dataclass rather than Pydantic: this is in-process wiring that crosses no
serialization boundary, per this repo's split between validated records and wiring types.

Adding a corpus is a constant here plus a schema; it is not a second client, a second
service, or a second event family. See
``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

from .models import DocResult, PaperResult, RankProfile


class GroupParser(Protocol):
    """A result model buildable from one node of Vespa's grouping tree."""

    @classmethod
    def from_group(
        cls, group: dict[str, Any], *, rank_profile: RankProfile, id_field: str
    ) -> Self: ...


class Filters(Protocol):
    """Metadata restrictions that render their own YQL fragments.

    The fragments live on the filter model rather than in the client because the field
    names they reference belong to a corpus, and the client no longer knows which one.
    """

    def clauses(self) -> tuple[str, ...]: ...


class FeedDocument(Protocol):
    """A document ready for ``/document/v1``: a derived id and a fields body."""

    @property
    def document_id(self) -> str: ...

    def to_fields(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class CorpusSpec[R: GroupParser]:
    """One addressable corpus in the index."""

    document_type: str
    id_field: str
    result: type[R]


PAPERS: CorpusSpec[PaperResult] = CorpusSpec("paper_chunk", "paper_id", PaperResult)
DESIGN_DOCS: CorpusSpec[DocResult] = CorpusSpec("design_doc", "doc_id", DocResult)

__all__ = [
    "DESIGN_DOCS",
    "PAPERS",
    "CorpusSpec",
    "FeedDocument",
    "Filters",
    "GroupParser",
    "Sequence",
]
```

Drop `Sequence` from the imports and `__all__` if it is unused after Task 2.

- [ ] **Step 4: Add `clauses()` to `QueryFilters` and `id_field` to `PaperResult.from_group`**

In `vespa/models.py`, on `QueryFilters`:

```python
    def clauses(self) -> tuple[str, ...]:
        """YQL fragments for the fields this corpus filters on."""
        rendered: list[str] = []
        if self.categories:
            terms = " or ".join(f'categories contains "{c}"' for c in self.categories)
            rendered.append(f"({terms})")
        if self.paper_ids:
            terms = " or ".join(f'paper_id contains "{p}"' for p in self.paper_ids)
            rendered.append(f"({terms})")
        return tuple(rendered)
```

On `PaperResult.from_group`, widen the signature and ignore the argument, since `paper_id`
is the only key this model has ever been grouped on:

```python
    @classmethod
    def from_group(
        cls, group: dict[str, Any], *, rank_profile: RankProfile, id_field: str = "paper_id"
    ) -> PaperResult:
```

Add to its docstring: `` `id_field` is accepted for the `GroupParser` protocol and is always
`paper_id` here; the group's `value` already carries the key. ``

- [ ] **Step 5: Parameterise `client.py`**

Replace `_DOCUMENT_TYPE = "paper_chunk"` (line 33) with nothing — the constant goes away.
Then:

```python
from .corpus import PAPERS, CorpusSpec, FeedDocument, Filters
from .models import FeedReport, QueryFilters, RankProfile   # PaperResult no longer needed here


class VespaIndex[R](Protocol):
    """Feed chunks in, get ranked results out."""

    async def feed_chunks(self, chunks: Sequence[FeedDocument]) -> FeedReport: ...

    async def document_count(self) -> int: ...

    async def search(
        self,
        query: str,
        *,
        embedding: Sequence[float] | None = None,
        rank_profile: RankProfile = "hybrid",
        filters: Filters | None = None,
        top_k: int = 20,
    ) -> list[R]: ...


def _filter_clause(filters: Filters | None) -> str:
    """Join a filter model's own fragments onto the YQL where clause."""
    if filters is None:
        return ""
    return "".join(f" and {clause}" for clause in filters.clauses())
```

In `build_query_body`, add `corpus: CorpusSpec = PAPERS` as the last keyword parameter and
use it in the two places the document type and grouping key appear:

```python
    grouping = (
        f"| all(group({corpus.id_field}) max({top_k}) order(-max(relevance()))"
        f" each(output(max(relevance()) as(best))"
        f" max({_HITS_PER_GROUP}) each(output(summary()))))"
    )

    body: dict = {
        "yql": f"select * from {corpus.document_type} where {where} {grouping}",
        ...
    }
```

Rename `_paper_groups` to `_result_groups` (one call site) and update its docstring's
`grouplist:paper_id` to `grouplist:<id field>`. Its body already matches on the
`grouplist:` prefix, so no logic changes.

In `HttpVespaIndex`:

```python
    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        corpus: CorpusSpec = PAPERS,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._corpus = corpus

    def _document_url(self, document_id: str) -> str:
        return (
            f"{self._base_url}/document/v1/{_NAMESPACE}"
            f"/{self._corpus.document_type}/docid/{document_id}"
        )
```

`feed_chunks` takes `Sequence[FeedDocument]`. `document_count`'s YQL uses
`self._corpus.document_type`. `search` takes `filters: Filters | None`, passes
`corpus=self._corpus` to `build_query_body`, and returns:

```python
        return [
            self._corpus.result.from_group(
                group, rank_profile=rank_profile, id_field=self._corpus.id_field
            )
            for group in _result_groups(payload)
        ]
```

- [ ] **Step 6: Make `RetrievalService` generic**

In `retrieval.py`, `class RetrievalService[R]:`, `index: VespaIndex[R]`, `filters: Filters | None`,
and `async def search(...) -> list[R]`. The body does not change. Import `Filters` from
`.vespa.corpus` and drop the `QueryFilters`/`PaperResult` imports if unused.

- [ ] **Step 7: Export from `vespa/__init__.py`**

Add `CorpusSpec`, `PAPERS`, `DESIGN_DOCS` to the imports and `__all__`.

- [ ] **Step 8: Run the full Vespa and retrieval suites**

Run: `uv run pytest tests/test_vespa.py tests/test_retrieval.py -v`
Expected: PASS, including every pre-existing test unchanged. A failure in a pre-existing test means the default is not actually transparent.

- [ ] **Step 9: Lint, type-check, commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/vespa/corpus.py src/corvid_harness/vespa/client.py src/corvid_harness/vespa/models.py src/corvid_harness/vespa/__init__.py src/corvid_harness/retrieval.py tests/test_vespa.py
git commit -m "refactor: parameterise the Vespa boundary by corpus"
```

---

### Task 2: Document-corpus models

**Files:**
- Modify: `src/corvid_harness/vespa/models.py`
- Test: `tests/test_vespa.py`

**Interfaces:**
- Consumes: `RankProfile` from Task 1's untouched `models.py`; `DocChunk` from Task 6 (forward reference only — define `DocChunk` here in Step 3 and move it in Task 6 if it reads better there; this plan keeps it in `documents/design_docs.py`, so Task 2 imports it under `TYPE_CHECKING` and Task 6 must land before the ingest path runs).
- Produces: `DocHit`, `DocResult`, `DocFilters`, `IndexedDesignDoc`.

**Ordering note:** `IndexedDesignDoc.chunk` is typed `DocChunk`, defined in Task 6. Implement Task 6 before Task 2 if you prefer a green suite at every commit; the tests in this task construct `DocChunk` directly.

- [ ] **Step 1: Write the failing tests**

```python
def test_doc_filters_render_topic_and_supersession():
    assert DocFilters(topic_slug="context-map").clauses() == (
        '(topic_slug contains "context-map")',
    )
    assert DocFilters(include_superseded=False).clauses() == ("superseded = false",)
    # The default filters nothing, so an unfiltered search sees the whole corpus.
    assert DocFilters().clauses() == ()


def test_doc_query_addresses_the_design_doc_schema():
    body = build_query_body(
        "how is the context map bounded",
        embedding=[0.1],
        rank_profile="hybrid",
        filters=DocFilters(include_superseded=False),
        top_k=5,
        corpus=DESIGN_DOCS,
    )

    assert "from design_doc where" in body["yql"]
    assert "group(doc_id)" in body["yql"]
    assert "superseded = false" in body["yql"]


def test_doc_result_parses_a_grouping_node():
    group = {
        "id": "group:string:20260820-context-map-cartographer-design",
        "value": "20260820-context-map-cartographer-design",
        "fields": {"best": 0.71},
        "children": [
            {
                "id": "hitlist:hits",
                "children": [
                    {
                        "relevance": 0.71,
                        "fields": {
                            "chunk_id": "20260820-context-map-cartographer-design#2",
                            "doc_id": "20260820-context-map-cartographer-design",
                            "title": "Context-map Cartographer",
                            "rel_path": "docs/20260820-context-map-cartographer-design.md",
                            "topic_slug": "context-map",
                            "doc_date": 1755648000,
                            "superseded": False,
                            "section_path": "Design > Refresh",
                            "chunk_text": "The distiller runs on a bounded evidence window.",
                        },
                    }
                ],
            }
        ],
    }

    result = DocResult.from_group(group, rank_profile="hybrid", id_field="doc_id")

    assert result.doc_id == "20260820-context-map-cartographer-design"
    assert result.title == "Context-map Cartographer"
    assert result.rel_path == "docs/20260820-context-map-cartographer-design.md"
    assert result.topic_slug == "context-map"
    assert result.superseded is False
    assert result.relevance == pytest.approx(0.71)
    assert result.hits[0].section_path == "Design > Refresh"
    assert result.hits[0].rank_profile == "hybrid"


def test_indexed_design_doc_derives_an_idempotent_document_id():
    from corvid_harness.documents.design_docs import DocChunk

    doc = IndexedDesignDoc(
        chunk=DocChunk(
            chunk_id="20260820-context-map-cartographer-design#0",
            doc_id="20260820-context-map-cartographer-design",
            ordinal=0,
            title="Context-map Cartographer",
            rel_path="docs/20260820-context-map-cartographer-design.md",
            topic_slug="context-map",
            doc_date=1755648000,
            superseded=False,
            section_path="Design",
            text="body",
            chunking_version="1",
            parser_version="1",
        ),
        embedding=(0.1, 0.2),
    )

    assert doc.document_id == "20260820-context-map-cartographer-design-0"
    fields = doc.to_fields()
    assert fields["doc_id"] == "20260820-context-map-cartographer-design"
    assert fields["superseded"] is False
    # An indexed dense tensor is fed as an object; a bare array is rejected opaquely.
    assert fields["embedding"] == {"values": [0.1, 0.2]}
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_vespa.py -k "doc_filters or doc_query or doc_result or indexed_design" -v`
Expected: FAIL — `ImportError: cannot import name 'DocFilters'`

- [ ] **Step 3: Add the models to `vespa/models.py`**

```python
class DocFilters(BaseModel):
    """Metadata restrictions for the design-doc corpus.

    ``include_superseded`` defaults to True so an unfiltered search sees everything; the
    superseded flag is a declaration a document makes about itself, not a reason to hide it
    from a reader who asked a direct question.
    """

    model_config = ConfigDict(frozen=True)

    topic_slug: str = ""
    include_superseded: bool = True

    def clauses(self) -> tuple[str, ...]:
        rendered: list[str] = []
        if self.topic_slug:
            rendered.append(f'(topic_slug contains "{self.topic_slug}")')
        if not self.include_superseded:
            rendered.append("superseded = false")
        return tuple(rendered)


class DocHit(BaseModel):
    """One retrieved passage of a design document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    title: str
    rel_path: str = ""
    section_path: str = ""
    text: str = ""
    relevance: float = 0.0
    rank_profile: RankProfile = "hybrid"

    @classmethod
    def from_child(cls, child: dict[str, Any], *, rank_profile: RankProfile) -> DocHit:
        fields = child.get("fields", {})
        return cls(
            chunk_id=fields.get("chunk_id", ""),
            doc_id=fields.get("doc_id", ""),
            title=fields.get("title", ""),
            rel_path=fields.get("rel_path", ""),
            section_path=fields.get("section_path", ""),
            text=fields.get("chunk_text", ""),
            relevance=float(child.get("relevance", 0.0)),
            rank_profile=rank_profile,
        )


class DocResult(BaseModel):
    """Passage hits grouped to the design document that owns them.

    No ``version`` field: documents do not have versions, so ``group(doc_id)`` is a unique
    key and the collapse caveat that applies to :class:`PaperResult` does not arise here.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str = ""
    rel_path: str = ""
    topic_slug: str = ""
    doc_date: int = 0
    superseded: bool = False
    relevance: float = 0.0
    hits: tuple[DocHit, ...] = ()

    @classmethod
    def from_group(
        cls, group: dict[str, Any], *, rank_profile: RankProfile, id_field: str = "doc_id"
    ) -> DocResult:
        """Build a document from one ``group:string:<doc_id>`` node.

        Identity and lineage come off the best hit rather than the group, because the
        grouping key is ``doc_id`` alone. ``relevance`` is the group's ``best`` aggregate:
        one passage that answers the question beats five weak mentions.
        """
        hitlists = [
            child
            for child in group.get("children", ())
            if str(child.get("id", "")).startswith("hitlist:")
        ]
        hits = tuple(
            DocHit.from_child(child, rank_profile=rank_profile)
            for hitlist in hitlists
            for child in hitlist.get("children", ())
            if "fields" in child
        )
        best_fields = next(
            (
                child["fields"]
                for hitlist in hitlists
                for child in hitlist.get("children", ())
                if "fields" in child
            ),
            {},
        )
        return cls(
            doc_id=str(group.get("value", "")),
            title=best_fields.get("title", ""),
            rel_path=best_fields.get("rel_path", ""),
            topic_slug=best_fields.get("topic_slug", ""),
            doc_date=int(best_fields.get("doc_date", 0)),
            superseded=bool(best_fields.get("superseded", False)),
            relevance=float(group.get("fields", {}).get("best", 0.0)),
            hits=hits,
        )


class IndexedDesignDoc(BaseModel):
    """A design-document chunk paired with its embedding, ready to feed."""

    model_config = ConfigDict(frozen=True)

    chunk: DocChunk
    embedding: tuple[float, ...]

    @property
    def document_id(self) -> str:
        """Derived, so re-feeding a document overwrites rather than duplicates."""
        return f"{self.chunk.doc_id}-{self.chunk.ordinal}"

    def to_fields(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "ordinal": self.chunk.ordinal,
            "title": self.chunk.title,
            "rel_path": self.chunk.rel_path,
            "topic_slug": self.chunk.topic_slug,
            "doc_date": self.chunk.doc_date,
            "superseded": self.chunk.superseded,
            "section_path": self.chunk.section_path,
            "chunk_text": self.chunk.text,
            "parser_version": self.chunk.parser_version,
            "chunking_version": self.chunk.chunking_version,
            "embedding": {"values": list(self.embedding)},
        }
```

Import `DocChunk` at the top: `from ..documents.design_docs import DocChunk`. This mirrors
`IndexedChunk`'s existing `from ..documents.models import Chunk`, so the dependency direction
is unchanged. Extend `__all__` with the four new names.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_vespa.py -v`
Expected: PASS

- [ ] **Step 5: Lint, type-check, commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/vespa/models.py tests/test_vespa.py
git commit -m "feat: add design-doc corpus models"
```

---

### Task 3: The `design_doc` schema

**Files:**
- Create: `src/corvid_harness/vespa/app/schemas/design_doc.sd`
- Modify: `src/corvid_harness/vespa/app/services.xml:17-19`
- Test: `tests/test_vespa.py`

**Interfaces:**
- Consumes: nothing at the Python level.
- Produces: a Vespa document type named `design_doc` with fields `chunk_id`, `doc_id`, `ordinal`, `title`, `rel_path`, `topic_slug`, `doc_date`, `superseded`, `section_path`, `chunk_text`, `parser_version`, `chunking_version`, `embedding`, and rank profiles `bm25`, `dense`, `hybrid`.

- [ ] **Step 1: Write the failing tests**

```python
def test_application_package_contains_the_design_doc_schema():
    import io

    with zipfile.ZipFile(io.BytesIO(package())) as archive:
        names = set(archive.namelist())
        schema = archive.read("schemas/design_doc.sd").decode()
        services = archive.read("services.xml").decode()

    assert "schemas/design_doc.sd" in names
    for profile in ("rank-profile bm25", "rank-profile dense", "rank-profile hybrid"):
        assert profile in schema
    # Undeclared in services.xml the schema deploys and is then unqueryable.
    assert '<document type="design_doc" mode="index"/>' in services


def test_design_doc_schema_indexes_the_section_path():
    """A markdown header path is query-matching text, unlike a paper's "3.2 Method"."""
    schema = (APP_DIR / "schemas" / "design_doc.sd").read_text(encoding="utf-8")

    section = schema.split("field section_path")[1].split("}")[0]
    assert "index" in section
    assert "fields: title, section_path, chunk_text" in schema


def test_design_doc_tensor_width_matches_the_configured_dimension():
    from corvid_harness.config import Settings

    schema = (APP_DIR / "schemas" / "design_doc.sd").read_text(encoding="utf-8")
    dimension = Settings(_env_file=None).embedding_dimension

    assert f"tensor<float>(x[{dimension}])" in schema
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_vespa.py -k design_doc -v`
Expected: FAIL — `KeyError: "There is no item named 'schemas/design_doc.sd' in the archive"`

- [ ] **Step 3: Create `design_doc.sd`**

```
schema design_doc {

    document design_doc {

        field chunk_id type string {
            indexing: summary | attribute
        }

        field doc_id type string {
            indexing: summary | attribute
            attribute: fast-search
        }

        field ordinal type int {
            indexing: summary | attribute
        }

        # The readable identity of a hit, and the field a query naming a document by its
        # title should match on.
        field title type string {
            indexing: summary | index
            index: enable-bm25
        }

        # Workspace-relative path. There is no read_doc tool: the model reads this with the
        # framework filesystem capability, which is why the path is summarised.
        field rel_path type string {
            indexing: summary | attribute
        }

        # First two hyphen-separated tokens of the filename after its date prefix. Clusters
        # related documents (every context-map document shares "context-map") without
        # parsing document kind.
        field topic_slug type string {
            indexing: summary | attribute
            attribute: fast-search
        }

        field doc_date type long {
            indexing: summary | attribute
        }

        # Set only from a document's own "**Superseded by:**" or "**Status:** Superseded"
        # header line. A declaration, never an inference from cluster position.
        field superseded type bool {
            indexing: summary | attribute
        }

        # Indexed with BM25, unlike the paper schema's attribute-only section_path: a
        # markdown header path ("Event-spine invariants > Projections") is text a query
        # legitimately matches on, whereas "3.2 Method" is not.
        field section_path type string {
            indexing: summary | index
            index: enable-bm25
        }

        field chunk_text type string {
            indexing: summary | index
            index: enable-bm25
        }

        field parser_version type string {
            indexing: summary | attribute
        }

        field chunking_version type string {
            indexing: summary | attribute
        }

        # Width must match Settings.embedding_dimension (Qwen3-Embedding-0.6B: 1024). Fed
        # with the document rather than declared synthetic, matching paper_chunk.sd: the
        # Vespa-native embedder path is deliberately not taken.
        field embedding type tensor<float>(x[1024]) {
            indexing: attribute | index
            attribute {
                distance-metric: angular
            }
            index {
                hnsw {
                    max-links-per-node: 16
                    neighbors-to-explore-at-insert: 200
                }
            }
        }
    }

    fieldset default {
        fields: title, section_path, chunk_text
    }

    rank-profile bm25 {
        first-phase {
            expression: bm25(title) + bm25(section_path) + bm25(chunk_text)
        }
    }

    rank-profile dense {
        inputs {
            query(q) tensor<float>(x[1024])
        }
        first-phase {
            expression: closeness(field, embedding)
        }
    }

    # Weights carried over from paper_chunk.sd unchanged. They are calibration points, not
    # settled values, and there is no measurement for this corpus yet — Phase 2 of the spec
    # is what would move them. bm25 is unbounded while closeness is 0..1, so the lexical
    # side is normalized before combining rather than summed raw.
    rank-profile hybrid inherits dense {
        inputs {
            query(q) tensor<float>(x[1024])
            query(bm25_weight) double: 0.4
            query(dense_weight) double: 0.6
        }
        first-phase {
            expression {
                query(bm25_weight)
                    * (1 - 1 / (1 + bm25(title) + bm25(section_path) + bm25(chunk_text)))
                + query(dense_weight) * closeness(field, embedding)
            }
        }
    }
}
```

- [ ] **Step 4: Declare the type in `services.xml`**

Add one line inside the existing `<documents>` clause, leaving the cluster id alone:

```xml
    <documents>
      <document type="paper_chunk" mode="index"/>
      <!-- Design documents share the cluster. Renaming `content id="papers"` is destructive
           in Vespa and would cost a full re-ingest of the arXiv corpus, embeddings included.
           ponytail: the name is now wrong; a second cluster if the corpora ever need
           separate resource limits. -->
      <document type="design_doc" mode="index"/>
    </documents>
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_vespa.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/vespa/app tests/test_vespa.py
git commit -m "feat: add the design_doc Vespa schema"
```

---

### Task 4: Fence-aware splitting

**Files:**
- Modify: `src/corvid_harness/documents/chunking.py:43-64` (rename `_split`, add `fences`)
- Modify: `src/corvid_harness/documents/chunking.py:76` (caller)
- Modify: `src/corvid_harness/documents/__init__.py`
- Test: `tests/test_documents.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `split_text(text: str, *, fences: bool = False) -> list[str]`, exported from `corvid_harness.documents`.

- [ ] **Step 1: Write the failing tests**

```python
from corvid_harness.documents.chunking import MAX_CHUNK_CHARS, split_text


def test_split_text_defaults_leave_paper_behaviour_unchanged():
    text = "\n\n".join(["para " * 200] * 5)

    assert split_text(text) == split_text(text, fences=False)
    assert len(split_text(text)) > 1


def test_fence_aware_splitting_never_breaks_a_code_block():
    prose = "word " * 400
    block = "```python\n" + "x = 1\n" * 300 + "```"
    text = f"{prose}\n\n{block}\n\n{prose}"

    for piece in split_text(text, fences=True):
        assert piece.count("```") % 2 == 0, piece[:200]


def test_fence_aware_splitting_keeps_an_oversized_block_whole():
    """A fenced block longer than the ceiling is emitted intact rather than cut."""
    block = "```\n" + "y = 2\n" * 900 + "```"

    pieces = split_text(block, fences=True)

    assert len(pieces) == 1
    assert len(pieces[0]) > MAX_CHUNK_CHARS
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_documents.py -k "split_text or fence" -v`
Expected: FAIL — `ImportError: cannot import name 'split_text'`

- [ ] **Step 3: Implement**

Rename `_split` to `split_text` and add the flag. Replace the body's paragraph loop source
with a fence-aware unit list:

```python
def _units(text: str, *, fences: bool) -> list[str]:
    """The indivisible pieces a section is assembled from.

    Paragraphs, except that a fenced code block is one unit however long it is. Splitting
    mid-fence produces two chunks that each look like broken code, and an unbalanced fence
    also breaks any renderer downstream.
    """
    if not fences:
        return text.split("\n\n")

    units: list[str] = []
    buffer: list[str] = []
    in_fence = False
    for paragraph in text.split("\n\n"):
        buffer.append(paragraph)
        # A fence marker count that is odd flips the state; a paragraph holding a whole
        # ```...``` block has an even count and closes itself.
        if paragraph.count("```") % 2:
            in_fence = not in_fence
        if not in_fence:
            units.append("\n\n".join(buffer))
            buffer = []
    if buffer:
        # An unterminated fence: emit what is left rather than dropping it.
        units.append("\n\n".join(buffer))
    return units


def split_text(text: str, *, fences: bool = False) -> list[str]:
    """Break an oversized section into overlapping pieces at paragraph boundaries.

    ``fences=True`` treats a fenced code block as indivisible, which markdown design
    documents need and PDF-extracted papers do not. Defaulted off so paper chunk boundaries
    do not move and ``CHUNKING_VERSION`` does not have to be bumped.
    """
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    pieces: list[str] = []
    current = ""
    for unit in _units(text, fences=fences):
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= MAX_CHUNK_CHARS or not current:
            current = candidate
            continue
        pieces.append(current)
        current = f"{current[-OVERLAP_CHARS:]}\n\n{unit}"

    if current:
        if pieces and len(current) < MIN_CHUNK_CHARS:
            pieces[-1] = f"{pieces[-1]}\n\n{current}"
        else:
            pieces.append(current)
    return pieces
```

Update the caller at line 76 to `split_text(section.text)` and add `split_text` to
`chunking.py`'s `__all__` and to `documents/__init__.py`'s imports and `__all__`.

**Note on the overlap:** with `fences=True` the `current[-OVERLAP_CHARS:]` carry-over can
still land inside a fence, which is why the test asserts on balanced counts per piece rather
than on exact boundaries. If a carried-over tail opens an unbalanced fence, the assertion
will catch it and the fix is to skip the overlap when the tail contains an odd marker count.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_documents.py -v`
Expected: PASS, including the pre-existing `test_chunk_document_splits_an_oversized_section_and_keeps_its_path`.

- [ ] **Step 5: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/documents/chunking.py src/corvid_harness/documents/__init__.py tests/test_documents.py
git commit -m "feat: fence-aware text splitting behind a defaulted flag"
```

---

### Task 5: Parameterise `split_sections`

**Files:**
- Modify: `src/corvid_harness/documents/parsing.py:52-82`
- Test: `tests/test_documents.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `split_sections(markdown: str, *, min_chars: int = _MIN_SECTION_CHARS, exclude: re.Pattern[str] | None = _EXCLUDED) -> list[Section]`.

- [ ] **Step 1: Write the failing tests**

```python
from corvid_harness.documents.parsing import split_sections


def test_split_sections_defaults_still_drop_short_and_excluded_sections():
    markdown = "# T\n\n## Decision\n\nShort.\n\n## References\n\n" + "x " * 200

    paths = [section.path for section in split_sections(markdown)]

    assert "T > Decision" not in paths
    assert "T > References" not in paths


def test_a_short_decision_section_survives_for_design_documents():
    """Dropping the decision from a decision record is the worst failure available."""
    markdown = "# Tool-failure Semantics\n\n## Decision\n\nDefer implementation.\n"

    sections = split_sections(markdown, min_chars=1, exclude=None)

    assert any(
        section.path.endswith("Decision") and "Defer implementation." in section.text
        for section in sections
    )


def test_design_documents_keep_their_references_sections():
    markdown = "# D\n\n## References\n\nSee arXiv:2501.01880.\n"

    paths = [section.path for section in split_sections(markdown, min_chars=1, exclude=None)]

    assert "D > References" in paths
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_documents.py -k "short_decision or references_sections" -v`
Expected: FAIL — `TypeError: split_sections() got an unexpected keyword argument 'min_chars'`

- [ ] **Step 3: Implement**

```python
def split_sections(
    markdown: str,
    *,
    min_chars: int = _MIN_SECTION_CHARS,
    exclude: re.Pattern[str] | None = _EXCLUDED,
) -> list[Section]:
    """Split markdown into heading-delimited sections, nesting tracked.

    Both knobs exist because this splitter serves two corpora. The defaults are the paper
    settings: short runs are page artifacts and reference lists retrieve badly. Design
    documents pass ``min_chars=1, exclude=None`` — a two-line ``## Decision`` section is the
    most valuable thing in a decision record, and a document's References section is content
    rather than noise.
    """
```

In `emit`, replace `len(body) < _MIN_SECTION_CHARS` with `len(body) < min_chars` and guard
the exclusion with `if exclude is not None and exclude.match(leaf.strip()): return`. Also
skip an empty body when `min_chars` is 1: keep `if not body: return` as the first check.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_documents.py -v`
Expected: PASS, including the pre-existing `test_split_sections_tracks_heading_nesting`.

- [ ] **Step 5: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/documents/parsing.py tests/test_documents.py
git commit -m "feat: parameterise section splitting for a second corpus"
```

---

### Task 6: `documents/design_docs.py`

**Files:**
- Create: `src/corvid_harness/documents/design_docs.py`
- Modify: `src/corvid_harness/documents/__init__.py`
- Test: `tests/test_design_docs.py`

**Interfaces:**
- Consumes: `split_sections` (Task 5), `split_text` (Task 4), `Section`.
- Produces: `DOC_PARSER_VERSION: str`, `DOC_CHUNKING_VERSION: str`, `DocChunk`, `DesignDocMetadata`, `topic_slug(stem) -> str`, `doc_date(stem) -> int`, `declares_superseded(text) -> bool`, `read_design_docs(root) -> list[tuple[DesignDocMetadata, str]]`, `chunk_design_doc(metadata, body) -> list[DocChunk]`, `doc_embedding_input(chunk) -> str`.

- [ ] **Step 1: Write the failing tests** (`tests/test_design_docs.py`)

```python
"""Tests for the design-doc corpus: identity, lineage, and chunking."""

from __future__ import annotations

from pathlib import Path

from corvid_harness.documents.design_docs import (
    DOC_CHUNKING_VERSION,
    DesignDocMetadata,
    chunk_design_doc,
    declares_superseded,
    doc_date,
    doc_embedding_input,
    read_design_docs,
    topic_slug,
)


# --- Identity derived from the filename --------------------------------------


def test_topic_slug_is_the_first_two_tokens_after_the_date():
    assert topic_slug("20260820-context-map-cartographer-design") == "context-map"
    assert topic_slug("20261010-context-map-evictor-design") == "context-map"
    assert topic_slug("2026-08-20-context-map-eval-dataset") == "context-map"
    assert topic_slug("20260816-ttt-embed-design") == "ttt-embed"
    assert topic_slug("20250110-ttt-embed-design-exploration") == "ttt-embed"


def test_a_document_with_no_date_prefix_clusters_on_its_own_name():
    assert topic_slug("diagrams") == "diagrams"
    assert topic_slug("test-infra-reorg") == "test-infra"


def test_doc_date_reads_both_filename_conventions():
    assert doc_date("20260820-context-map-cartographer-design") == 1755648000
    assert doc_date("2026-08-20-context-map-cartographer-implementation") == 1755648000
    assert doc_date("diagrams") == 0


# --- Lineage from a declaration, never an inference --------------------------


def test_a_superseded_by_header_marks_the_document():
    text = (
        "# Context-map FIFO evidence-cap bounded refresh\n\n"
        "**Status:** Superseded 2026-08-21\n"
        "**Superseded by:** `docs/superpowers/plans/2026-08-20-cartographer.md`\n"
    )

    assert declares_superseded(text) is True


def test_the_word_supersede_inside_a_code_sample_does_not_count():
    """`20260815-mindmemos-memory-layer-spec.md` discusses a supersede() API at length."""
    text = (
        "# MindMemOS\n\n```python\nasync def supersede(self, memory_id, *, "
        "superseded_by=None, status='superseded'): ...\n```\n"
        "A later write with the same key supersedes this one.\n"
    )

    assert declares_superseded(text) is False


def test_a_supersedes_header_does_not_mark_the_document_it_names():
    """"Supersedes" can be partial ("the duplicate-call portions of ..."), so only a
    document's own declaration about itself is trusted."""
    text = "# Tool-failure Semantics\n\n**Supersedes:** parts of `docs/control-plane.md`\n"

    assert declares_superseded(text) is False


# --- Reading the real corpus ------------------------------------------------


def test_read_design_docs_covers_the_repository_corpus():
    docs = read_design_docs(Path("docs"))

    assert len(docs) > 50
    by_id = {metadata.doc_id: metadata for metadata, _ in docs}
    # Nested directories are included, not just the top level.
    assert any(m.rel_path.startswith("docs/superpowers/plans/") for m in by_id.values())
    # Title comes from the H1, not the filename.
    cartographer = by_id["20260820-context-map-cartographer-design"]
    assert cartographer.title == "Context-map Cartographer"
    assert cartographer.topic_slug == "context-map"
    assert cartographer.superseded is False
    # Exactly one document in the corpus declares itself superseded today.
    superseded = sorted(m.doc_id for m in by_id.values() if m.superseded)
    assert superseded == ["20260820-context-map-fifo-evidence-cap-followup"]


# --- Chunking ---------------------------------------------------------------


def _metadata() -> DesignDocMetadata:
    return DesignDocMetadata(
        doc_id="20260820-context-map-cartographer-design",
        rel_path="docs/20260820-context-map-cartographer-design.md",
        title="Context-map Cartographer",
        topic_slug="context-map",
        doc_date=1755648000,
        superseded=False,
    )


def test_chunks_carry_identity_lineage_and_provenance():
    body = "# Context-map Cartographer\n\n## Decision\n\nRun the distiller on a window.\n"

    chunks = chunk_design_doc(_metadata(), body)

    assert chunks
    first = chunks[0]
    assert first.doc_id == "20260820-context-map-cartographer-design"
    assert first.chunk_id == "20260820-context-map-cartographer-design#0"
    assert first.ordinal == 0
    assert first.title == "Context-map Cartographer"
    assert first.topic_slug == "context-map"
    assert first.doc_date == 1755648000
    assert first.superseded is False
    assert first.chunking_version == DOC_CHUNKING_VERSION
    assert "Decision" in " ".join(chunk.section_path for chunk in chunks)


def test_ordinals_are_document_wide_so_refeeding_is_idempotent():
    body = "# T\n\n## A\n\nalpha\n\n## B\n\nbeta\n\n## C\n\ngamma\n"

    chunks = chunk_design_doc(_metadata(), body)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))


def test_a_short_decision_section_is_not_dropped():
    body = "# T\n\n## Decision\n\nDefer.\n"

    texts = [chunk.text for chunk in chunk_design_doc(_metadata(), body)]

    assert any("Defer." in text for text in texts)


def test_code_fences_survive_chunking_intact():
    body = "# T\n\n## Impl\n\n" + "prose " * 400 + "\n\n```python\n" + "x = 1\n" * 300 + "```\n"

    for chunk in chunk_design_doc(_metadata(), body):
        assert chunk.text.count("```") % 2 == 0


def test_embedding_input_carries_title_and_section():
    chunk = chunk_design_doc(_metadata(), "# T\n\n## Decision\n\nDefer.\n")[0]

    rendered = doc_embedding_input(chunk)

    assert rendered.startswith("Title: Context-map Cartographer")
    assert "Section: " in rendered
    assert "Content: " in rendered
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_design_docs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corvid_harness.documents.design_docs'`

- [ ] **Step 3: Implement `documents/design_docs.py`**

```python
"""This repository's design documents as a retrievable corpus.

The second corpus in the index, addressed through the same client and service as the arXiv
papers (``vespa/corpus.py``). What is bespoke here is only what markdown documents have and
papers do not: an identity derived from a filename, a topic cluster, and a supersession
declaration.

No markdown parser lives here. ``parsing.split_sections`` already splits markdown into
nested heading paths, because ``pymupdf4llm`` emits markdown and the paper path has always
consumed it; this module passes the two parameters that make it right for prose documents
instead of papers.

Lineage is stated, not inferred. ``topic_slug`` clusters related documents so a reader sees
a topic's history together, and ``superseded`` is set only when a document says so in its own
header. Cluster position was rejected as a supersession signal: a design document and its
implementation plan share a topic and a date and neither supersedes the other.

See ``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .chunking import split_text
from .parsing import split_sections

# Bumped when the section parameters below change. Separate from ``PARSER_VERSION`` so the
# PDF path and this one invalidate their vectors independently.
DOC_PARSER_VERSION = "1"
# Bumped when chunk boundaries or the embedding template change.
DOC_CHUNKING_VERSION = "1"

# Design documents keep every section: a two-line "## Decision" is the most valuable thing
# in a decision record, and a References section is content rather than noise.
_MIN_SECTION_CHARS = 1
_TOPIC_TOKENS = 2

_DATED_STEM = re.compile(r"^(?P<date>\d{8}|\d{4}-\d{2}-\d{2})-(?P<rest>.+)$")
_H1 = re.compile(r"^#\s+(?P<title>.+?)\s*$", re.MULTILINE)
# Anchored to the header-field form at the start of a line. A bare word match would fire on
# the several dozen incidental uses inside code samples in the memory-layer spec.
_SUPERSEDED_BY = re.compile(r"^\*\*Superseded by:\*\*", re.MULTILINE)
_STATUS_SUPERSEDED = re.compile(r"^\*\*Status:\*\*\s*Superseded\b", re.MULTILINE | re.IGNORECASE)


class DesignDocMetadata(BaseModel):
    """One design document's identity and lineage.

    Pydantic because it is serialized onward into Vespa documents, matching
    :class:`~corvid_harness.documents.models.PaperMetadata`.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    title: str = Field(min_length=1)
    topic_slug: str = ""
    doc_date: int = 0
    superseded: bool = False


class DocChunk(BaseModel):
    """The unit fed to Vespa: one retrievable span carrying its document's identity.

    Title, topic, date, and the superseded flag are duplicated onto every chunk for the
    same reason ``Chunk.title`` is: they are what a reader sees in a result line, what the
    filters restrict on, and what the embedding input includes.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str
    ordinal: int = Field(ge=0)
    title: str
    rel_path: str
    topic_slug: str
    doc_date: int
    superseded: bool
    section_path: str
    text: str
    chunking_version: str
    parser_version: str


def topic_slug(stem: str) -> str:
    """The first two hyphen-separated tokens after any date prefix.

    Two tokens rather than a role-suffix stoplist: ``context-map-cartographer-design`` and
    ``context-map-evictor-design`` both yield ``context-map`` with no knowledge of what
    "design" means. A stem with no date prefix clusters on its own leading tokens.
    """
    match = _DATED_STEM.match(stem)
    rest = match.group("rest") if match else stem
    return "-".join(rest.split("-")[:_TOPIC_TOKENS])


def doc_date(stem: str) -> int:
    """Epoch seconds from the filename's date prefix, or 0 when it has none.

    Both conventions present in ``docs/`` are handled: ``20260820-`` and ``2026-08-20-``.
    """
    match = _DATED_STEM.match(stem)
    if match is None:
        return 0
    raw = match.group("date").replace("-", "")
    return int(datetime.strptime(raw, "%Y%m%d").replace(tzinfo=UTC).timestamp())


def declares_superseded(text: str) -> bool:
    """Whether a document states, in its own header, that it has been superseded.

    Only a document's declaration about itself is trusted. A ``**Supersedes:**`` line in
    another document is not used, because it is frequently partial — the tool-failure spec
    supersedes "the duplicate-call portions of" the control-plane document, and flagging that
    whole document as superseded would be false.
    """
    return bool(_SUPERSEDED_BY.search(text) or _STATUS_SUPERSEDED.search(text))


def read_design_docs(root: Path) -> list[tuple[DesignDocMetadata, str]]:
    """Every markdown document under ``root``, with its metadata, sorted by path.

    ponytail: reads whole files into memory and re-reads on every run. 67 files at a
    megabyte total; add content-hash skipping when the corpus outgrows a few hundred.
    """
    found: list[tuple[DesignDocMetadata, str]] = []
    for path in sorted(root.rglob("*.md")):
        body = path.read_text(encoding="utf-8")
        heading = _H1.search(body)
        stem = path.stem
        found.append(
            (
                DesignDocMetadata(
                    doc_id=stem,
                    rel_path=path.as_posix(),
                    title=heading.group("title").strip() if heading else stem,
                    topic_slug=topic_slug(stem),
                    doc_date=doc_date(stem),
                    superseded=declares_superseded(body),
                ),
                body,
            )
        )
    return found


def chunk_design_doc(metadata: DesignDocMetadata, body: str) -> list[DocChunk]:
    """Turn one document into retrievable chunks, ordered as the document reads.

    ``ordinal`` runs across the whole document rather than per section, so ``chunk_id`` is
    stable and the feed is idempotent: re-ingesting overwrites the same Vespa documents.
    """
    sections = split_sections(body, min_chars=_MIN_SECTION_CHARS, exclude=None)
    chunks: list[DocChunk] = []
    for section in sections:
        for piece in split_text(section.text, fences=True):
            if not piece.strip():
                continue
            ordinal = len(chunks)
            chunks.append(
                DocChunk(
                    chunk_id=f"{metadata.doc_id}#{ordinal}",
                    doc_id=metadata.doc_id,
                    ordinal=ordinal,
                    title=metadata.title,
                    rel_path=metadata.rel_path,
                    topic_slug=metadata.topic_slug,
                    doc_date=metadata.doc_date,
                    superseded=metadata.superseded,
                    section_path=section.path,
                    text=piece.replace("￾", "�").replace("￿", "�"),
                    chunking_version=DOC_CHUNKING_VERSION,
                    parser_version=DOC_PARSER_VERSION,
                )
            )
    return chunks


def doc_embedding_input(chunk: DocChunk) -> str:
    """The text actually embedded for a document chunk.

    Its own function rather than reusing ``chunking.embedding_input``: the template is part
    of this corpus's embedding contract and is versioned under ``DOC_CHUNKING_VERSION``, so
    sharing one would mean a change to either corpus invalidating the other's vectors.
    """
    return f"Title: {chunk.title}\nSection: {chunk.section_path}\nContent: {chunk.text}"


__all__ = [
    "DOC_CHUNKING_VERSION",
    "DOC_PARSER_VERSION",
    "DesignDocMetadata",
    "DocChunk",
    "chunk_design_doc",
    "declares_superseded",
    "doc_date",
    "doc_embedding_input",
    "read_design_docs",
    "topic_slug",
]
```

Add the public names to `documents/__init__.py`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_design_docs.py tests/test_vespa.py -v`
Expected: PASS. `test_read_design_docs_covers_the_repository_corpus` asserts against the live `docs/` tree, so a failure there is real information about the corpus, not a broken test.

- [ ] **Step 5: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/documents/design_docs.py src/corvid_harness/documents/__init__.py tests/test_design_docs.py
git commit -m "feat: design-doc corpus identity, lineage, and chunking"
```

---

### Task 7: A corpus discriminator on the ingest events

**Files:**
- Modify: `src/corvid_harness/events/base.py:278-306`
- Test: `tests/test_events.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `corpus: str = "papers"` on `DocumentsParsed`, `ChunksEmbedded`, `VespaFeedCompleted`, `VespaFeedFailed`.

No new event types. One hierarchy, one registry, per the event-spine invariants.

- [ ] **Step 1: Write the failing tests**

```python
def test_ingest_events_default_to_the_paper_corpus():
    """The default keeps replay of every already-written log valid."""
    assert ChunksEmbedded(session_id="s").corpus == "papers"
    assert VespaFeedCompleted(session_id="s").corpus == "papers"
    assert VespaFeedFailed(session_id="s").corpus == "papers"
    assert DocumentsParsed(session_id="s").corpus == "papers"


def test_a_corpus_discriminator_survives_serialization():
    event = ChunksEmbedded(session_id="s", corpus="design_docs", chunk_count=7)

    restored = ChunksEmbedded.model_validate(event.model_dump())

    assert restored.corpus == "design_docs"
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_events.py -k corpus -v`
Expected: FAIL — `AttributeError: 'ChunksEmbedded' object has no attribute 'corpus'`

- [ ] **Step 3: Add the field to the four events**

On each of `DocumentsParsed`, `ChunksEmbedded`, `VespaFeedCompleted`, `VespaFeedFailed`:

```python
    # Which corpus this run fed. Two ingest runs published indistinguishable events before
    # this field existed, and a log that cannot answer "which corpus" is a degraded log.
    # Defaulted so replay of already-written logs stays valid.
    corpus: str = "papers"
```

Do not add it to `DocumentsFetched` or `CorpusSnapshotCreated`: the document path has no
fetch step and does not create snapshots.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_events.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/events/base.py tests/test_events.py
git commit -m "feat: record which corpus an ingest event describes"
```

---

### Task 8: A per-corpus query instruction

**Files:**
- Modify: `src/corvid_harness/embeddings/vllm.py:24-27, 36-48, 90-92`
- Test: `tests/test_embeddings.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `VllmEmbedder(*, base_url, model, dimension, client=None, query_instruction: str = PAPER_QUERY_INSTRUCTION)`; module constants `PAPER_QUERY_INSTRUCTION` and `DESIGN_DOC_QUERY_INSTRUCTION`.

- [ ] **Step 1: Write the failing tests**

```python
from corvid_harness.embeddings.vllm import (
    DESIGN_DOC_QUERY_INSTRUCTION,
    PAPER_QUERY_INSTRUCTION,
    VllmEmbedder,
)


async def test_the_default_query_instruction_is_the_paper_one():
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"data": [{"embedding": [0.0, 1.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = VllmEmbedder(base_url="http://x", model="m", dimension=2, client=client)
        await embedder.embed_query("hybrid retrieval")

    assert sent[0][0] == f"{PAPER_QUERY_INSTRUCTION}hybrid retrieval"


async def test_a_supplied_instruction_replaces_the_paper_prefix():
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"data": [{"embedding": [0.0, 1.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = VllmEmbedder(
            base_url="http://x",
            model="m",
            dimension=2,
            client=client,
            query_instruction=DESIGN_DOC_QUERY_INSTRUCTION,
        )
        await embedder.embed_query("how is the context map bounded")

    assert sent[0][0].startswith("Instruct: Given a question about")
    assert "scientific papers" not in sent[0][0]


async def test_documents_are_still_embedded_without_any_instruction():
    """Only the query side is prefixed, so no stored vector is affected by this change."""
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"data": [{"embedding": [0.0, 1.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = VllmEmbedder(
            base_url="http://x",
            model="m",
            dimension=2,
            client=client,
            query_instruction=DESIGN_DOC_QUERY_INSTRUCTION,
        )
        await embedder.embed_documents(["raw passage"])

    assert sent[0] == ["raw passage"]
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_embeddings.py -k instruction -v`
Expected: FAIL — `ImportError: cannot import name 'PAPER_QUERY_INSTRUCTION'`

- [ ] **Step 3: Implement**

Rename `_QUERY_INSTRUCTION` to `PAPER_QUERY_INSTRUCTION` (same text), and add:

```python
# Qwen3-Embedding is instruction-aware, which is why these exist at all. Sending a question
# about this repository's architecture through the paper instruction asks the model to
# retrieve from scientific papers, which is the wrong task for the design-doc corpus.
DESIGN_DOC_QUERY_INSTRUCTION = (
    "Instruct: Given a question about a software system's architecture or design "
    "decisions, retrieve passages from its design documents that answer it\nQuery: "
)
```

In `__init__`, add `query_instruction: str = PAPER_QUERY_INSTRUCTION` as the last keyword
parameter and store it as `self._query_instruction`. In `embed_query`, use
`f"{self._query_instruction}{text}"`. Extend `__all__` with both constants.

Update the module docstring's last paragraph to say the instruction is per-instance and that
`INPUT_TEMPLATE_VERSION` tracks the paper one; note that the evaluation snapshot fingerprint
(`retrieval_evaluation/snapshot.py:55`) records that constant and will need the per-instance
value in Phase 2.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_embeddings.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/embeddings/vllm.py tests/test_embeddings.py
git commit -m "feat: per-corpus query instruction on the vLLM embedder"
```

---

### Task 9: Document ingest

**Files:**
- Create: `src/corvid_harness/documents/ingest_docs.py`
- Modify: `pyproject.toml` (`[project.scripts]`)
- Test: `tests/test_ingest_docs.py`

**Interfaces:**
- Consumes: `read_design_docs`, `chunk_design_doc`, `doc_embedding_input` (Task 6); `IndexedDesignDoc` (Task 2); `DESIGN_DOCS` (Task 1); the four `corpus`-carrying events (Task 7).
- Produces: `async def ingest_docs(deps, *, docs_root: Path | None = None, session_id: str = "ingest-docs") -> int` returning the number of chunks fed; `parse_args(argv) -> Namespace`; `main() -> None`; console script `corvid-harness-ingest-docs`.

- [ ] **Step 1: Write the failing tests** (`tests/test_ingest_docs.py`)

```python
"""Tests for design-doc ingestion: what reaches the index and what reaches the log."""

from __future__ import annotations

from pathlib import Path

from corvid_harness.deps import make_deps
from corvid_harness.documents.ingest_docs import ingest_docs
from corvid_harness.embeddings import FakeEmbedder
from corvid_harness.retrieval import RetrievalService
from corvid_harness.vespa.models import FeedReport


class RecordingIndex:
    """A fake index that records what was fed."""

    def __init__(self) -> None:
        self.fed: list = []

    async def feed_chunks(self, chunks) -> FeedReport:
        self.fed.extend(chunks)
        return FeedReport(fed=len(chunks), failed=0)

    async def document_count(self) -> int:
        return len(self.fed)

    async def search(self, query, **kwargs):
        raise AssertionError("ingest must not search")


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "nested").mkdir(parents=True)
    (root / "20260820-context-map-design.md").write_text(
        "# Context-map Cartographer\n\n## Decision\n\nRun on a bounded window.\n",
        encoding="utf-8",
    )
    (root / "nested" / "20260101-old-thing.md").write_text(
        "# Old Thing\n\n**Status:** Superseded 2026-08-21\n\n## Body\n\nreplaced\n",
        encoding="utf-8",
    )
    return root


async def test_ingest_feeds_every_document_and_reports_the_chunk_count(tmp_path: Path):
    deps = make_deps(tmp_path)
    index = RecordingIndex()
    doc_retrieval = RetrievalService(FakeEmbedder(dimension=4), index)
    object.__setattr__(deps, "doc_retrieval", doc_retrieval)

    fed = await ingest_docs(deps, docs_root=_corpus(tmp_path))

    assert fed == len(index.fed) > 0
    doc_ids = {document.chunk.doc_id for document in index.fed}
    assert doc_ids == {"20260820-context-map-design", "20260101-old-thing"}


async def test_a_superseded_declaration_reaches_the_fed_fields(tmp_path: Path):
    deps = make_deps(tmp_path)
    index = RecordingIndex()
    object.__setattr__(
        deps, "doc_retrieval", RetrievalService(FakeEmbedder(dimension=4), index)
    )

    await ingest_docs(deps, docs_root=_corpus(tmp_path))

    by_doc = {d.chunk.doc_id: d.to_fields() for d in index.fed}
    assert by_doc["20260101-old-thing"]["superseded"] is True
    assert by_doc["20260820-context-map-design"]["superseded"] is False


async def test_ingest_publishes_the_document_corpus_event_sequence(tmp_path: Path):
    deps = make_deps(tmp_path)
    index = RecordingIndex()
    object.__setattr__(
        deps, "doc_retrieval", RetrievalService(FakeEmbedder(dimension=4), index)
    )

    await ingest_docs(deps, docs_root=_corpus(tmp_path))

    published = [envelope.event for envelope in await deps.bus.replay()]
    types = [event.type for event in published]
    assert types == ["documents_parsed", "chunks_embedded", "vespa_feed_completed"]
    # The corpus discriminator is what makes these distinguishable from a paper ingest.
    assert all(getattr(event, "corpus", "") == "design_docs" for event in published)
    # No fetch step, so no documents_fetched, and no snapshot.
    assert "documents_fetched" not in types
    assert "corpus_snapshot_created" not in types


async def test_a_feed_failure_is_published_before_it_raises(tmp_path: Path):
    class ExplodingIndex(RecordingIndex):
        async def feed_chunks(self, chunks) -> FeedReport:
            raise RuntimeError("vespa unreachable")

    deps = make_deps(tmp_path)
    object.__setattr__(
        deps, "doc_retrieval", RetrievalService(FakeEmbedder(dimension=4), ExplodingIndex())
    )

    with pytest.raises(RuntimeError, match="vespa unreachable"):
        await ingest_docs(deps, docs_root=_corpus(tmp_path))

    types = [envelope.event.type for envelope in await deps.bus.replay()]
    assert types[-1] == "vespa_feed_failed"
```

`object.__setattr__` is required because `Deps` is a frozen slotted dataclass; replacing one
injected collaborator in a test is what that seam is for.

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_ingest_docs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corvid_harness.documents.ingest_docs'`

- [ ] **Step 3: Implement `documents/ingest_docs.py`**

```python
"""Design-doc ingestion: this repository's `docs/` tree in, Vespa documents out.

Deterministic and runnable with no agent in the process, the same hard constraint the arXiv
pipeline carries (``docs/handover/vespa-handover.md:536``). The ``search_docs`` skill is an
adapter over the index this fills.

Separate from :mod:`ingest` rather than a branch inside it. That pipeline exists to survive
network fetches and expensive PDF extraction: it downloads, caches, resumes, and records
per-paper progress in a manifest. None of those stages exist here. There is no manifest
either — walking a megabyte of local markdown costs seconds, and a resumption mechanism
would be scaffolding for a failure that does not happen.

Three status events per run, carrying counts only. The documents themselves live on disk and
in Vespa, per the event-spine rule that the log is a source of truth rather than a transport.

    uv run corvid-harness-ingest-docs
    uv run corvid-harness-ingest-docs --docs-root some/other/tree

See ``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..events import ChunksEmbedded, DocumentsParsed, VespaFeedCompleted, VespaFeedFailed
from ..vespa.models import IndexedDesignDoc
from .design_docs import (
    DOC_PARSER_VERSION,
    chunk_design_doc,
    doc_embedding_input,
    read_design_docs,
)

if TYPE_CHECKING:
    from ..deps import Deps

_log = logging.getLogger(__name__)

CORPUS = "design_docs"
PARSER = "markdown"


async def ingest_docs(
    deps: Deps,
    *,
    docs_root: Path | None = None,
    session_id: str = "ingest-docs",
) -> int:
    """Chunk, embed, and feed every markdown document under ``docs_root``.

    Returns the number of chunks fed. One embedding batch and one feed batch for the whole
    corpus: unlike the paper pipeline there is no per-document progress to attribute, because
    a re-run is cheap enough that partial success needs no bookkeeping.
    """
    root = docs_root if docs_root is not None else deps.workspace / "docs"
    documents = read_design_docs(root)
    chunks = [chunk for metadata, body in documents for chunk in chunk_design_doc(metadata, body)]

    await deps.bus.publish(
        DocumentsParsed(
            session_id=session_id,
            corpus=CORPUS,
            parser=PARSER,
            parser_version=DOC_PARSER_VERSION,
            parsed=len(documents),
            degraded=0,
        )
    )

    if not chunks:
        _log.warning("no markdown documents found under %s", root)
        await deps.bus.publish(
            ChunksEmbedded(session_id=session_id, corpus=CORPUS, model="", chunk_count=0)
        )
        await deps.bus.publish(
            VespaFeedCompleted(session_id=session_id, corpus=CORPUS, fed=0, failed=0)
        )
        return 0

    retrieval = deps.doc_retrieval
    try:
        vectors = await retrieval.embedder.embed_documents(
            [doc_embedding_input(chunk) for chunk in chunks]
        )
        report = await retrieval.index.feed_chunks(
            [
                IndexedDesignDoc(chunk=chunk, embedding=tuple(vector))
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )
    except Exception as exc:
        await deps.bus.publish(
            VespaFeedFailed(
                session_id=session_id,
                corpus=CORPUS,
                error=f"{type(exc).__name__}: {exc}",
            )
        )
        raise

    await deps.bus.publish(
        ChunksEmbedded(
            session_id=session_id,
            corpus=CORPUS,
            model=retrieval.model_name,
            chunk_count=len(chunks),
        )
    )
    await deps.bus.publish(
        VespaFeedCompleted(
            session_id=session_id, corpus=CORPUS, fed=report.fed, failed=report.failed
        )
    )
    return report.fed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest this repository's design docs into Vespa.")
    parser.add_argument(
        "--docs-root",
        type=Path,
        help="markdown tree to ingest (default: <workspace>/docs)",
    )
    return parser.parse_args(argv)


def main() -> None:
    from ..deps import make_deps  # noqa: PLC0415 — CLI entry point only

    args = parse_args()
    deps = make_deps(Path.cwd())
    fed = asyncio.run(ingest_docs(deps, docs_root=args.docs_root))
    print(f"fed {fed} design-doc chunks")


__all__ = ["CORPUS", "PARSER", "ingest_docs", "main", "parse_args"]
```

- [ ] **Step 4: Register the console script**

In `pyproject.toml` under `[project.scripts]`, after the existing `corvid-harness-ingest` line:

```toml
corvid-harness-ingest-docs = "corvid_harness.documents.ingest_docs:main"
```

- [ ] **Step 5: Run the tests**

Run: `uv sync && uv run pytest tests/test_ingest_docs.py -v`
Expected: PASS. `uv sync` is needed for the new console script to resolve.

- [ ] **Step 6: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/documents/ingest_docs.py pyproject.toml tests/test_ingest_docs.py
git commit -m "feat: design-doc ingestion pipeline"
```

---

### Task 10: Wire `doc_retrieval` through the injection seam

**Files:**
- Modify: `src/corvid_harness/deps.py:28-49` (field), `:64-120` (construction)
- Modify: `src/corvid_harness/skills/context.py:19-27` (docstring), `:65` (field), `:88-97` (`from_run`)
- Test: `tests/test_skills.py`

**Interfaces:**
- Consumes: `RetrievalService[DocResult]`, `DESIGN_DOCS`, `DESIGN_DOC_QUERY_INSTRUCTION`.
- Produces: `Deps.doc_retrieval: RetrievalService[DocResult]`; `SkillContext.doc_retrieval: RetrievalService[DocResult]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_deps_carries_a_separate_design_doc_retrieval_service(tmp_path: Path):
    deps = make_deps(tmp_path)

    assert deps.doc_retrieval is not deps.retrieval
    # Same model and width; the corpora differ, not the embedding contract.
    assert deps.doc_retrieval.model_name == deps.retrieval.model_name


def test_the_two_services_address_different_vespa_document_types(tmp_path: Path):
    deps = make_deps(tmp_path)

    paper_url = deps.retrieval.index._document_url("x")  # noqa: SLF001
    doc_url = deps.doc_retrieval.index._document_url("x")  # noqa: SLF001

    assert "/paper_chunk/" in paper_url
    assert "/design_doc/" in doc_url


def test_skill_context_exposes_doc_retrieval(tmp_path: Path):
    deps = make_deps(tmp_path)
    ctx = SimpleNamespace(deps=deps, run_id="r")

    context = SkillContext.from_run(ctx, skill_name="search_docs", arguments={})

    assert context.doc_retrieval is deps.doc_retrieval
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_skills.py -k "doc_retrieval or document_types" -v`
Expected: FAIL — `AttributeError: 'Deps' object has no attribute 'doc_retrieval'`

- [ ] **Step 3: Add the `Deps` field and build it in `make_deps`**

Add `doc_retrieval: RetrievalService[DocResult]` after `retrieval` in the `Deps` dataclass,
and extend the class docstring's last sentence:

```
``retrieval`` is the arXiv corpus search service (embedder + Vespa index); ``doc_retrieval``
is the same service over this repository's design docs, differing only in the Vespa document
type it addresses and the instruction prefix its query embedder uses.
```

In `make_deps`, add the late imports `from .embeddings.vllm import DESIGN_DOC_QUERY_INSTRUCTION`
and `from .vespa.corpus import DESIGN_DOCS`, then after the existing `retrieval = ...` block:

```python
    # A second service over the same server and the same model. Two instances rather than
    # one because Qwen3-Embedding is instruction-aware and the query prefixes differ by
    # corpus; the document side is raw text either way, so no stored vector is affected.
    doc_retrieval = RetrievalService(
        VllmEmbedder(
            base_url=settings.vllm_base_url,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            query_instruction=DESIGN_DOC_QUERY_INSTRUCTION,
        ),
        HttpVespaIndex(settings.vespa_url, corpus=DESIGN_DOCS),
    )
```

Pass `doc_retrieval=doc_retrieval` in the returned `Deps(...)`.

- [ ] **Step 4: Add the `SkillContext` field**

Add `doc_retrieval: RetrievalService` after `retrieval` in the dataclass, pass
`doc_retrieval=deps.doc_retrieval` in `from_run`, and add a bullet to the module docstring's
"What it carries today" list:

```
- ``doc_retrieval`` — the design-doc :class:`RetrievalService`, so ``search_docs`` stays a
  formatting adapter the same way ``search_papers`` is.
```

- [ ] **Step 5: Run the full suite**

Run: `uv run pytest -v`
Expected: PASS. Every construction of `Deps` by keyword now needs the new field, so a
failure here names any test building `Deps` directly rather than through `make_deps`.

- [ ] **Step 6: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/deps.py src/corvid_harness/skills/context.py tests/test_skills.py
git commit -m "feat: inject the design-doc retrieval service"
```

---

### Task 11: The `search_docs` skill

**Files:**
- Create: `src/corvid_harness/skills/system_skills/search_docs/SKILL.md`
- Create: `src/corvid_harness/skills/system_skills/search_docs/skill.py`
- Test: `tests/test_design_docs.py` (append a skill section)

**Interfaces:**
- Consumes: `SkillContext.doc_retrieval` (Task 10), `DocFilters`, `DocResult` (Task 2).
- Produces: `async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str`.

One skill, not two. There is no `read_doc`: `read_paper` exists because a PDF is not a
readable workspace file, and a markdown document is. `search_docs` returns `rel_path` and
tells the model to read it with the framework filesystem capability.

- [ ] **Step 1: Write the failing tests**

```python
from types import SimpleNamespace

from corvid_harness.skills.system_skills.search_docs.skill import execute
from corvid_harness.vespa.models import DocHit, DocResult


class _Retrieval:
    def __init__(self, results: list[DocResult] | None = None, error: Exception | None = None):
        self.results = results or []
        self.error = error
        self.calls: list[dict] = []

    async def search(self, query, *, mode="hybrid", filters=None, top_k=10):
        self.calls.append({"query": query, "mode": mode, "filters": filters, "top_k": top_k})
        if self.error is not None:
            raise self.error
        return self.results


def _ctx(retrieval) -> SimpleNamespace:
    return SimpleNamespace(doc_retrieval=retrieval)


def _result(doc_id: str, *, superseded: bool = False) -> DocResult:
    return DocResult(
        doc_id=doc_id,
        title="Context-map Cartographer",
        rel_path=f"docs/{doc_id}.md",
        topic_slug="context-map",
        doc_date=1755648000,
        superseded=superseded,
        relevance=0.71,
        hits=(
            DocHit(
                chunk_id=f"{doc_id}#0",
                doc_id=doc_id,
                title="Context-map Cartographer",
                rel_path=f"docs/{doc_id}.md",
                section_path="Design > Refresh",
                text="The distiller runs on a bounded evidence window.",
                relevance=0.71,
            ),
        ),
    )


async def test_search_docs_renders_path_date_and_passages():
    retrieval = _Retrieval([_result("20260820-context-map-cartographer-design")])

    out = await execute(_ctx(retrieval), {"query": "how is the context map bounded"})

    assert "Context-map Cartographer" in out
    # The path is the read instruction: there is no read_doc tool.
    assert "docs/20260820-context-map-cartographer-design.md" in out
    assert "2026-08-20" in out
    assert "Design > Refresh" in out
    assert "bounded evidence window" in out


async def test_a_superseded_document_is_marked_in_the_render():
    retrieval = _Retrieval([_result("20260820-old", superseded=True)])

    out = await execute(_ctx(retrieval), {"query": "x"})

    assert "SUPERSEDED" in out


async def test_topic_and_supersession_arguments_become_filters():
    retrieval = _Retrieval([_result("d")])

    await execute(
        _ctx(retrieval),
        {"query": "x", "topic": "context-map", "include_superseded": False},
    )

    filters = retrieval.calls[0]["filters"]
    assert filters.topic_slug == "context-map"
    assert filters.include_superseded is False


async def test_an_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown mode"):
        await execute(_ctx(_Retrieval()), {"query": "x", "mode": "magic"})


async def test_a_missing_query_is_rejected():
    with pytest.raises(ValueError, match="requires query"):
        await execute(_ctx(_Retrieval()), {})


async def test_an_unreachable_index_is_an_answer_not_a_crash():
    retrieval = _Retrieval(error=RuntimeError("connection refused"))

    out = await execute(_ctx(retrieval), {"query": "x"})

    assert "could not be reached" in out
    assert "corvid-harness-ingest-docs" in out


async def test_an_empty_result_says_the_corpus_lacks_coverage():
    out = await execute(_ctx(_Retrieval([])), {"query": "quantum tunnelling"})

    assert "No design documents" in out
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_design_docs.py -k search_docs -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corvid_harness.skills.system_skills.search_docs'`

- [ ] **Step 3: Create `SKILL.md`**

```markdown
---
name: search_docs
description: >-
  Searches this repository's own design documents and returns matching documents with
  titles, dates, file paths, and the passages that matched. Use this before deriving an
  architectural decision from scratch — the decision is often already written down. Read
  a returned `rel_path` with the filesystem tools for the full document.
version: "1.0"
type: skill
parameters:
  type: object
  properties:
    query:
      type: string
      description: A natural-language question about this system's design or architecture.
    mode:
      type: string
      enum: [hybrid, dense, bm25]
      description: >-
        Ranking strategy. `hybrid` (default) combines lexical and semantic scoring,
        `dense` is embedding-only, `bm25` is keyword-only. Use `bm25` for an exact
        identifier such as a class or field name.
    topic:
      type: string
      description: >-
        Restrict to one topic cluster, e.g. "context-map", "history-compaction",
        "session-coordinator". A topic is the first two words of a document's filename
        after its date.
    include_superseded:
      type: boolean
      description: >-
        Include documents that declare themselves superseded (default true). Set false
        when you only want decisions that are still current.
    top_k:
      type: integer
      description: Number of documents to return (default 5).
  required: [query]
entrypoint: {module: skill, function: execute}
permissions: {memory: read_write, state: read}
---

Retrieval over the repository's `docs/` tree from a local Vespa index. The corpus is a
fixed snapshot of the last `corvid-harness-ingest-docs` run, so a document written since then is
absent until ingest runs again.
```

- [ ] **Step 4: Create `skill.py`**

```python
"""search_docs — retrieve from this repository's indexed design documents.

A formatting adapter, and deliberately nothing more. Which rank profile a mode maps to and
when a query gets embedded belong to :class:`corvid_harness.retrieval.RetrievalService`, the
same service the arXiv corpus uses, differing only in the corpus its index addresses.

Rendering carries the file path because there is no ``read_doc`` tool. ``read_paper`` exists
because a PDF is not a readable workspace file; a markdown document is, so the model is
pointed at the path and uses the framework filesystem capability.

The superseded marker comes from a document's own header declaration, never from an
inference about which document is newer.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from corvid_harness.skills import SkillContext
from corvid_harness.vespa.models import DocFilters, DocResult, RankProfile

_log = logging.getLogger(__name__)

_MODES: tuple[RankProfile, ...] = ("hybrid", "dense", "bm25")
_DEFAULT_TOP_K = 5
_MAX_TOP_K = 20
# Passages shown per document. A design doc is far shorter than a paper, so two passages
# plus the path is enough to decide whether to read the whole thing.
_PASSAGES_PER_DOC = 2
_PASSAGE_CHARS = 400


def _render(document: DocResult) -> str:
    date = (
        datetime.fromtimestamp(document.doc_date, tz=UTC).strftime("%Y-%m-%d")
        if document.doc_date
        else "undated"
    )
    header = f"{document.title}\n  {document.rel_path} · {date}"
    if document.topic_slug:
        header += f" · topic: {document.topic_slug}"
    header += f" · score {document.relevance:.3f}"
    if document.superseded:
        header += "\n  SUPERSEDED — this document declares itself replaced."

    passages = [
        f"  · {hit.section_path}: {hit.text[:_PASSAGE_CHARS].strip()}"
        for hit in document.hits[:_PASSAGES_PER_DOC]
        if hit.text.strip()
    ]
    return "\n".join([header, *passages])


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Search the design-doc corpus and render the results for the model."""
    query = str(arguments.get("query") or "").strip()
    if not query:
        msg = "search_docs requires query"
        raise ValueError(msg)

    raw_mode = str(arguments.get("mode") or "hybrid")
    if raw_mode not in _MODES:
        msg = f"unknown mode {raw_mode!r}; expected one of {', '.join(_MODES)}"
        raise ValueError(msg)
    # Model output is untrusted until validated; the membership check above is that
    # validation, so narrowing to the rank-profile literal here is sound.
    mode = raw_mode

    top_k = min(int(arguments.get("top_k") or _DEFAULT_TOP_K), _MAX_TOP_K)
    topic = str(arguments.get("topic") or "").strip()
    include_superseded = arguments.get("include_superseded")
    include = True if include_superseded is None else bool(include_superseded)
    filters = (
        DocFilters(topic_slug=topic, include_superseded=include)
        if topic or not include
        else None
    )

    try:
        documents = await ctx.doc_retrieval.search(
            query, mode=mode, filters=filters, top_k=top_k
        )
    except Exception as exc:  # noqa: BLE001 — an unreachable index is an answer, not a crash
        _log.warning("search_docs failed for %r: %s", query, exc)
        return (
            f"The design-doc index could not be reached ({type(exc).__name__}: {exc}). "
            "Run `docker compose up -d vespa` and `corvid-harness-ingest-docs` if the corpus "
            "has not been built."
        )

    if not documents:
        return (
            f"No design documents match {query!r}. The corpus is a snapshot of the last "
            "`corvid-harness-ingest-docs` run — this means it lacks coverage, or the document "
            "was written after the last ingest."
        )

    body = "\n\n".join(_render(document) for document in documents)
    header = f"{len(documents)} design document(s) for {query!r} ({mode} ranking):"
    if mode != "bm25":
        header += (
            "\n(Vector ranking always returns the nearest documents — a low score means"
            " the corpus does not cover the query, not that the document answers it.)"
        )
    return f"{header}\n\nRead a document in full with the filesystem tools at its path.\n\n{body}"


__all__ = ["execute"]
```

- [ ] **Step 5: Verify the skill is discovered**

Add to `tests/test_skills.py`:

```python
def test_search_docs_is_discovered_as_a_tool(tmp_path: Path):
    registry = SkillRegistry(
        roots=[Path(corvid_harness.skills.__file__).parent / "system_skills", tmp_path]
    )
    registry.discover()

    names = {tool.name for tool in registry.build_tools()}
    assert "search_docs" in names
```

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/test_design_docs.py tests/test_skills.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
uv run ruff check . && uv run ty check src
git add src/corvid_harness/skills/system_skills/search_docs tests/test_design_docs.py tests/test_skills.py
git commit -m "feat: search_docs skill over the design-doc corpus"
```

---

### Task 12: Live verification

No new code. This is the step that decides whether Phase 1 actually works, and its
findings are what the completion report is built from.

- [ ] **Step 1: Full suite, lint, type-check**

```bash
uv run pytest
uv run ruff check .
uv run ty check src
```
Expected: all pass, ruff at zero findings, ty at zero errors.

- [ ] **Step 2: Bring up Vespa and deploy both schemas**

```bash
docker compose up -d vespa
uv run python -m corvid_harness.vespa.deploy
```
Expected: the config server returns a message naming the activated session. Activation takes
tens of seconds. Confirm the paper corpus still answers, so the deploy did not disturb it:

```bash
curl -s -X POST http://localhost:8090/search/ \
  -H 'Content-Type: application/json' \
  -d '{"yql":"select * from paper_chunk where true","hits":0}' | head -c 300
```

- [ ] **Step 3: Start the host embedding server**

```bash
vllm-mlx serve --embedding-model mlx-community/Qwen3-Embedding-0.6B-8bit
```
This runs outside the project on the host. Confirm it answers:

```bash
curl -s http://localhost:8000/v1/models | head -c 200
```

- [ ] **Step 4: Ingest the docs corpus**

```bash
uv run corvid-harness-ingest-docs
```
Expected: `fed N design-doc chunks` with N in the 350-450 range for 67 documents. Confirm
the index holds them and the paper corpus is untouched:

```bash
curl -s -X POST http://localhost:8090/search/ -H 'Content-Type: application/json' \
  -d '{"yql":"select * from design_doc where true","hits":0}'
```

- [ ] **Step 5: Query all three modes and read the output**

```bash
uv run python -c "
import asyncio, pathlib
from corvid_harness.deps import make_deps
async def main():
    deps = make_deps(pathlib.Path.cwd())
    for mode in ('bm25', 'dense', 'hybrid'):
        docs = await deps.doc_retrieval.search(
            'why does the event bus own the only write path', mode=mode, top_k=3
        )
        print(f'--- {mode} ---')
        for d in docs:
            print(f'{d.relevance:.3f} {d.rel_path} [{d.topic_slug}] superseded={d.superseded}')
            for h in d.hits[:1]:
                print(f'    {h.section_path}: {h.text[:120]}')
asyncio.run(main())
"
```
Inspect the actual passages. The expected answer for this query is
`docs/20260808-harness-rewrite-on-pydantic-ai.md` or `docs/20260809-control-plane.md`. If
hybrid ranks worse than bm25 here, record that — it is the first real signal about the
0.4/0.6 weights and it belongs in the completion report rather than being tuned on one query.

- [ ] **Step 6: Confirm the lineage filter and the superseded flag**

```bash
uv run python -c "
import asyncio, pathlib
from corvid_harness.deps import make_deps
from corvid_harness.vespa.models import DocFilters
async def main():
    deps = make_deps(pathlib.Path.cwd())
    docs = await deps.doc_retrieval.search(
        'context map evidence cap', mode='hybrid',
        filters=DocFilters(topic_slug='context-map'), top_k=10
    )
    print([(d.doc_id, d.superseded) for d in docs])
    current = await deps.doc_retrieval.search(
        'context map evidence cap', mode='hybrid',
        filters=DocFilters(include_superseded=False), top_k=10
    )
    print([d.doc_id for d in current])
asyncio.run(main())
"
```
Expected: the first list is all `context-map` documents and includes
`20260820-context-map-fifo-evidence-cap-followup` with `superseded=True`; the second
excludes it.

- [ ] **Step 7: Drive it through the TUI**

```bash
uv run corvid-harness-tui
```
Ask a question the docs answer and the code does not state plainly, for example "why is
there only one agent-construction path in this repo, and where is that decided?". Confirm
the model calls `search_docs`, that the rendered result includes a `rel_path`, and that it
then reads that file with the filesystem tools rather than asking for a `read_doc` tool.

- [ ] **Step 8: Inspect the event log**

Confirm the ingest run's published sequence, since the behaviour is event-sourced:

```bash
uv run python -c "
import asyncio, pathlib
from corvid_harness.deps import make_deps
async def main():
    deps = make_deps(pathlib.Path.cwd())
    for env in await deps.bus.replay():
        e = env.event
        if getattr(e, 'corpus', '') == 'design_docs':
            print(env.offset, e.type, e.model_dump())
asyncio.run(main())
"
```
Expected: `documents_parsed`, `chunks_embedded`, `vespa_feed_completed`, each carrying
`corpus="design_docs"`, and no `documents_fetched` or `corpus_snapshot_created`.

- [ ] **Step 9: Final diff review and commit**

```bash
git status
git diff main --stat
```
Confirm every changed line is required, no unused import or obsolete path remains, and model
placement, typing, and layering match nearby code. Then update the spec's status line from
"Design approved, not implemented" to record Phase 1 as landed, and commit.

---

## Self-Review

**Spec coverage.** Every section of the spec maps to a task: the corpus boundary and result
models to Tasks 1-2, the schema and its `services.xml` line to Task 3, fence-aware splitting
to Task 4, the `split_sections` parameters to Task 5, identity and lineage to Task 6, the
event discriminator to Task 7, the per-corpus query instruction to Task 8, ingest to Task 9,
the injection seam to Task 10, the skill to Task 11, and the spec's Verification section to
Task 12. The spec's Phase 2 (evaluation) is deliberately out of this plan.

**Naming consistency across tasks.** `CorpusSpec`/`PAPERS`/`DESIGN_DOCS` (Task 1) are used
verbatim in Tasks 2, 3, 9, 10. `DocChunk` is defined in Task 6 and consumed by Task 2's
`IndexedDesignDoc` and Task 9's ingest. `split_text(text, *, fences=False)` (Task 4) is called
in Task 6. `split_sections(markdown, *, min_chars, exclude)` (Task 5) is called in Task 6.
`DESIGN_DOC_QUERY_INSTRUCTION` (Task 8) is used in Task 10. `DocFilters(topic_slug,
include_superseded)` (Task 2) is used in Tasks 11 and 12.

**Known ordering hazard.** Task 2's `IndexedDesignDoc.chunk` is typed `DocChunk`, which Task
6 defines. Implement Task 6 before Task 2, or accept one red commit between them. Task 2's
step list states this.

**Deferred to Phase 2, not forgotten.** `retrieval_evaluation` stays paper-named and its
snapshot fingerprint keeps recording the module-level `INPUT_TEMPLATE_VERSION` rather than the
per-instance query instruction. Task 8 Step 3 leaves a docstring note saying so.
