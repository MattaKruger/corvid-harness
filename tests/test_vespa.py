"""Tests for the Vespa boundary: query composition, feeding, response parsing."""

from __future__ import annotations

import json
import zipfile

import httpx
import pytest

from corvid_harness.documents.models import Chunk
from corvid_harness.vespa.client import HttpVespaIndex, build_query_body
from corvid_harness.vespa.corpus import DESIGN_DOCS, PAPERS
from corvid_harness.vespa.deploy import APP_DIR, package
from corvid_harness.vespa.models import (
    DocFilters,
    DocResult,
    IndexedChunk,
    IndexedDesignDoc,
    PaperResult,
    QueryFilters,
)


def _chunk(ordinal: int = 0) -> IndexedChunk:
    return IndexedChunk(
        chunk=Chunk(
            chunk_id=f"2301.01234v2#{ordinal}",
            paper_id="2301.01234",
            version=2,
            ordinal=ordinal,
            title="Retrieval Over Scientific Abstracts",
            section_path="Method",
            text="We index one document per chunk.",
            chunking_version="1",
            parser_version="1",
        ),
        embedding=(0.1, 0.2, 0.3),
        authors=("Ada Lovelace",),
        categories=("cs.IR",),
        published=1672768800,
    )


# --- Query composition -------------------------------------------------------


def test_bm25_query_is_lexical_only():
    body = build_query_body(
        "dense retrieval", embedding=None, rank_profile="bm25", filters=None, top_k=5
    )

    assert body["ranking.profile"] == "bm25"
    assert body["yql"].startswith("select * from paper_chunk where userQuery() |")
    assert body["query"] == "dense retrieval"
    assert "input.query(q)" not in body


def test_dense_query_uses_the_nearest_neighbour_operator():
    body = build_query_body(
        "dense retrieval",
        embedding=[0.1, 0.2],
        rank_profile="dense",
        filters=None,
        top_k=5,
    )

    assert body["ranking.profile"] == "dense"
    assert "nearestNeighbor(embedding, q)" in body["yql"]
    assert "userQuery()" not in body["yql"]
    assert body["input.query(q)"] == [0.1, 0.2]


def test_hybrid_query_combines_both_retrieval_arms():
    body = build_query_body(
        "dense retrieval",
        embedding=[0.1],
        rank_profile="hybrid",
        filters=None,
        top_k=5,
    )

    assert body["ranking.profile"] == "hybrid"
    assert "userQuery() or" in body["yql"]
    assert "nearestNeighbor(embedding, q)" in body["yql"]
    assert body["input.query(q)"] == [0.1]


def test_filters_restrict_the_where_clause():
    body = build_query_body(
        "x",
        embedding=None,
        rank_profile="bm25",
        filters=QueryFilters(categories=("cs.IR", "cs.CL"), paper_ids=("2301.01234",)),
        top_k=5,
    )

    assert 'categories contains "cs.IR"' in body["yql"]
    assert 'categories contains "cs.CL"' in body["yql"]
    assert 'paper_id contains "2301.01234"' in body["yql"]


def test_every_profile_groups_to_papers_in_vespa():
    """Grouping is what makes ``top_k`` mean papers; a flat page under-delivers."""
    for profile, embedding in (("bm25", None), ("dense", [0.1]), ("hybrid", [0.1])):
        body = build_query_body(
            "x", embedding=embedding, rank_profile=profile, filters=None, top_k=7
        )

        assert "| all(group(paper_id) max(7) order(-max(relevance()))" in body["yql"]
        assert "output(max(relevance()) as(best))" in body["yql"]
        assert "each(output(summary()))" in body["yql"]
        # Every hit arrives inside the group tree; a flat page beside it is dead payload.
        assert body["hits"] == 0


def test_the_neighbour_operand_keeps_its_own_parentheses():
    """Without them the ``or`` stops parsing once the grouping clause follows it."""
    body = build_query_body("x", embedding=[0.1], rank_profile="hybrid", filters=None, top_k=5)

    assert "(userQuery() or ({targetHits:20}nearestNeighbor(embedding, q)))" in body["yql"]


def test_a_filter_restricts_recall_rather_than_the_grouping():
    body = build_query_body(
        "x",
        embedding=None,
        rank_profile="bm25",
        filters=QueryFilters(categories=("cs.IR",)),
        top_k=5,
    )
    where, _, grouping = body["yql"].partition("|")

    assert 'categories contains "cs.IR"' in where
    assert "group(paper_id)" in grouping


def test_a_vector_mode_without_an_embedding_is_rejected():
    with pytest.raises(ValueError, match="requires a query embedding"):
        build_query_body("x", embedding=None, rank_profile="dense", filters=None, top_k=5)


# --- Feeding -----------------------------------------------------------------


async def test_feed_uses_a_derived_document_id_so_refeeding_overwrites():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url}")
        return httpx.Response(200, json={"id": "ok"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        index = HttpVespaIndex("http://localhost:8080", client=client)
        report = await index.feed_chunks([_chunk(0), _chunk(0)])

    assert report.fed == 2
    assert report.ok
    # The same chunk feeds to the same id twice — an overwrite, not a duplicate.
    assert len(set(seen)) == 1
    # POST, not PUT: PUT is /document/v1's partial-update verb and rejects a whole
    # document field by field.
    assert seen[0] == (
        "POST http://localhost:8080/document/v1/corvid-harness/paper_chunk/docid/2301.01234v2-0"
    )


async def test_feed_reports_partial_failure_instead_of_aborting():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("-1"):
            return httpx.Response(400, json={"message": "Expected start of JSON object"})
        return httpx.Response(200, json={"id": "ok"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        index = HttpVespaIndex("http://localhost:8080", client=client)
        report = await index.feed_chunks([_chunk(0), _chunk(1), _chunk(2)])

    assert report.fed == 2
    assert report.failed == 1
    assert not report.ok
    assert any("2301.01234v2-1" in error for error in report.errors)
    # Vespa's reason must survive into the report; the status code alone is undebuggable.
    assert any("Expected start of JSON object" in error for error in report.errors)


async def test_feed_of_nothing_does_not_call_vespa():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("an empty feed must not reach Vespa")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await HttpVespaIndex("http://x", client=client).feed_chunks([])

    assert report.fed == 0


def test_fed_fields_carry_the_readable_identity():
    fields = _chunk().to_fields()

    assert fields["title"] == "Retrieval Over Scientific Abstracts"
    assert fields["authors"] == ["Ada Lovelace"]
    assert fields["categories"] == ["cs.IR"]
    # An indexed dense tensor is fed as an object, not a bare array — Vespa rejects the
    # array with a message that names neither the field nor the cause.
    assert fields["embedding"] == {"values": [0.1, 0.2, 0.3]}
    assert fields["parser_version"] == "1"


# --- Response parsing --------------------------------------------------------


def _chunk_hit(paper: str, ordinal: int, relevance: float, title: str) -> dict:
    return {
        "id": f"id:corvid-harness:paper_chunk::{paper}v2-{ordinal}",
        "relevance": relevance,
        "fields": {
            "chunk_id": f"{paper}v2#{ordinal}",
            "paper_id": paper,
            "version": 2,
            "title": title,
            "authors": ["Ada Lovelace"],
            "categories": ["cs.IR"],
            "section_path": "Results",
            "chunk_text": f"passage {ordinal}",
        },
    }


def _grouped_response(*groups: dict) -> dict:
    """Vespa's grouping tree: root → group:root → grouplist:paper_id → one group per paper."""
    return {
        "root": {
            "id": "toplevel",
            "children": [
                {
                    "id": "group:root:0",
                    "children": [
                        {"id": "grouplist:paper_id", "label": "paper_id", "children": [*groups]}
                    ],
                }
            ],
        }
    }


def _group(paper: str, best: float, hits: list[dict]) -> dict:
    return {
        "id": f"group:string:{paper}",
        "value": paper,
        "fields": {"best": best},
        "children": [{"id": "hitlist:hits", "label": "hits", "children": hits}],
    }


async def test_search_parses_the_grouping_tree_into_papers():
    response = _grouped_response(
        _group(
            "2301.01234",
            0.87,
            [
                _chunk_hit("2301.01234", 3, 0.87, "Retrieval Over Scientific Abstracts"),
                _chunk_hit("2301.01234", 9, 0.41, "Retrieval Over Scientific Abstracts"),
            ],
        ),
        _group("2302.00001", 0.55, [_chunk_hit("2302.00001", 0, 0.55, "Dense Retrieval")]),
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=response))
    ) as client:
        papers = await HttpVespaIndex("http://localhost:8080", client=client).search(
            "hybrid recall", embedding=[0.1], rank_profile="hybrid"
        )

    assert [paper.paper_id for paper in papers] == ["2301.01234", "2302.00001"]
    top = papers[0]
    assert isinstance(top, PaperResult)
    assert top.title == "Retrieval Over Scientific Abstracts"
    assert top.versioned_id == "2301.01234v2"
    # The group's ``best`` aggregate ranks a paper by its strongest passage.
    assert top.relevance == pytest.approx(0.87)
    # Provenance survives the collapse: the matched passages ride along with the paper.
    assert [hit.relevance for hit in top.hits] == [pytest.approx(0.87), pytest.approx(0.41)]
    assert top.hits[0].section_path == "Results"
    assert top.hits[0].rank_profile == "hybrid"
    assert top.authors == ("Ada Lovelace",)


async def test_a_query_matching_nothing_returns_no_papers():
    """An empty result has no levels below the root, so index lookups would raise."""
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"root": {"id": "toplevel"}})
        )
    ) as client:
        papers = await HttpVespaIndex("http://x", client=client).search(
            "nothing", rank_profile="bm25"
        )

    assert papers == []


async def test_search_posts_to_the_search_endpoint():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "body": json.loads(request.content)})
        return httpx.Response(200, json=_grouped_response())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await HttpVespaIndex("http://localhost:8080/", client=client).search(
            "x", rank_profile="bm25"
        )

    assert seen[0]["url"] == "http://localhost:8080/search/"
    assert seen[0]["body"]["ranking.profile"] == "bm25"


async def test_document_count_reads_the_via_search_total_count():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "body": json.loads(request.content)})
        return httpx.Response(200, json={"root": {"fields": {"totalCount": 3967}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        count = await HttpVespaIndex("http://localhost:8080/", client=client).document_count()

    assert count == 3967
    assert seen == [
        {
            "url": "http://localhost:8080/search/",
            "body": {"yql": "select * from paper_chunk where true", "hits": 0},
        }
    ]


@pytest.mark.parametrize(
    "payload",
    [{"root": {"fields": {}}}, {"root": {"fields": {"totalCount": "many"}}}],
)
async def test_document_count_rejects_an_invalid_total_count(payload: dict):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        index = HttpVespaIndex("http://x", client=client)

        with pytest.raises(ValueError, match="totalCount"):
            await index.document_count()


# --- Application package -----------------------------------------------------


def test_application_package_contains_the_schema_and_services():
    import io

    with zipfile.ZipFile(io.BytesIO(package())) as archive:
        names = set(archive.namelist())
        schema = archive.read("schemas/paper_chunk.sd").decode()

    assert "services.xml" in names
    assert "schemas/paper_chunk.sd" in names
    # The three profiles the retrieval service selects between must exist in the schema,
    # or a mode silently falls back to Vespa's default ranking.
    for profile in ("rank-profile bm25", "rank-profile dense", "rank-profile hybrid"):
        assert profile in schema


def test_schema_tensor_width_matches_the_configured_dimension():
    """A mismatch here is a feed-time rejection with an unhelpful message."""
    from corvid_harness.config import Settings

    schema = (APP_DIR / "schemas" / "paper_chunk.sd").read_text(encoding="utf-8")
    dimension = Settings(_env_file=None).embedding_dimension

    assert f"tensor<float>(x[{dimension}])" in schema


# --- Corpus parameterisation -------------------------------------------------


def test_the_default_corpus_leaves_the_paper_query_unchanged():
    """Every existing call site omits `corpus`; the paper YQL must not move."""
    explicit = build_query_body(
        "x", embedding=[0.1], rank_profile="hybrid", filters=None, top_k=5, corpus=PAPERS
    )
    implicit = build_query_body("x", embedding=[0.1], rank_profile="hybrid", filters=None, top_k=5)

    assert explicit == implicit
    assert "from paper_chunk where" in implicit["yql"]
    assert "group(paper_id)" in implicit["yql"]


def test_filters_render_their_own_yql_fragments():
    assert QueryFilters(categories=("cs.IR",)).clauses() == ('(categories contains "cs.IR")',)
    assert QueryFilters().clauses() == ()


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


def _doc_group() -> dict:
    return {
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
                            "doc_date": 1787184000,
                            "superseded": False,
                            "section_path": "Design > Refresh",
                            "chunk_text": "The distiller runs on a bounded evidence window.",
                        },
                    }
                ],
            }
        ],
    }


def test_doc_result_parses_a_grouping_node():
    result = DocResult.from_group(_doc_group(), rank_profile="hybrid", id_field="doc_id")

    assert result.doc_id == "20260820-context-map-cartographer-design"
    assert result.title == "Context-map Cartographer"
    assert result.rel_path == "docs/20260820-context-map-cartographer-design.md"
    assert result.topic_slug == "context-map"
    assert result.doc_date == 1787184000
    assert result.superseded is False
    assert result.relevance == pytest.approx(0.71)
    assert result.hits[0].section_path == "Design > Refresh"
    assert result.hits[0].rank_profile == "hybrid"


async def test_the_index_parses_groups_with_its_corpus_result_model():
    payload = {
        "root": {
            "children": [
                {
                    "id": "group:root:0",
                    "children": [{"id": "grouplist:doc_id", "children": [_doc_group()]}],
                }
            ]
        }
    }

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
    ) as client:
        index = HttpVespaIndex("http://x", client=client, corpus=DESIGN_DOCS)
        results = await index.search("x", embedding=[0.1], rank_profile="hybrid")

    assert isinstance(results[0], DocResult)
    assert results[0].topic_slug == "context-map"


async def test_the_doc_corpus_feeds_to_its_own_document_type():
    from corvid_harness.documents.design_docs import DocChunk

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"id": "ok"})

    doc = IndexedDesignDoc(
        chunk=DocChunk(
            chunk_id="20260820-x#0",
            doc_id="20260820-x",
            ordinal=0,
            title="X",
            rel_path="docs/20260820-x.md",
            topic_slug="20260820-x",
            doc_date=1787184000,
            superseded=False,
            section_path="Design",
            text="body",
            chunking_version="1",
            parser_version="1",
        ),
        embedding=(0.1, 0.2),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        index = HttpVespaIndex("http://localhost:8090", client=client, corpus=DESIGN_DOCS)
        report = await index.feed_chunks([doc])

    assert report.ok
    assert seen == [
        "http://localhost:8090/document/v1/corvid-harness/design_doc/docid/20260820-x-0"
    ]
    fields = doc.to_fields()
    assert fields["doc_id"] == "20260820-x"
    assert fields["superseded"] is False
    assert fields["embedding"] == {"values": [0.1, 0.2]}


# --- The design-doc application package -------------------------------------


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
    # The paper corpus must still be declared: this is an addition, not a replacement.
    assert '<document type="paper_chunk" mode="index"/>' in services


def test_design_doc_schema_indexes_the_section_path():
    """A markdown header path is query-matching text, unlike a paper's "3.2 Method"."""
    schema = (APP_DIR / "schemas" / "design_doc.sd").read_text(encoding="utf-8")

    section = schema.split("field section_path")[1].split("}")[0]
    assert "index" in section
    assert "fields: title, section_path, chunk_text" in schema


def test_design_doc_schema_declares_every_field_the_feed_sends():
    """A field missing from the schema is a feed-time rejection naming neither side."""
    from corvid_harness.documents.design_docs import DocChunk

    schema = (APP_DIR / "schemas" / "design_doc.sd").read_text(encoding="utf-8")
    doc = IndexedDesignDoc(
        chunk=DocChunk(
            chunk_id="c",
            doc_id="d",
            ordinal=0,
            title="t",
            rel_path="p",
            topic_slug="s",
            doc_date=0,
            superseded=False,
            section_path="x",
            text="y",
            chunking_version="1",
            parser_version="1",
        ),
        embedding=(0.1,),
    )

    for field in doc.to_fields():
        assert f"field {field} type" in schema, field


def test_design_doc_tensor_width_matches_the_configured_dimension():
    from corvid_harness.config import Settings

    schema = (APP_DIR / "schemas" / "design_doc.sd").read_text(encoding="utf-8")
    dimension = Settings(_env_file=None).embedding_dimension

    assert f"tensor<float>(x[{dimension}])" in schema
