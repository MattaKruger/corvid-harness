"""Tests for the snapshot-bound Vespa retrieval benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from corvid_harness.documents.chunking import CHUNKING_VERSION
from corvid_harness.documents.manifest import CorpusManifest
from corvid_harness.documents.models import PaperMetadata
from corvid_harness.documents.parsing import PARSER_VERSION
from corvid_harness.embeddings import FakeEmbedder
from corvid_harness.retrieval import RetrievalService
from corvid_harness.vespa.models import PaperResult, RankProfile, SearchHit


def _benchmark_api():
    try:
        from corvid_harness.retrieval_evaluation.models import BenchmarkQuery
        from corvid_harness.retrieval_evaluation.snapshot import CorpusSnapshotter
    except ModuleNotFoundError:
        pytest.fail("retrieval evaluation benchmark package is not available")
    return BenchmarkQuery, CorpusSnapshotter


def _runner_api():
    try:
        from corvid_harness.retrieval_evaluation.runner import BenchmarkRunner
    except ModuleNotFoundError:
        pytest.fail("retrieval evaluation benchmark runner is not available")
    return BenchmarkRunner


def _judgement_type():
    from corvid_harness.retrieval_evaluation.models import Judgement

    return Judgement


def _label_renderer():
    try:
        from corvid_harness.retrieval_evaluation.html import render_label_packet
    except ModuleNotFoundError:
        pytest.fail("retrieval evaluation label packet renderer is not available")
    return render_label_packet


def _cli_api():
    try:
        from corvid_harness.retrieval_evaluation.cli import parse_args, read_queries
    except ModuleNotFoundError:
        pytest.fail("retrieval evaluation CLI is not available")
    return parse_args, read_queries


def _pool_command():
    try:
        from corvid_harness.retrieval_evaluation.cli import run_pool
    except ImportError:
        pytest.fail("retrieval evaluation pool command is not available")
    return run_pool


def _accept_command():
    try:
        from corvid_harness.retrieval_evaluation.cli import run_accept
    except ImportError:
        pytest.fail("retrieval evaluation accept command is not available")
    return run_accept


def _score_command():
    try:
        from corvid_harness.retrieval_evaluation.cli import run_score
    except ImportError:
        pytest.fail("retrieval evaluation score command is not available")
    return run_score


class CountingIndex:
    """Index fake that exposes only the corpus count needed for snapshotting."""

    def __init__(self, count: int) -> None:
        self.count = count

    async def document_count(self) -> int:
        return self.count

    async def feed_chunks(self, chunks):
        raise AssertionError("snapshotting must not feed")

    async def search(self, *args, **kwargs):
        raise AssertionError("snapshotting must not search")


class ModeIndex(CountingIndex):
    def __init__(self, results: dict[RankProfile, list[PaperResult]]) -> None:
        super().__init__(count=5)
        self.results = results
        self.calls: list[RankProfile] = []

    async def search(
        self, query: str, *, rank_profile: RankProfile = "hybrid", **kwargs
    ) -> list[PaperResult]:
        self.calls.append(rank_profile)
        return self.results[rank_profile]


def _paper(paper_id: str, title: str, chunk_id: str) -> PaperResult:
    return PaperResult(
        paper_id=paper_id,
        version=1,
        title=title,
        authors=("Ada",),
        categories=("cs.IR",),
        relevance=0.8,
        hits=(
            SearchHit(
                chunk_id=chunk_id,
                paper_id=paper_id,
                version=1,
                title=title,
                authors=("Ada",),
                categories=("cs.IR",),
                section_path="Method",
                text=f"Evidence for {title}",
                relevance=0.8,
            ),
        ),
    )


def _service(count: int) -> RetrievalService:
    return RetrievalService(FakeEmbedder(dimension=4), CountingIndex(count))


def _write_fed_manifest(workspace: Path) -> None:
    manifest = CorpusManifest(workspace / "corvid-harness" / "corpus")
    first = manifest.add(PaperMetadata(paper_id="2401.00001", version=1, title="First"))
    second = manifest.add(PaperMetadata(paper_id="2401.00002", version=2, title="Second"))
    manifest.advance(first.key, "fed", chunk_count=2, parser="pymupdf4llm")
    manifest.advance(second.key, "fed", chunk_count=3, parser="pymupdf4llm")
    manifest.save()


async def test_snapshot_binds_fed_manifest_queries_schema_and_embedder(tmp_path: Path):
    BenchmarkQuery, CorpusSnapshotter = _benchmark_api()
    _write_fed_manifest(tmp_path)
    queries = (
        BenchmarkQuery(query_id="second", text="second query"),
        BenchmarkQuery(query_id="first", text="first query"),
    )

    snapshot = await CorpusSnapshotter().build(tmp_path, queries, _service(count=5))

    assert snapshot.paper_count == 2
    assert snapshot.chunk_count == 5
    assert snapshot.vespa_document_count == 5
    assert snapshot.embedding_model == "fake"
    assert snapshot.embedding_dimension == 4
    assert snapshot.parser_version == PARSER_VERSION
    assert snapshot.chunking_version == CHUNKING_VERSION
    assert snapshot.embedding_input_template_version == "1"
    assert len(snapshot.snapshot_id) == 16
    assert (
        await CorpusSnapshotter().build(tmp_path, tuple(reversed(queries)), _service(count=5))
        == snapshot
    )


async def test_snapshot_rejects_a_manifest_without_fed_entries(tmp_path: Path):
    BenchmarkQuery, CorpusSnapshotter = _benchmark_api()
    with pytest.raises(ValueError, match="no fed corpus"):
        await CorpusSnapshotter().build(
            tmp_path,
            (BenchmarkQuery(query_id="q", text="question"),),
            _service(count=0),
        )


async def test_snapshot_rejects_a_vespa_count_mismatch(tmp_path: Path):
    BenchmarkQuery, CorpusSnapshotter = _benchmark_api()
    _write_fed_manifest(tmp_path)

    with pytest.raises(ValueError, match="does not match manifest chunk count 5"):
        await CorpusSnapshotter().build(
            tmp_path,
            (BenchmarkQuery(query_id="q", text="question"),),
            _service(count=4),
        )


async def test_pool_unions_rank_profiles_by_versioned_paper_id(tmp_path: Path):
    BenchmarkQuery, CorpusSnapshotter = _benchmark_api()
    BenchmarkRunner = _runner_api()
    _write_fed_manifest(tmp_path)
    index = ModeIndex(
        {
            "bm25": [_paper("2401.00001", "Alpha", "alpha-1")],
            "dense": [_paper("2401.00002", "Beta", "beta-1")],
            "hybrid": [
                _paper("2401.00001", "Alpha", "alpha-2"),
                _paper("2401.00003", "Gamma", "gamma-1"),
            ],
        }
    )
    runner = BenchmarkRunner(
        RetrievalService(FakeEmbedder(dimension=4), index), CorpusSnapshotter()
    )

    pool = await runner.create_pool(
        tmp_path,
        (BenchmarkQuery(query_id="q", text="question"),),
    )

    assert [candidate.versioned_id for candidate in pool.candidates] == [
        "2401.00001v1",
        "2401.00002v1",
        "2401.00003v1",
    ]
    assert pool.candidates[0].modes == ("bm25", "hybrid")
    assert [passage.chunk_id for passage in pool.candidates[0].passages] == [
        "alpha-1",
        "alpha-2",
    ]
    assert index.calls == ["bm25", "dense", "hybrid"]


async def _pool_for_labels(tmp_path: Path):
    BenchmarkQuery, CorpusSnapshotter = _benchmark_api()
    BenchmarkRunner = _runner_api()
    _write_fed_manifest(tmp_path)
    index = ModeIndex(
        {
            "bm25": [_paper("2401.00001", "Alpha", "alpha-1")],
            "dense": [_paper("2401.00002", "Beta", "beta-1")],
            "hybrid": [_paper("2401.00003", "Gamma", "gamma-1")],
        }
    )
    runner = BenchmarkRunner(
        RetrievalService(FakeEmbedder(dimension=4), index), CorpusSnapshotter()
    )
    pool = await runner.create_pool(
        tmp_path,
        (BenchmarkQuery(query_id="q", text="question"),),
    )
    return runner, pool


def _labels(pool, *, snapshot_id: str | None = None, positive: bool = True):
    Judgement = _judgement_type()
    return tuple(
        Judgement(
            snapshot_id=snapshot_id or pool.snapshot.snapshot_id,
            query_id=candidate.query_id,
            versioned_id=candidate.versioned_id,
            relevance=1 if positive and index == 1 else 0,
        )
        for index, candidate in enumerate(reversed(pool.candidates))
    )


async def test_accept_labels_normalizes_a_complete_pool(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)

    accepted = runner.accept_labels(pool, _labels(pool))

    assert [label.versioned_id for label in accepted.labels] == [
        "2401.00001v1",
        "2401.00002v1",
        "2401.00003v1",
    ]


async def test_accept_labels_rejects_an_incomplete_pool(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)

    with pytest.raises(ValueError, match="cover exactly"):
        runner.accept_labels(pool, _labels(pool)[:-1])


async def test_accept_labels_rejects_duplicate_candidates(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)
    labels = _labels(pool)

    with pytest.raises(ValueError, match="duplicate"):
        runner.accept_labels(pool, labels + (labels[0],))


async def test_accept_labels_rejects_a_foreign_snapshot(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)

    with pytest.raises(ValueError, match="snapshot ID"):
        runner.accept_labels(pool, _labels(pool, snapshot_id="other-snapshot"))


async def test_accept_labels_requires_a_direct_support_positive(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)

    with pytest.raises(ValueError, match="no direct-support positive"):
        runner.accept_labels(pool, _labels(pool, positive=False))


async def test_score_measures_versioned_paper_rankings(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)
    accepted = runner.accept_labels(pool, _labels(pool))

    report = await runner.score(tmp_path, accepted)

    assert report.metrics["bm25"].recall_at_1 == 0.0
    assert report.metrics["dense"].recall_at_1 == 1.0
    assert report.metrics["dense"].mrr == 1.0
    assert report.metrics["dense"].ndcg_at_10 == 1.0
    assert report.metrics["hybrid"].recall_at_10 == 0.0


async def test_score_rejects_a_changed_manifest_before_searching(tmp_path: Path):
    runner, pool = await _pool_for_labels(tmp_path)
    accepted = runner.accept_labels(pool, _labels(pool))
    manifest_path = tmp_path / "corvid-harness" / "corpus" / "manifest.jsonl"
    manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")

    with pytest.raises(
        ValueError, match="benchmark snapshot mismatch: manifest_sha256, snapshot_id"
    ):
        await runner.score(tmp_path, accepted)


async def test_label_packet_escapes_all_dynamic_content_and_preserves_candidate_ids(tmp_path: Path):
    _, pool = await _pool_for_labels(tmp_path)
    closing_script = "</script><script>alert('x')</script>"
    passage = pool.candidates[0].passages[0].model_copy(update={"text": closing_script})
    hostile_candidate = pool.candidates[0].model_copy(
        update={
            "title": closing_script,
            "authors": (closing_script,),
            "passages": (passage,),
        }
    )
    hostile_query = pool.queries[0].model_copy(update={"text": closing_script})
    hostile_pool = pool.model_copy(
        update={
            "queries": (hostile_query,),
            "candidates": (hostile_candidate,) + pool.candidates[1:],
        }
    )

    packet = _label_renderer()(hostile_pool)

    escaped = "&lt;/script&gt;&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;"
    assert "Download qrels.jsonl" in packet
    assert "disabled" in packet
    assert all(candidate.versioned_id in packet for candidate in hostile_pool.candidates)
    assert escaped in packet
    assert packet.count(escaped) == 4
    assert "</script><script>alert('x')</script>" not in packet


def test_read_queries_requires_exactly_twenty_records(tmp_path: Path):
    _, read_queries = _cli_api()
    path = tmp_path / "queries.jsonl"
    path.write_text('{"query_id":"q","text":"question"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="exactly 20"):
        read_queries(path)


def test_read_queries_rejects_duplicate_ids_and_blank_text(tmp_path: Path):
    _, read_queries = _cli_api()
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        "".join('{"query_id":"same","text":"question"}\n' for _ in range(20)),
        encoding="utf-8",
    )
    blank = tmp_path / "blank.jsonl"
    blank.write_text(
        "".join(
            f'{{"query_id":"q{index}","text":"{" " if index == 0 else "question"}"}}' + chr(10)
            for index in range(20)
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        read_queries(duplicate)
    with pytest.raises(ValueError, match="blank"):
        read_queries(blank)


def test_cli_parser_accepts_the_benchmark_commands():
    parse_args, _ = _cli_api()

    assert parse_args(["pool"]).command == "pool"
    assert (
        parse_args(
            [
                "accept",
                "--snapshot",
                "snapshot.json",
                "--pool",
                "pool.jsonl",
                "--labels",
                "qrels.jsonl",
            ]
        ).command
        == "accept"
    )
    assert parse_args(["score"]).command == "score"


def _write_query_suite(path: Path) -> None:
    path.write_text(
        "".join(
            f'{{"query_id":"q{index}","text":"question {index}"}}' + chr(10) for index in range(20)
        ),
        encoding="utf-8",
    )


async def test_pool_writes_only_local_snapshot_artifacts(tmp_path: Path):
    run_pool = _pool_command()
    _write_fed_manifest(tmp_path)
    benchmark_dir = tmp_path / "benchmark"
    benchmark_dir.mkdir()
    _write_query_suite(benchmark_dir / "queries.jsonl")
    index = ModeIndex(
        {mode: [_paper("2401.00001", "Alpha", f"{mode}-1")] for mode in ("bm25", "dense", "hybrid")}
    )

    artifact_dir = await run_pool(
        tmp_path,
        benchmark_dir,
        tmp_path / "artifacts",
        RetrievalService(FakeEmbedder(dimension=4), index),
    )

    assert artifact_dir.parent == tmp_path / "artifacts"
    assert (artifact_dir / "snapshot.json").exists()
    assert (artifact_dir / "pool.jsonl").exists()
    assert (artifact_dir / "label-packet.html").exists()
    assert all(
        (artifact_dir / f"run_{mode}.jsonl").exists() for mode in ("bm25", "dense", "hybrid")
    )
    assert not (benchmark_dir / "qrels.jsonl").exists()


async def test_accept_writes_normalized_tracked_labels_once(tmp_path: Path):
    run_pool = _pool_command()
    run_accept = _accept_command()
    _write_fed_manifest(tmp_path)
    benchmark_dir = tmp_path / "benchmark"
    benchmark_dir.mkdir()
    _write_query_suite(benchmark_dir / "queries.jsonl")
    index = ModeIndex(
        {mode: [_paper("2401.00001", "Alpha", f"{mode}-1")] for mode in ("bm25", "dense", "hybrid")}
    )
    artifact_dir = await run_pool(
        tmp_path,
        benchmark_dir,
        tmp_path / "artifacts",
        RetrievalService(FakeEmbedder(dimension=4), index),
    )
    snapshot = json.loads((artifact_dir / "snapshot.json").read_text(encoding="utf-8"))
    labels_path = tmp_path / "downloaded-qrels.jsonl"
    labels_path.write_text(
        "".join(
            json.dumps(
                {
                    "snapshot_id": snapshot["snapshot_id"],
                    "query_id": candidate["query_id"],
                    "versioned_id": candidate["versioned_id"],
                    "relevance": 1,
                }
            )
            + chr(10)
            for candidate in (
                json.loads(line)
                for line in (artifact_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
            )
        ),
        encoding="utf-8",
    )

    run_accept(
        benchmark_dir, artifact_dir / "snapshot.json", artifact_dir / "pool.jsonl", labels_path
    )

    assert (benchmark_dir / "qrels.jsonl").exists()
    assert (benchmark_dir / "qrels.jsonl").is_symlink()
    assert (benchmark_dir / "snapshot.json").is_symlink()
    assert (benchmark_dir / "current").is_symlink()
    assert (benchmark_dir / "qrels.jsonl").resolve().parent == (benchmark_dir / "current").resolve()
    assert (benchmark_dir / "snapshot.json").resolve().parent == (
        benchmark_dir / "current"
    ).resolve()
    assert (benchmark_dir / "snapshot.json").exists()
    with pytest.raises(ValueError, match="--replace"):
        run_accept(
            benchmark_dir, artifact_dir / "snapshot.json", artifact_dir / "pool.jsonl", labels_path
        )


async def test_score_writes_snapshot_bound_local_report(tmp_path: Path):
    run_pool = _pool_command()
    run_accept = _accept_command()
    run_score = _score_command()
    _write_fed_manifest(tmp_path)
    benchmark_dir = tmp_path / "benchmark"
    benchmark_dir.mkdir()
    _write_query_suite(benchmark_dir / "queries.jsonl")
    results: dict[RankProfile, list[PaperResult]] = {
        mode: [_paper("2401.00001", "Alpha", f"{mode}-1")] for mode in ("bm25", "dense", "hybrid")
    }
    artifact_dir = await run_pool(
        tmp_path,
        benchmark_dir,
        tmp_path / "artifacts",
        RetrievalService(FakeEmbedder(dimension=4), ModeIndex(results)),
    )
    snapshot = json.loads((artifact_dir / "snapshot.json").read_text(encoding="utf-8"))
    labels_path = tmp_path / "downloaded-qrels.jsonl"
    labels_path.write_text(
        "".join(
            json.dumps(
                {
                    "snapshot_id": snapshot["snapshot_id"],
                    "query_id": candidate["query_id"],
                    "versioned_id": candidate["versioned_id"],
                    "relevance": 1,
                }
            )
            + chr(10)
            for candidate in (
                json.loads(line)
                for line in (artifact_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
            )
        ),
        encoding="utf-8",
    )
    run_accept(
        benchmark_dir, artifact_dir / "snapshot.json", artifact_dir / "pool.jsonl", labels_path
    )

    report_dir = await run_score(
        tmp_path,
        benchmark_dir,
        tmp_path / "artifacts",
        RetrievalService(FakeEmbedder(dimension=4), ModeIndex(results)),
    )

    assert report_dir == artifact_dir
    assert (report_dir / "score.json").exists()
    assert (report_dir / "score.html").exists()
