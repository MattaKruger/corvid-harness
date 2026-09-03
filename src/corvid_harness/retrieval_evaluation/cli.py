"""Command-line interface for the Vespa retrieval quality benchmark."""

from __future__ import annotations

import argparse
import asyncio
import html
import json
from pathlib import Path

from ..deps import make_deps
from ..retrieval import RetrievalService
from .html import render_label_packet
from .models import (
    AcceptedBenchmark,
    BenchmarkPool,
    BenchmarkQuery,
    CorpusSnapshot,
    Judgement,
    PooledCandidate,
)
from .runner import MODES, BenchmarkRunner
from .snapshot import CorpusSnapshotter

_DEFAULT_BENCHMARK_DIR = Path("evaluation/benchmark")
_DEFAULT_ARTIFACTS_DIR = Path("corvid-harness/retrieval-evaluation")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse benchmark subcommands without constructing any external dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    pool = subcommands.add_parser("pool", help="retrieve and render candidates for labelling")
    pool.add_argument("--benchmark-dir", type=Path, default=_DEFAULT_BENCHMARK_DIR)
    pool.add_argument("--artifacts-dir", type=Path, default=_DEFAULT_ARTIFACTS_DIR)

    accept = subcommands.add_parser("accept", help="validate downloaded labels")
    accept.add_argument("--snapshot", type=Path, required=True)
    accept.add_argument("--pool", type=Path, required=True)
    accept.add_argument("--labels", type=Path, required=True)
    accept.add_argument("--benchmark-dir", type=Path, default=_DEFAULT_BENCHMARK_DIR)
    accept.add_argument("--replace", action="store_true")

    score = subcommands.add_parser("score", help="score profiles against accepted labels")
    score.add_argument("--benchmark-dir", type=Path, default=_DEFAULT_BENCHMARK_DIR)
    score.add_argument("--artifacts-dir", type=Path, default=_DEFAULT_ARTIFACTS_DIR)
    return parser.parse_args(argv)


def read_queries(path: Path) -> tuple[BenchmarkQuery, ...]:
    """Read the fixed, complete query suite from a JSONL artifact."""
    if not path.exists():
        raise ValueError(f"query suite does not exist: {path}")
    queries = tuple(
        BenchmarkQuery.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(queries) != 20:
        raise ValueError(f"query suite must contain exactly 20 records, found {len(queries)}")
    if any(not query.text.strip() for query in queries):
        raise ValueError("query suite contains blank query text")
    ids = [query.query_id for query in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("query suite contains duplicate query IDs")
    return queries


async def run_pool(
    workspace: Path,
    benchmark_dir: Path,
    artifacts_dir: Path,
    retrieval: RetrievalService,
) -> Path:
    """Create local snapshot, run, pool, and label-packet artifacts."""
    runner = BenchmarkRunner(retrieval, CorpusSnapshotter())
    pool = await runner.create_pool(workspace, read_queries(benchmark_dir / "queries.jsonl"))
    artifact_dir = artifacts_dir / pool.snapshot.snapshot_id
    _write_json(artifact_dir / "snapshot.json", pool.snapshot)
    for mode in MODES:
        _write_jsonl(
            artifact_dir / f"run_{mode}.jsonl", (run for run in pool.runs if run.mode == mode)
        )
    _write_jsonl(artifact_dir / "pool.jsonl", pool.candidates)
    _write_text(artifact_dir / "label-packet.html", render_label_packet(pool))
    return artifact_dir


def _write_json(path: Path, value) -> None:
    _write_text(path, json.dumps(value.model_dump(), indent=2, sort_keys=True) + "\n")


def _write_jsonl(path: Path, rows) -> None:
    _write_text(path, "".join(f"{row.model_dump_json()}\n" for row in rows))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def run_accept(
    benchmark_dir: Path,
    snapshot_path: Path,
    pool_path: Path,
    labels_path: Path,
    *,
    replace: bool = False,
) -> None:
    """Validate downloaded labels and make the accepted benchmark input tracked."""
    current = benchmark_dir / "current"
    if not replace and (current.exists() or current.is_symlink()):
        raise ValueError("accepted benchmark files already exist; pass --replace to overwrite them")
    snapshot = CorpusSnapshot.model_validate_json(snapshot_path.read_text(encoding="utf-8"))
    candidates = _read_jsonl(pool_path, PooledCandidate)
    labels = _read_jsonl(labels_path, Judgement)
    pool = BenchmarkPool(
        snapshot=snapshot,
        queries=read_queries(benchmark_dir / "queries.jsonl"),
        candidates=candidates,
        runs=(),
    )
    accepted = BenchmarkRunner.accept_labels(pool, labels)

    accepted_root = benchmark_dir / "accepted"
    bundle = accepted_root / accepted.snapshot.snapshot_id
    if bundle.exists():
        raise ValueError(f"accepted snapshot bundle already exists: {bundle}")
    staged = accepted_root / f".{accepted.snapshot.snapshot_id}.tmp"
    if staged.exists():
        raise ValueError(f"staged accepted snapshot already exists: {staged}")
    _write_jsonl(staged / "qrels.jsonl", accepted.labels)
    _write_json(staged / "snapshot.json", accepted.snapshot)
    staged.replace(bundle)

    temporary_current = benchmark_dir / ".current.tmp"
    temporary_current.symlink_to(
        Path("accepted") / accepted.snapshot.snapshot_id, target_is_directory=True
    )
    temporary_current.replace(current)
    _ensure_current_links(benchmark_dir)


def _ensure_current_links(benchmark_dir: Path) -> None:
    for name in ("qrels.jsonl", "snapshot.json"):
        path = benchmark_dir / name
        if path.exists() and not path.is_symlink():
            raise ValueError(f"cannot atomically migrate existing benchmark file: {path}")
        if not path.exists() and not path.is_symlink():
            path.symlink_to(Path("current") / name)


def _read_jsonl(path: Path, model):
    if not path.exists():
        raise ValueError(f"artifact does not exist: {path}")
    return tuple(
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


async def run_score(
    workspace: Path,
    benchmark_dir: Path,
    artifacts_dir: Path,
    retrieval: RetrievalService,
) -> Path:
    """Re-run unchanged profiles against accepted labels and write local reports."""
    snapshot_path = benchmark_dir / "snapshot.json"
    labels_path = benchmark_dir / "qrels.jsonl"
    if not snapshot_path.exists() or not labels_path.exists():
        raise ValueError("accepted snapshot.json and qrels.jsonl are required before scoring")
    accepted = AcceptedBenchmark(
        snapshot=CorpusSnapshot.model_validate_json(snapshot_path.read_text(encoding="utf-8")),
        queries=read_queries(benchmark_dir / "queries.jsonl"),
        labels=_read_jsonl(labels_path, Judgement),
    )
    report = await BenchmarkRunner(retrieval, CorpusSnapshotter()).score(workspace, accepted)
    artifact_dir = artifacts_dir / report.snapshot.snapshot_id
    _write_json(artifact_dir / "score.json", report)
    for mode in MODES:
        _write_jsonl(
            artifact_dir / f"run_{mode}.jsonl", (run for run in report.runs if run.mode == mode)
        )
    _write_text(artifact_dir / "score.html", _render_score_report(report))
    return artifact_dir


def _render_score_report(report) -> str:
    cells = "".join(
        "<tr>"
        f"<th>{html.escape(metric)}</th>"
        f"<td>{getattr(report.metrics['bm25'], metric):.3f}</td>"
        f"<td>{getattr(report.metrics['dense'], metric):.3f}</td>"
        f"<td>{getattr(report.metrics['hybrid'], metric):.3f}</td>"
        "</tr>"
        for metric in (
            "recall_at_1",
            "recall_at_5",
            "recall_at_10",
            "mrr",
            "ndcg_at_1",
            "ndcg_at_5",
            "ndcg_at_10",
        )
    )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>Vespa retrieval scores</title><body>"
        f"<h1>Vespa retrieval scores</h1><p>Snapshot: <code>{html.escape(report.snapshot.snapshot_id)}</code></p>"
        "<table><thead><tr><th>metric</th><th>bm25</th><th>dense</th><th>hybrid</th></tr></thead>"
        f"<tbody>{cells}</tbody></table></body></html>"
    )


def main() -> None:
    """Run one benchmark command from the current workspace."""
    args = parse_args()
    workspace = Path.cwd()
    if args.command == "accept":
        run_accept(
            args.benchmark_dir,
            args.snapshot,
            args.pool,
            args.labels,
            replace=args.replace,
        )
        print(args.benchmark_dir / "qrels.jsonl")
        return

    retrieval = make_deps(workspace).retrieval
    if args.command == "pool":
        artifact_dir = asyncio.run(
            run_pool(workspace, args.benchmark_dir, args.artifacts_dir, retrieval)
        )
        print(artifact_dir / "label-packet.html")
        return
    artifact_dir = asyncio.run(
        run_score(workspace, args.benchmark_dir, args.artifacts_dir, retrieval)
    )
    print(artifact_dir / "score.html")


__all__ = ["main", "parse_args", "read_queries", "run_accept", "run_pool", "run_score"]
