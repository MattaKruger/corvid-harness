"""Compare BM25, dense, and hybrid retrieval on the ingested corpus.

This is the question the whole pipeline exists to answer: does hybrid ranking actually beat
its components, and where. Three formulas and a loop, so no metrics dependency —
``pytrec_eval`` would be a package to install and pin for Recall@k, MRR, and nDCG.

Two modes, because relevance judgements cannot be invented:

    uv run python evaluation/run.py --pool     # retrieve candidates to label
    uv run python evaluation/run.py            # score against the labels

``--pool`` unions the top hits of all three profiles per query and writes them, with
titles, to ``pool.jsonl``. Mark the relevant ones by hand into ``qrels.jsonl``
(``{"query_id": ..., "paper_id": ..., "relevance": 1}``), then score. Pooling across
profiles rather than one is what keeps the labels from favouring whichever profile
generated them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

from deverino_v2.deps import make_deps
from deverino_v2.vespa.models import RankProfile

HERE = Path(__file__).parent
QUERIES = HERE / "queries.jsonl"
QRELS = HERE / "qrels.jsonl"
POOL = HERE / "pool.jsonl"
MODES: tuple[RankProfile, ...] = ("bm25", "dense", "hybrid")
CUTOFFS = (1, 5, 10)
TOP_K = 10


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8"
    )


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for position, paper in enumerate(ranked, start=1):
        if paper in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Binary-gain nDCG. Graded judgements would need the gain read from qrels."""
    gains = sum(
        1.0 / math.log2(position + 1)
        for position, paper in enumerate(ranked[:k], start=1)
        if paper in relevant
    )
    ideal = sum(
        1.0 / math.log2(position + 1)
        for position in range(1, min(len(relevant), k) + 1)
    )
    return gains / ideal if ideal else 0.0


async def _run_mode(service, queries: list[dict], mode: RankProfile) -> list[dict]:
    rows = []
    for query in queries:
        papers = await service.search(query["text"], mode=mode, top_k=TOP_K)
        rows.append(
            {
                "query_id": query["query_id"],
                "mode": mode,
                "results": [
                    {
                        "paper_id": paper.paper_id,
                        "title": paper.title,
                        "relevance": paper.relevance,
                    }
                    for paper in papers
                ],
            }
        )
    return rows


def _score(rows: list[dict], qrels: dict[str, set[str]]) -> dict[str, float]:
    metrics: dict[str, list[float]] = {}
    for row in rows:
        relevant = qrels.get(row["query_id"], set())
        if not relevant:
            continue  # an unlabelled query scores nothing rather than scoring zero
        ranked = [result["paper_id"] for result in row["results"]]
        for k in CUTOFFS:
            metrics.setdefault(f"recall@{k}", []).append(
                recall_at_k(ranked, relevant, k)
            )
            metrics.setdefault(f"ndcg@{k}", []).append(ndcg_at_k(ranked, relevant, k))
        metrics.setdefault("mrr", []).append(reciprocal_rank(ranked, relevant))
    return {
        name: sum(values) / len(values) for name, values in metrics.items() if values
    }


async def main_async(pool: bool) -> None:
    queries = read_jsonl(QUERIES)
    if not queries:
        raise SystemExit(f"no queries in {QUERIES}")

    deps = make_deps(Path.cwd())
    runs = {
        mode: await _run_mode(deps.retrieval, queries, mode) for mode in MODES
    }
    for mode, rows in runs.items():
        write_jsonl(HERE / f"run_{mode}.jsonl", rows)

    if pool:
        candidates: dict[tuple[str, str], dict] = {}
        for rows in runs.values():
            for row in rows:
                for result in row["results"]:
                    key = (row["query_id"], result["paper_id"])
                    candidates.setdefault(
                        key,
                        {
                            "query_id": row["query_id"],
                            "paper_id": result["paper_id"],
                            "title": result["title"],
                            "relevance": 0,
                        },
                    )
        write_jsonl(POOL, sorted(candidates.values(), key=lambda row: row["query_id"]))
        print(f"{len(candidates)} candidates → {POOL}")
        print("Label the relevant rows (relevance: 1) and save as qrels.jsonl.")
        return

    labels = read_jsonl(QRELS)
    if not labels:
        raise SystemExit(
            f"no judgements in {QRELS}. Run with --pool, label the candidates, and "
            "save them as qrels.jsonl."
        )
    qrels: dict[str, set[str]] = {}
    for label in labels:
        if int(label.get("relevance", 0)) > 0:
            qrels.setdefault(label["query_id"], set()).add(label["paper_id"])

    scored = {mode: _score(rows, qrels) for mode, rows in runs.items()}
    names = sorted({name for scores in scored.values() for name in scores})
    print(f"{'metric':<12}" + "".join(f"{mode:>10}" for mode in MODES))
    for name in names:
        row = "".join(f"{scored[mode].get(name, 0.0):>10.3f}" for mode in MODES)
        print(f"{name:<12}{row}")
    print(f"\n{len(qrels)}/{len(queries)} queries labelled.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool",
        action="store_true",
        help="retrieve candidates for labelling instead of scoring",
    )
    asyncio.run(main_async(parser.parse_args().pool))


if __name__ == "__main__":
    main()
