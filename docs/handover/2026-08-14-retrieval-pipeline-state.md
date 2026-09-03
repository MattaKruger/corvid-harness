# Handover — arXiv → Vespa retrieval pipeline

Date: 2026-08-14. Design source: `docs/handover/vespa-handover.md` (corrected in this work;
two defects fixed, see below).

## What exists

The full slice is built and verified end to end against live services: arXiv metadata →
PDF → PyMuPDF extraction → section-aware chunks → local Qwen3 embeddings → Vespa → three
rank profiles → a `search_papers` system skill.

```
src/corvid_harness/
  documents/   arxiv.py · parsing.py · chunking.py · manifest.py · ingest.py · models.py
  embeddings/  base.py (Embedder protocol) · vllm.py · fake.py
  vespa/       client.py · deploy.py · models.py · app/schemas/paper_chunk.sd
  retrieval.py RetrievalService — bm25 / dense / hybrid
  skills/system_skills/search_papers/
evaluation/    run.py · queries.jsonl · README.md
```

212 tests pass, ruff clean, `pyrefly check` reports zero errors. Not committed: the working
tree holds 29 changed/untracked paths on branch `main`, mixing this pipeline with earlier
model-selector work. Splitting that into two commits is the first job of the next session.

## Live state on this machine

| Thing | State |
|---|---|
| Vespa | `corvid-harness-vespa-1`, ports **8090** query / **19081** config. Schema deployed. |
| Postgres | `corvid-harness-postgres-1`, port 55432 |
| vLLM | `~/.local/share/vllm-mlx/venv`, serving Qwen3-Embedding-0.6B-8bit on port **8010** |
| Corpus | 87 papers, all parsed, in `corvid-harness/corpus/` (gitignored) |
| Ingestion | running at the time of writing; **3,967 chunks** is the full total |

Ports are 8090/19081 rather than Vespa's defaults because a v1-harness `corvid-harness-vespa-1`
container holds 8080/19071. vLLM is on 8010 because two of the user's python processes hold
8000; `Settings.vllm_base_url` still defaults to 8000, so the env override is required.

```bash
# start the embedder (the repo cannot depend on vLLM: it needs arm64 py3.12, repo pins >=3.14)
DEST=~/.local/share/vllm-mlx
"$DEST/venv/bin/vllm-mlx" serve --models-config "$DEST/models.yaml" \
  --embedding-model mlx-community/Qwen3-Embedding-0.6B-8bit --port 8010

# resume or re-run ingestion (idempotent; every completed stage is skipped)
VLLM_BASE_URL=http://localhost:8010 uv run corvid-harness-ingest --pdf-dir corvid-harness/papers

# progress
curl -s -G http://localhost:8090/search/ \
  --data-urlencode 'yql=select * from paper_chunk where true' --data-urlencode 'hits=0' \
  | python3 -c 'import json,sys;n=json.load(sys.stdin)["root"]["fields"]["totalCount"];print(f"{n}/3967")'
```

`manifest.save()` fires per phase, not per paper, so the manifest's `stage` field lags a
running phase. The live signals are `ls corvid-harness/corpus/parsed | wc -l` during extraction
and the Vespa count during feeding.

## The one thing not done

**BM25 vs dense vs hybrid is unmeasured.** `evaluation/run.py` computes Recall@k, MRR, and
nDCG for all three profiles, but it needs `evaluation/qrels.jsonl`, which does not exist and
cannot be generated — it is a human judgement pass. The workflow:

```bash
uv run python evaluation/run.py --pool     # unions top hits across all three profiles
# label the pooled output by hand into evaluation/qrels.jsonl
uv run python evaluation/run.py            # metrics per profile
```

Until that runs, the hybrid weights in `paper_chunk.sd` (`bm25_weight 0.4` /
`dense_weight 0.6`) are a guess, deliberately left as named query features so they are
tunable from measured results rather than baked in.

## Constraints worth not rediscovering

* `/document/v1` **POST** writes a whole document; **PUT** is the partial-update verb and
  rejects plain fields with "Expected start of JSON object, got VALUE_STRING". POST is also
  what makes re-feeding idempotent.
* Indexed dense tensors are fed as `{"values": [...]}`, never a bare array.
* A tensor field that is *fed* must sit inside the `document` clause. Outside it, Vespa
  demands an `embed` expression and the deploy fails.
* `rank-profile` blocks live inside the `.sd`. There is no sibling ranking file — the
  handover said otherwise and has been corrected (`vespa-handover.md:250-262`).
* Vespa puts the reason for a 400 in the response body, not the status. Both `deploy.py`
  and `client.py` now surface it; do not regress that.
* `export.arxiv.org` over `http://` returns a 301 and httpx does not follow redirects by
  default. The URL is pinned to `https://`.
* Vespa's native `hugging-face-embedder` was rejected: it pools `mean`/`cls`, and Qwen3
  uses last-token pooling over a causal model.
* `PARSER_VERSION`, `CHUNKING_VERSION`, and `INPUT_TEMPLATE_VERSION` are recorded on every
  chunk. Changing any of the three invalidates every stored vector — re-ingest, do not patch.
* `vllm-mlx serve` refuses `--embedding-model` alone; `models.yaml` carries a single lazy
  entry (never loaded) plus `manager.memory_budget_gb` and a per-entry
  `estimated_memory_gb`, all three of which it requires.

## Deliberate deviations from the handover

No `DocumentSourceRepo`, no Postgres tables, no Alembic revision. Vespa is the chunk store;
PDFs and parsed markdown are files under `<workspace>/corvid-harness/corpus/`; the manifest is
JSONL. Add SQL when a second consumer needs the corpus.

Six events, not nine: `CorpusSnapshotCreated`, `DocumentsFetched`, `DocumentsParsed`,
`ChunksEmbedded`, `VespaFeedCompleted`, `VespaFeedFailed`. All carry identifiers and counts
only. No projection consumes them yet, and a projection with no reader is the wrong trade.

`search_papers` ships as a system skill. `ingest_arxiv` and `evaluate_retrieval` were left
out on purpose: a tool that downloads hundreds of PDFs is a budget hazard in an agent loop.
