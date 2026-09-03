# Retrieval evaluation

`corvid-harness-retrieval-eval` compares unchanged `bm25`, `dense`, and `hybrid` profiles against a fixed 20-question suite. Every pool and score run first verifies the local Vespa document count against the fed corpus manifest. Accepted labels are valid only for the committed snapshot descriptor.

## Workflow

Start the local Vespa and embedding services, then create a local candidate packet:

```bash
VLLM_BASE_URL=http://localhost:8010 uv run corvid-harness-retrieval-eval pool
```

The command writes a snapshot, profile runs, a candidate pool, and `label-packet.html` below `corvid-harness/retrieval-evaluation/<snapshot_id>/`. Open that file locally. Mark every candidate according to its direct support for the question, download `qrels.jsonl`, and accept it:

```bash
uv run corvid-harness-retrieval-eval accept \
  --snapshot corvid-harness/retrieval-evaluation/<snapshot_id>/snapshot.json \
  --pool corvid-harness/retrieval-evaluation/<snapshot_id>/pool.jsonl \
  --labels ~/Downloads/qrels.jsonl
```

This writes sorted `evaluation/benchmark/qrels.jsonl` and `evaluation/benchmark/snapshot.json`. They are tracked benchmark inputs. Replacing an accepted benchmark requires the explicit `--replace` flag.

Score the accepted benchmark only when the current manifest, Vespa document count, schema, retrieval model, and query suite match its snapshot:

```bash
VLLM_BASE_URL=http://localhost:8010 uv run corvid-harness-retrieval-eval score
```

The command prints Recall@1/5/10, MRR, and nDCG@1/5/10 per profile and writes `score.json` plus `score.html` with fresh rank runs under the snapshot artifact directory.

Human binary relevance is the source of truth. Mark a paper relevant only if it contains a method, result, comparison, or material evidence that answers the research question. Do not treat topical similarity as relevance.

## Rebuilding a stale Vespa projection

`corvid-harness-ingest --rebuild-index` never runs Docker and never fetches arXiv. It requires an empty, already-deployed Vespa projection, then re-embeds and re-feeds the cached parsed corpus. It refuses a nonempty index before it changes manifest stages.

Reset only the local `vespa_data` Docker volume, deploy the schema, then run:

```bash
docker compose stop vespa
docker volume rm <vespa-data-volume>
docker compose up -d vespa
uv run python -m corvid_harness.vespa.deploy
VLLM_BASE_URL=http://localhost:8010 uv run corvid-harness-ingest --rebuild-index
```

`<vespa-data-volume>` must be the volume returned by `docker volume ls --filter label=com.docker.compose.volume=vespa_data`. Do not remove `postgres_data` or the workspace-local `corvid-harness/corpus/` directory.
