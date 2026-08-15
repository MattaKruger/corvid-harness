# Retrieval evaluation

Measures whether hybrid ranking beats BM25 and dense retrieval on the ingested corpus.

## Files

| File | What it is |
| --- | --- |
| `queries.jsonl` | The query set. Edit freely; each row needs `query_id` and `text`. |
| `qrels.jsonl` | Relevance judgements. **Not committed** — they only mean something against a specific corpus snapshot. |
| `pool.jsonl` | Generated labelling candidates, unioned across all three profiles. |
| `run_<mode>.jsonl` | Generated ranked results per profile. |

## Procedure

Ingest a corpus first, then:

```bash
uv run python evaluation/run.py --pool   # writes pool.jsonl
# label the relevant rows: set "relevance": 1
cp evaluation/pool.jsonl evaluation/qrels.jsonl   # after labelling
uv run python evaluation/run.py          # prints the comparison table
```

Candidates are pooled across BM25, dense, and hybrid rather than taken from one. Labelling
a single profile's output biases the judgements toward whichever profile produced them.

## Metrics

Recall@{1,5,10}, MRR, and nDCG@{1,5,10}, computed at paper level with binary gain. An
unlabelled query is skipped rather than scored zero, so partial labelling does not quietly
depress every profile equally.

## Reading the result

A hybrid profile that loses to both components usually means the weights in
`paper_chunk.sd` need moving, not that hybrid ranking does not work. The weights, the chunk
size, and the overlap are all calibration points left deliberately visible for this.
