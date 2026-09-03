# TTT-Embed: Test-Time Optimisation of Query Embeddings

**Date:** 2026-08-16  
**Paper:** Chen & Wu, “Test-Time Optimization of Query Embeddings with Ranking Aware Reward Maximization,” arXiv:2608.12569v1  
**Status:** Design decision — do not implement yet

## What exists and where it stops

Corvid Harness has a complete arXiv-to-Vespa retrieval path: ingestion stores fixed-width document embeddings, and `RetrievalService.search()` embeds a non-BM25 query and passes that vector to the index (`src/corvid_harness/retrieval.py:48-72`). The embedding seam exposes query and document embedding operations plus a fixed `dimension`, but no feedback or adaptation operation (`src/corvid_harness/embeddings/base.py:24-40`).

The Vespa boundary already accepts an arbitrary query vector without changing indexed documents: `VespaIndex.search()` takes `embedding: Sequence[float] | None` (`src/corvid_harness/vespa/client.py:39-52`), and the client sends it as `input.query(q)` (`src/corvid_harness/vespa/client.py:118-126`). The dense and hybrid rank profiles use a fixed 1024-dimensional query tensor and the existing document tensor (`src/corvid_harness/vespa/app/schemas/paper_chunk.sd:90-114`). This makes the paper’s post-encoder vector transformation compatible with the current retrieval interface in principle.

The current pipeline performs one retrieval call per query and has no reranker, judge, reward repository, optimisation state, or adaptation loop (`src/corvid_harness/retrieval.py:48-72`; `src/corvid_harness/embeddings/base.py:24-40`). Evaluation can compare BM25, dense, and hybrid retrieval, but it requires human-labelled `evaluation/qrels.jsonl`; the repository currently documents that those judgements do not exist (`evaluation/run.py:7-16`, `evaluation/run.py:121-170`; `docs/handover/2026-08-14-retrieval-pipeline-state.md:59-73`).

A prior exploration reached the same provisional conclusion in `docs/20250110-ttt-embed-design-exploration.md:80-104`, but it was written before the current retrieval handover and did not pin the paper through the current corpus procedure. This document supersedes it for the current decision; it does not claim that implementation work has started.

## What the paper claims

TTT-Embed assumes frozen query and document embeddings and an unchanged ANN index. For rewarded queries, an external reranker or LLM judge scores the base retriever’s candidate documents. It learns a residual vector in the embedding output space by listwise soft-label distillation of those ranking scores, without model weights, gradients, labels, or index modification (arXiv:2608.12569v1, §§2.1–2.2).

For a query vector `x_q`, deployment uses:

```text
x_tilde_q = normalize(x_q + alpha_g * v_g)
```

The transformed vector has the same dimension and similarity interface, so it can be searched against the unchanged index (arXiv:2608.12569v1, §2.2). The vector’s sharing scope is global-wise, task-wise, or query-wise; the scope controls how reward evidence is pooled and reused (arXiv:2608.12569v1, §2.3). The paper’s deployment rule sets `alpha_g = n_g / (n_g + 1)`, shrinking a state learned from little evidence and approaching full strength as rewarded queries accumulate (arXiv:2608.12569v1, §2.4 and Algorithm 1).

The paper reports gains across five embedding models and 15 MTEB retrieval tasks, including generalisation to unseen queries and tasks, but those results are evidence from the paper’s evaluation setup rather than a Corvid Harness forecast (arXiv:2608.12569v1, Abstract; §§4.1–4.3).

## Decision

**Defer implementation.** Preserve the idea as a downstream retrieval adaptation feature, not as a change to the current embedder or Vespa schema.

When the prerequisites exist, the first implementation should be a separate adaptation service or collaborator around `RetrievalService`, with this narrow flow:

1. Run the existing retrieval path to obtain a candidate set.
2. Ask an explicitly selected reward provider to score query–document pairs, under an explicit pair budget.
3. Learn a scoped residual vector from the reward distributions, starting with task-wise scope rather than silently choosing global or query-wise reuse.
4. Store the vector, its scope, embedding model identity, embedding dimension, corpus/index snapshot identity, reward-provider identity, and evidence count.
5. Apply the confidence-scaled residual only at the query-vector boundary before calling `VespaIndex.search()`.
6. Search the unchanged index and expose baseline-versus-adapted results for evaluation.

The vector transformation belongs after `embed_query()` and before `VespaIndex.search()`, rather than inside the `Embedder` protocol. The protocol represents the model’s embedding contract (`src/corvid_harness/embeddings/base.py:24-40`); adaptation is test-time state and should not make the model appear fine-tuned. The existing `VespaIndex` contract already provides the required injection point (`src/corvid_harness/vespa/client.py:44-52`).

Any durable learned state must be a domain repository, not an event payload: repository policy says events carry small lifecycle payloads and bulk content belongs outside the event log (`CLAUDE.md:69-76`). If the feature is later integrated into an agent run, its collaborators must be assembled through `Deps`/`make_deps`, the repository’s single injection seam (`CLAUDE.md:80-89`; `src/corvid_harness/deps.py:28-49`, `src/corvid_harness/deps.py:52-120`).

## What is rejected and why

- **Do not modify the encoder or fine-tune model weights.** That abandons the paper’s closed-model and frozen-index advantage and conflicts with the current HTTP embedder boundary, which intentionally talks to an external serving process (`src/corvid_harness/config.py:63-73`).
- **Do not add a Vespa re-indexing step.** The paper’s residual has the existing vector width and the current Vespa client already accepts a supplied query tensor (arXiv:2608.12569v1, §2.2; `src/corvid_harness/vespa/client.py:118-126`). Re-indexing would add avoidable operational cost.
- **Do not implement query-wise adaptation first.** It has the weakest reuse and still requires reward calls and state lookup for every adapted query; the current service has no request identity or reward state boundary (`src/corvid_harness/retrieval.py:48-72`). Start with task-wise state only after task identity is defined.
- **Do not treat base Vespa relevance as the reward model.** TTT-Embed distils an external ranking signal over candidates (arXiv:2608.12569v1, §§2.1–2.2). Reusing the same score that produced the candidates would provide no independent supervision.
- **Do not claim the paper’s improvements for this corpus.** The local evaluation lacks qrels and therefore cannot yet establish even the BM25/dense/hybrid baseline (`evaluation/run.py:121-170`; `docs/handover/2026-08-14-retrieval-pipeline-state.md:59-73`).

## Assumptions that do not currently hold

1. **External ranking rewards:** no reranker, judge, or user-feedback ingestion exists in the current retrieval service (`src/corvid_harness/retrieval.py:48-72`). Adding one introduces provider cost, latency, failure handling, and a new data contract.
2. **Reward-budget accounting:** the paper counts scored query–document pairs and varies coverage/depth (arXiv:2608.12569v1, §§2.1 and 2.3). Corvid Harness’s configuration covers run request, token, and tool-call limits, not retrieval reward budgets (`src/corvid_harness/config.py:46-53`, `src/corvid_harness/config.py:79-91`).
3. **Stable index:** the paper assumes a precomputed fixed index (arXiv:2608.12569v1, §2.1). Corvid Harness’s manifest supports resumed ingestion and records parser/chunk progress (`src/corvid_harness/documents/manifest.py:25-53`, `src/corvid_harness/documents/manifest.py:56-94`), while the handover describes corpus updates and vector-invalidating parser/chunk/template versions (`docs/handover/2026-08-14-retrieval-pipeline-state.md:91-95`). Adaptation state therefore needs snapshot/version invalidation rules.
4. **Measured target:** the repository has no labelled qrels, so there is no evidence that adaptation’s added cost is justified (`evaluation/run.py:7-16`, `evaluation/run.py:153-170`).

## Open questions

- What is the reward provider: a local cross-encoder, an LLM judge, or explicit user feedback?
- What is the unit of task identity for task-wise vectors: evaluation dataset, application workflow, or a caller-supplied retrieval task key?
- Which corpus snapshot identifier invalidates a learned vector, and how is it obtained from the ingestion pipeline?
- What reward budget and latency ceiling are acceptable, and does the budget count failed or retried provider calls?
- Should adapted retrieval be opt-in, shadowed beside baseline retrieval, or enabled only after offline evaluation?
- How should reward-provider failures degrade: return baseline results, retain a prior state, or pause the request?

## Verification plan if approved

1. **Baseline first:** create and label an evaluation pool, then run `evaluation/run.py` to record BM25, dense, and hybrid Recall@1/5/10, MRR, and nDCG@1/5/10 (`evaluation/run.py:7-16`, `evaluation/run.py:82-118`).
2. **Reward seam:** define a typed reward-provider contract and test budget enforcement, candidate alignment, score normalisation, and provider failure fallback without live model calls.
3. **Standalone optimiser:** test residual learning on synthetic fixed-dimensional vectors, including zero initialisation, listwise reward distillation, regularisation, and `n_g/(n_g+1)` magnitude scaling against known expected rankings (arXiv:2608.12569v1, §§2.2–2.4).
4. **Query-boundary integration:** verify that the adapted vector reaches `VespaIndex.search()` while document embeddings and the Vespa schema remain unchanged (`src/corvid_harness/vespa/client.py:44-52`, `src/corvid_harness/vespa/app/schemas/paper_chunk.sd:90-114`).
5. **Scope and freshness evaluation:** compare task-wise, global-wise, and query-wise variants under equal pair budgets; test unseen queries, corpus-snapshot changes, missing state, and provider errors.
6. **Cost and quality gate:** accept the feature only if adapted retrieval beats the measured baseline at the agreed quality and latency/cost thresholds. Keep baseline and adapted results separately observable.

## References

- Chen, T. and Wu, J. (2026), “Test-Time Optimization of Query Embeddings with Ranking Aware Reward Maximization,” arXiv:2608.12569v1.
- `src/corvid_harness/retrieval.py:48-72`
- `src/corvid_harness/embeddings/base.py:24-40`
- `src/corvid_harness/vespa/client.py:39-52`, `src/corvid_harness/vespa/client.py:118-126`
- `src/corvid_harness/vespa/app/schemas/paper_chunk.sd:90-114`
- `evaluation/run.py:7-16`, `evaluation/run.py:82-118`, `evaluation/run.py:121-170`
- `docs/handover/2026-08-14-retrieval-pipeline-state.md:59-73`, `docs/handover/2026-08-14-retrieval-pipeline-state.md:91-95`
- `docs/20250110-ttt-embed-design-exploration.md`

## Conclusion

TTT-Embed fits the current vector boundary technically: Corvid Harness can transform a query vector and submit it to the unchanged Vespa index. It does not fit the current product boundary operationally because there is no independent ranking reward, reward budget, adaptation state, corpus-snapshot invalidation, or labelled retrieval baseline. The decision is to defer implementation until those prerequisites are explicitly provided.

This document is the stopping point. No code changes are implied or authorised by it.
