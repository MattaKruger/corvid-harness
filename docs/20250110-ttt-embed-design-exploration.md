# TTT-Embed: Test-Time Tuning of Query Embeddings

**Date:** 2025-01-10  
**Paper:** Chen & Wu (2026). arXiv:2608.12569v1 — "Test-Time Optimization of Query Embeddings with Ranking Aware Reward Maximization"  
**Status:** Design Exploration

---

## Abstract

This doc evaluates whether TTT-Embed (Test-Time Tuning of Embeddings) is applicable to Corvid Harness's retrieval pipeline. TTT-Embed proposes learning a lightweight residual vector in embedding space via KL distillation of ranking rewards, enabling test-time adaptation of dense retrievers without access to model weights or modifications to the index. The mechanism is elegant, but integration requires infrastructure this codebase does not yet provide.

---

## What the Paper Proposes

### Mechanism

Given a frozen query encoder and a precomputed document index, TTT-Embed learns a residual vector **v_g** ∈ ℝ^p in the embedding output space. At inference, a query vector **x_q** is transformed to:

```
x̃_q = normalize(x_q + α_g * v_g)
```

The learned vector is optimized using KL distillation:

- **Teacher signal:** Ranking scores from a reranker or LLM judge applied to candidate documents retrieved by the base model.
- **Student signal:** Induced ranking scores from the modified embedding space.
- **Objective:** Minimize KL divergence between teacher and student rank distributions (listwise soft-label distillation).

The scope parameter **g** controls reuse across queries:
- **Global-wise:** One **v_g** pools rewards across all queries and tasks; reused by every query.
- **Task-wise:** One **v_g** per retrieval task; reused by queries within that task.
- **Query-wise:** One **v_g** per query; private to that query.

### Key Claims

1. **No model weight access required.** The residual vector is the only learned quantity; encoder and index remain frozen. Works with closed-source APIs.
2. **No index modification.** The transformed query has the same dimensionality and uses the same similarity function; no re-indexing needed.
3. **Budget-aware sharing.** Under fixed computational budgets for reward computation, the optimal scope shifts from global → task-wise → query-wise as budget increases.
4. **Generalization.** The learned states generalize to unseen queries (+8.57 nDCG@10) and unseen tasks (+4.71 nDCG@10).
5. **Recovery of degraded capabilities.** Fine-tuned models often overfit their in-domain task. By keeping weights frozen and adapting in output space only, TTT-Embed recovers general performance without sacrificing domain specialization.

### Empirical Results

Tested on five embedding models (three dense-only, two instruction-tuned like Qwen3) across 15 MTEB retrieval tasks:
- Peak improvement: +8.36 nDCG@10 on seen queries when rewards cover all query–document pairs.
- Realistic budget (~20% query coverage): +5–7 nDCG@10 with task-wise scope.
- Cross-task generalization: Vectors learned on seen tasks transfer to unseen retrieval problems.

---

## What This Codebase Provides

### Current Retrieval Pipeline

**File:** `src/corvid_harness/retrieval.py` (lines 48–72)

The `RetrievalService` class:
1. Takes a query string and retrieval mode (`"bm25"`, `"dense"`, or `"hybrid"`).
2. If mode is not `"bm25"`, embeds the query via `self._embedder.embed_query(query)` (line 65).
3. Passes the embedding to `self._index.search(...)` which calls Vespa.

**File:** `src/corvid_harness/embeddings/base.py` (lines 24–43)

The `Embedder` protocol defines:
- `embed_query(text: str) → Embedding` — Returns a list of floats.
- `embed_documents(texts: Sequence[str]) → list[Embedding]` — Batch document embedding.
- `dimension: int` — Fixed embedding width (1024 for Qwen3).

**File:** `src/corvid_harness/vespa/app/schemas/paper_chunk.sd` (lines 84–114)

Three rank profiles are defined:
- `bm25`: BM25 on title + chunk_text.
- `dense`: Cosine similarity between query embedding and indexed document embeddings (line 95).
- `hybrid`: Weighted combination of BM25 and dense (lines 108–111).

The dense and hybrid profiles accept a query tensor `query(q) tensor<float>(x[1024])` (line 92).

### What Is Missing

1. **Reranking or reward signal.** The pipeline has no mechanism to:
   - Invoke an LLM judge or cross-encoder reranker on retrieved candidates.
   - Collect or persist ranking scores as feedback.
   - Expose scores back to the retrieval service for further optimization.

2. **Iterative optimization loop.** TTT-Embed assumes a feedback cycle:
   - Retrieve candidates with base embeddings.
   - Score candidates with a reward model.
   - Optimize **v_g** via KL distillation.
   - Retrieve again with the updated query vector.
   
   This codebase executes one retrieval per query; there is no loop, no state manager for **v_g**, and no gradient computation.

3. **State persistence and scoping.** TTT-Embed manages three levels of learned state:
   - Global **v_g**: Shared across all queries and tasks (one vector).
   - Task-wise **v_g**: Separate vectors per retrieval task (T vectors for T tasks).
   - Query-wise **v_g**: One vector per rewarded query (N vectors for N rewarded queries).
   
   This codebase has no abstraction for managing, storing, or applying query-specific state during inference.

4. **Reward budget tracking.** TTT-Embed is fundamentally budget-aware: it assumes a fixed computational budget for reward computation and makes principled trade-offs between scope and reuse. The paper demonstrates that budgets of 10%, 20%, 50%, and 100% of queries lead to different optimal sharing scopes. There is no budget abstraction or cost accounting in Corvid Harness.

5. **Confidence-aware magnitude computation.** Section 2.4 of the paper (not read in detail) proposes tuning-free magnitude prediction for α_g based on confidence signals. Implementing this requires understanding the reward model's uncertainty, which is orthogonal to the current pipeline.

---

## Test Against This Codebase

### What Would Need to Be Built

1. **Reranker integration.** Expose a seam (protocol or abstraction) for plugging in scoring models:
   - LLM judge: Call an LLM API (e.g., Claude) with query + document pairs.
   - Cross-encoder: Load a local model (e.g., BAAI/bge-reranker-large).
   - Result: Return a list of (doc_id, relevance_score) tuples.

2. **Optimization loop.** A new service that wraps retrieval:
   - Retrieve candidates with the base model.
   - Invoke the reranker on a subset (budget-constrained).
   - Collect scores.
   - Run KL distillation to optimize **v_g**.
   - (Optional) retrieve again and compare.

3. **Embedding modification layer.** An adapter between the query encoder output and Vespa:
   - Intercept the embedding returned by `embed_query`.
   - Apply the residual vector: **x̃** = normalize(**x** + α_g * **v_g**).
   - Pass the modified embedding to Vespa.

   This is simpler than it sounds because it's a post-hoc transformation on the output of a frozen model. It could live in `RetrievalService.search()` or as a wrapper around `Embedder`.

4. **State storage.** Persist learned vectors:
   - If global-wise: One vector (1024 floats = ~4 KB).
   - If task-wise: T vectors (~4 KB each).
   - If query-wise: Unbounded; typically a cache with TTL.
   
   Could use an in-memory dict, a database, or a simple file per scope.

5. **Vespa profile for magnitude prediction (optional).** The paper proposes tuning-free α_g computation. This is not essential for a first implementation but could be integrated as a confidence signal.

### Assumptions the Paper Makes That Are Not Portable

1. **Reward model is freely available.** The paper assumes you can call a reranker or LLM judge on any query–document pair with negligible cost (relative to embedding computation). In practice:
   - LLM judges have per-token or per-call costs; budgeting is serious.
   - Cross-encoders are faster but still O(candidate-set size).
   - This codebase has no integration with LLM scoring APIs (Claude, GPT-4, etc.).

2. **Reward budgets are predictable.** The paper assumes a fixed budget for total reward computation and optimizes scope selection. In a live system:
   - Query arrival rates vary.
   - Reranker latency varies (LLM APIs are p95-tail-heavy).
   - Budgets may be dynamic or adaptive.

3. **Document index is static.** TTT-Embed assumes a frozen, precomputed index. The corpus here is updated (~daily or on-demand), so learned vectors must be invalidated or refreshed when the index changes. The paper does not address this.

4. **Scale.** The paper was evaluated on MTEB (small curated tasks, 15 datasets, ~100k–1M queries per task). Corvid Harness's arXiv corpus is larger (~2M papers, millions of chunks). Scaling vector storage and lookup to this size is feasible but not trivial.

---

## Design Constraints

### When This Becomes Relevant

TTT-Embed is a good fit if:

1. You have a reranking signal (an LLM judge, a specialized retriever, or user feedback on results).
2. You are willing to pay the compute cost of applying that signal to a subset of queries.
3. You want to improve retrieval without fine-tuning or modifying the base embedding model.
4. Your corpus is stable enough that learned vectors don't become stale immediately.

TTT-Embed is a poor fit if:

1. You have no source of ranking feedback beyond the base retriever.
2. Reranking latency or cost is prohibitive.
3. You can afford the latency to fine-tune or distill a new model on your task.
4. Your corpus changes so rapidly that per-query or per-task learned state is invalidated faster than it is built.

**Current status in this codebase:** No reranking signal exists; integrating one is a separate feature. TTT-Embed is a downstream optimization that assumes ranking feedback is already available.

---

## Open Questions

1. **Where does the reward signal come from?**
   - User feedback on search results (not yet instrumented)?
   - An LLM judge running in-process (adds latency, cost)?
   - A separate cross-encoder model (feasible but adds complexity)?
   - User annotations (out of scope for this harness)?

2. **How do we handle corpus mutations?**
   - When the arXiv corpus is updated and new documents are indexed, should learned vectors be partially invalidated?
   - The paper does not address this; it assumes a fixed snapshot.

3. **What is the actual retrieval baseline?**
   - The paper compares against BM25 and single-stage dense retrieval.
   - Is the current `hybrid` profile strong enough that TTT-Embed's +5–8 nDCG@10 is worth the infrastructure?
   - This would require running the evaluation suite post-implementation.

4. **How do we measure the trade-off?**
   - TTT-Embed trades off compute cost (reward computation) against retrieval quality.
   - In a production system, what cost model should we assume? Per-token? Per-query? Per-second?

5. **Should scope be fixed or adaptive?**
   - The paper demonstrates that the optimal scope shifts with budget size.
   - Should Corvid Harness pick one scope upfront or support dynamic switching?

---

## Verification Plan (If We Proceed)

1. **Phase 1: Reranking harness.** Integrate an LLM judge or cross-encoder reranker and expose ranking scores as a data structure (list of scores per query).

2. **Phase 2: Residual vector prototype.** Implement KL distillation of ranking scores into a learned residual vector in a standalone script. Verify the optimization loop works in isolation.

3. **Phase 3: Integration.** Wire the learned vector into `RetrievalService` so it modifies query embeddings before passing to Vespa.

4. **Phase 4: Evaluation.** Run the MTEB tasks (or a subset of arXiv retrieval tasks) against baseline (no learned vector) and variants (global, task-wise, query-wise).

5. **Phase 5: Cost analysis.** Measure end-to-end retrieval latency and total cost of reward computation. Assess whether the nDCG gains are worth the added infrastructure and compute.

---

## References

- Chen, T. & Wu, J. (2026). Test-Time Optimization of Query Embeddings with Ranking Aware Reward Maximization. arXiv:2608.12569v1 [cs.IR].
- Base embedder protocol: `src/corvid_harness/embeddings/base.py` (lines 24–43).
- Retrieval service: `src/corvid_harness/retrieval.py` (lines 48–72).
- Vespa schema with rank profiles: `src/corvid_harness/vespa/app/schemas/paper_chunk.sd` (lines 84–114).

---

## Conclusion

**TTT-Embed is intellectually elegant and empirically sound, but not immediately applicable.** The codebase would need:
- A reranking or feedback source (separate feature).
- An optimization loop (new service).
- State management for learned vectors (new abstraction).
- Vespa profile modifications or post-hoc embedding transformation (moderate complexity).

If reranking feedback becomes available (e.g., via user annotations or an LLM judge), TTT-Embed is a strong next step for improving retrieval without model fine-tuning.

**Decision:** Document for future reference. Do not implement until:
1. A reranking signal is available.
2. The retrieval baseline is measured and deemed improvable.
3. The cost of reward computation can be budgeted.
