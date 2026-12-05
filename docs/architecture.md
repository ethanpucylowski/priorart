# Architecture and design decisions

## Problem

A student has a project idea and wants to know two things before investing in it:

1. **Has it been done?** That's known-item search for a paper that already
   does what they describe.
2. **How have others approached it?** That's related-work search for papers
   with overlapping goals or methods, plus what those papers actually did.

A student's description of an idea uses different words than the paper that
already did it ("make the big model smaller without task data" vs
"task-agnostic knowledge distillation"). That vocabulary mismatch is the core ML
problem, and every component below targets it.

## Pipeline

```
idea ─► Claude Haiku: query expansion (HyDE-style hypothetical abstract), appended to the idea
     ─► BM25 top-100  ┐
     ─► dense top-100 ┼─► reciprocal rank fusion ─► cross-encoder rerank (top 50 + recent OpenAlex papers) ─► top k
     ─► OpenAlex live search (papers from 2024 on) ┘
     ─► Claude Sonnet: verdict + per-paper "what overlaps / how they did it / how you differ"
```

| Stage | Why it is there | Evidence |
|---|---|---|
| Corpus cleaning | 12% of papers had no abstract and were unfindable | `results/cleaning_ablation.md` |
| BM25 | exact terms (dataset names, acronyms) that embeddings blur | `results/ablation.md` |
| Dense bi-encoder | paraphrase/vocabulary mismatch | `results/embedding_comparison.md` |
| Fine-tuning | general-purpose embedders are not trained on "paper ↔ paper it builds on" | `results/finetune_sweep.md` |
| RRF fusion | BM25 and dense fail on different queries; RRF needs no score calibration | `results/ablation_significance.md` |
| Cross-encoder rerank | reads query and paper jointly; precise but ~100x costlier, so only top 50 | `results/fusion_tuning.md` |
| Query rewriting | moves a short idea into "abstract space" | `results/prompt_comparison.md` |
| OpenAlex | the index ends in 2024; "has it been done" needs recent work | qualitative (app) |
| LLM report | turns a ranked list into an answer to the student's two questions | qualitative (demo) |

## Design decisions and trade-offs

### 1. Hybrid retrieval vs dense only
Dense retrieval handles paraphrase; BM25 handles rare exact terms. RRF combines
*ranks*, so no tuning is needed to make BM25 scores (unbounded) comparable with
cosine similarity. Weights and the RRF constant were tuned on the dev split
(`results/fusion_tuning.md`: equal weights, k=10). **Evidence:** on test, the
hybrid beats BM25 by +11.2 R@5 and dense by +7.3, both significant.

### 2. Fine-tune a small model vs use a large one zero-shot
**Trade-off: accuracy vs latency and cost.** e5-large has 10x the parameters
of bge-small. On the free CPU tier of Hugging Face Spaces a query must be
encoded in well under a second, so the deployed model has to be small. We ask
whether fine-tuning a small model on in-domain citation pairs closes the gap
to large zero-shot models. Numbers: `results/embedding_comparison.md`.

### 3. Training signal: citation pairs + title pairs, with BM25 hard negatives
There are no labelled (idea, paper) pairs at scale, but the corpus has a
citation graph. Citing → cited abstract teaches "builds-on" similarity
(SPECTER's insight). Title → abstract gives short, query-like anchors. Hard
negatives are BM25 neighbours the anchor does *not* cite, from ranks 5–30,
because ranks 1–4 are often relevant but uncited (false negatives). Each
choice is ablated in the sweep (`no-hard-neg`, `citation-only`, `title-only`).
LitSearch gold papers are excluded from all training pairs to prevent leakage.

### 4. Reranker: fuse, don't replace; depth 50
The MS MARCO cross-encoder used alone *lowered* test R@5 (−3.4), because it
was trained on web search rather than literature questions. Fusing its ranking
with the first-stage ranking (RRF weight 0.5, chosen on dev) gives +4.6 R@5
(significant). **Trade-off: accuracy vs latency.** Reranking costs about 2.1 s
per query on 2 CPU cores against 38 ms without it (`results/latency.md`).
Depth 100 adds only +0.3 dev nDCG over depth 50 at twice the cost, so we use
50.

### 4b. Coverage warning
The raw cross-encoder score of the best candidate separates off-domain ideas
(about −10) from in-domain queries (minimum −0.6 over 60 test queries), so the
app warns below −3 instead of presenting unrelated papers confidently
(`notebooks/analysis.ipynb` §4).

### 5. LLM roles: small model for rewriting, larger model for the report
Rewriting runs on every query and is on the critical path, so we use a fast,
cheap model (Haiku). The report needs careful reading of up to 8 abstracts and
calibrated judgement, so we use Sonnet. Both are cached on disk.

### 6. Hallucination guards in the report
The report prompt restricts the model to the abstracts provided and lets it
say "appears novel". The code then drops any cited paper id that was not in
the candidate list, and every paper shown links to its source.

## Evaluation design

* **Dev / test split** of LitSearch queries (25% / 75%, stratified by question
  type, fixed seed). Every choice (BM25 parameters, fusion weights, rerank
  depth, prompt, fine-tuning checkpoint) uses dev; test is only for reporting.
* **Metrics.** Recall@5 and @20 (the LitSearch metrics, so we can compare to
  the paper); MRR (how far down the first hit is, which matters for "has it
  been done"); nDCG@10 (are *all* relevant papers near the top).
* **Two evaluation sets.** LitSearch (expert questions; comparable to
  published systems) and our idea-pitch set (student-style descriptions of
  held-out papers; closer to real users).
* **Significance.** Paired bootstrap (5,000 resamples over test queries) for
  each added component.
