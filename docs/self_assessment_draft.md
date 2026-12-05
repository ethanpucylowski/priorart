# Self-assessment draft

Copy into `self_assessment_template.docx` after you have run the GPU pipeline
and checked every claim yourself. Items marked ⚠️ depend on a step you still
have to run. Claim them only once the evidence exists.

## Category 1: Machine Learning (claim up to 15; strongest first)

| # | Rubric item | Pts | Evidence |
|---|---|---|---|
| 1 | **Developed** a RAG system with a custom retrieval pipeline (hybrid search, reranking, embedding model selection with comparison) | 10 | `src/priorart/retrieval.py` (BM25, dense, `reciprocal_rank_fusion`, `CrossEncoderReranker`), `src/priorart/service.py::search`, generation grounded in the retrieved abstracts in `src/priorart/llm.py::prior_work_report`; `docs/results/ablation.md` |
| 2 | Reproduced quantitative results from a published paper with documented validation | 10 | LitSearch BM25: `scripts/run_experiments.py::exp_reproduce`, `docs/results/reproduce_bm25.md` (49.9 vs 50.0 avg specific R@5) |
| 3 | Demonstrated improved performance over a baseline from a published paper | 10 | `docs/results/compare_published.md`: our pipeline reaches 67.6 avg. specific R@5 (test) vs the paper's BM25 50.0, E5-large-v2 56.2, Instructor-XL 52.3 |
| 4 | Deployed model as a functional web application with UI | 10 | `app/app.py`, hosted Space ⚠️ (deploy with `scripts/prepare_space.py`), screenshots in README |
| 5 | Production-grade deployment (rate limiting, caching, monitoring/logging, error handling) | 10 | `src/priorart/service.py`: `SlidingWindowRateLimiter`, `LRUCache`, `RequestLogger` (JSONL), graceful degradation; on-disk API caches in `llm.py`/`openalex.py`; tests in `tests/test_llm_and_service.py` |
| 6 | Collected/constructed an original dataset through API integration with documented methodology | 10 | `scripts/build_training_pairs.py` (116k citation/title triples, BM25 hard negatives, leakage exclusion), `scripts/make_idea_pitches.py` (Claude API, held-out papers) ⚠️ run it, `src/priorart/openalex.py` |
| 7 | Completed project individually | 10 | — |
| 8 | **Modified/Adapted** a transformer language model by fine-tuning ⚠️ | 7 | `src/priorart/finetune.py` (MultipleNegativesRankingLoss, hard negatives); `docs/results/finetune_sweep.md`, training curves `docs/results/figures/training_curves_best.png` |
| 9 | Ablation study varying ≥2 independent design choices | 7 | `docs/results/ablation.md` (fusion × reranking × query rewriting) + `ablation_significance.md` (paired bootstrap); fine-tuning data ablations (hard negatives, pair types) in `finetune_sweep.md` |
| 10 | Compared multiple model architectures quantitatively with a controlled setup | 7 | `docs/results/embedding_comparison.md` (MiniLM, bge-small, e5-small, SPECTER2, e5-large, fine-tuned; same corpus, queries and metrics) ⚠️ GPU pipeline |
| 11 | Error analysis with visualization and failure cases | 7 | `notebooks/analysis.ipynb` §3 (recall vs ranking failures, word-overlap quartiles, failure examples), `docs/results/figures/error_analysis.png` |
| 12 | Systematic hyper-parameter tuning on validation data (≥3 configurations) | 5 | `docs/results/fusion_tuning.md` (18 configurations on dev) and `finetune_sweep.md` (learning rate 1e-5/2e-5/5e-5, temperature) |
| 13 | API calls to a state-of-the-art model with meaningful integration | 5 | `src/priorart/llm.py`: query rewriting, listwise reranking, structured JSON report with validation; caching + retries |
| 14 | Analyzed model behavior on edge cases / out-of-distribution inputs | 5 | `notebooks/analysis.ipynb` §4 (short, typo, non-English, off-domain inputs; finding turned into the app's coverage warning, `config.LOW_MATCH_SCORE`) |
| 15 | Prompt engineering with evaluation of ≥3 prompt designs | 3 | `src/priorart/llm.py::REWRITE_PROMPTS`, `docs/results/prompt_comparison.md` ⚠️ needs API key |

Total claimed: 116 against the 73 cap, leaving a buffer if graders reject
some items. Alternates if one of the ⚠️ items does not happen:
*used ≥3 evaluation metrics* (3), *measured inference time* (3),
*documented a design decision with evidence* (3: reranker fusion vs CE-only,
`docs/architecture.md`), *trained on GPU* (3), *learning-rate scheduling* (3),
*train/val/test split* (3), *training curves* (3), *explained the architecture
in the walkthrough* (3), *substantive ATTRIBUTION account* (3).

Do **not** also claim "used sentence embeddings for retrieval" or "used RAG
through a framework": those are the same work as item 1.

## Category 2: Following Directions

- [ ] Self-assessment with ≤15 ML selections and evidence (3)
- [x] SETUP.md (1) · [x] ATTRIBUTION.md (1, finish the ✏️ parts) · [x] requirements.txt (1)
- [x] README: What it Does (1) · Quick Start (1) · Video Links (1, add links) · Evaluation (1)
- [ ] Demo video 3–5 min, no code (2) · [ ] Technical walkthrough 5–10 min (2)
- [ ] Self-reflection in the self-assessment document (3)

## Category 3: Cohesion and Motivation

- README states one goal: *find out whether a research idea has been done, and how* (3)
- Demo explains why it matters to non-experts (3)
- Grounded in a published benchmark and paper (LitSearch) (3)
- Walkthrough shows components feeding each other (2) · problem → approach → solution → evaluation (2)
- Design choices justified with numbers (`docs/architecture.md`) (2)
- Metrics measure the objectives: "has it been done" = known-item R@k/MRR; "how did others do it" = related-work nDCG (2)
- Every claimed ML item is part of the single pipeline (2)
- Clean codebase: delete `models/checkpoints/smoke` and any unused files before submitting (2)
