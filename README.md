# PriorArt: has my research idea already been done?

PriorArt takes a research project idea written in plain language and finds the most similar
published papers. It tells you whether the idea has already been done and summarizes how others
approached it. Under the hood it's a hybrid retrieval system (BM25 + a fine-tuned bi-encoder +
a cross-encoder reranker, with Claude for query expansion and the written analysis), evaluated on
the LitSearch benchmark (Ajith et al., EMNLP 2024).

![PriorArt web app: an idea typed in, options on the right, ranked related papers below](docs/results/figures/app_screenshot.png)

## What it Does

Students and researchers often find out that their idea was already published only after weeks of
work, because search engines match *words*, and a newcomer's words ("make a big model smaller
without task data") are not the field's words ("task-agnostic knowledge distillation"). The
LitSearch paper found that Google Search trails the best research retriever by 32 points on this
kind of question. PriorArt closes that vocabulary gap. It searches 64k ML/NLP papers with keyword
search (BM25) and with a sentence-embedding model fine-tuned on the papers' citation graph, fuses
the two rankings, and reranks the top candidates with a cross-encoder. It also pulls in recent
papers live from OpenAlex. Claude then reads the top abstracts and writes a verdict ("already done",
"closely related work exists", "partially explored", or "no close match found"), with what each
paper did and how your idea differs. On LitSearch's literature-search questions, the retrieval
pipeline finds the target paper in the top 5 for **63%** of test questions, against
**48%** for BM25 alone.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/download_data.py && python scripts/prepare_data.py   # ~1 min
python scripts/build_index.py --model bge-small                     # ~1 min on GPU, ~1 h on CPU
export ANTHROPIC_API_KEY=sk-ant-...                                  # optional; the app degrades gracefully without it
python app/app.py                                                    # open http://localhost:7860
```

Full instructions, including the GPU training pipeline and how to reproduce every number below,
are in [SETUP.md](SETUP.md).

## Video Links

- **Demo (non-technical, 3–5 min):** https://duke.box.com/s/ns5pn7cvuje4n70c84n6y0zl3gaclywi
- **Technical walkthrough (5–10 min):** https://duke.box.com/s/hsu6zahwixsgbr6zpuzicasncc7vhi5p

## Evaluation

**Data.** LitSearch: 597 literature-search questions with gold papers, over a 64,183-paper corpus
(mostly ACL Anthology and ICLR). The questions are split into **dev** (147, used for every tuning
decision) and **test** (450, used only for the numbers below), stratified by question type.
**Metrics:** Recall@5/@20 (the LitSearch metrics), MRR (how far down the first hit is, which
matters for "has it been done?") and nDCG@10 (are *all* relevant papers near the top?).

### 1. Reproducing the published baseline

Plain BM25 reproduces the paper's headline number: **49.9 vs 50.0** average specific-question R@5
(all 597 queries). Tokenization matters: adding stemming and stop-word removal shifts results by up
to 17 points on individual cells. → [docs/results/reproduce_bm25.md](docs/results/reproduce_bm25.md)

### 2. What each component contributes (test split)

| System (dense = bge-small) | R@5 | R@20 | MRR | nDCG@10 | p50 latency* |
|---|---|---|---|---|---|
| BM25 only | 47.5 | 60.3 | 37.1 | 40.4 | 2 ms |
| Dense only | 51.4 | 65.6 | 40.3 | 43.6 | 36 ms |
| Hybrid (BM25 + dense, RRF) | 58.7 | 71.7 | 47.5 | 51.3 | 38 ms |
| Hybrid + cross-encoder alone | 55.3 | 72.2 | 45.0 | 48.7 | 2.2 s |
| **Hybrid + cross-encoder fused (deployed)** | **63.3** | **72.6** | **50.3** | **53.9** | 2.2 s |

\*Per query through the deployed service on 2 CPU cores, caches bypassed ([latency.md](docs/results/latency.md)).

Fusion adds +11.2 R@5 over BM25 and +7.3 over dense, and fused reranking adds another +4.6. All
three are significant under a paired bootstrap over test queries (95% CIs exclude 0;
[ablation_significance.md](docs/results/ablation_significance.md)). The surprise: the
off-the-shelf MS MARCO cross-encoder *lowers* R@5 when used on its own (−3.4, borderline: CI
[−6.9, 0.0]). It was trained on web-search queries, not literature questions. Fusing its ranking
with the first-stage ranking via RRF (weight 0.5, chosen on dev from 12 depth × weight settings,
[fusion_tuning.md](docs/results/fusion_tuning.md)) turns it into the largest single gain after
fusion. **Design trade-off:** reranking costs about 2.1 s per query on CPU for +4.6 R@5. We accept
that for an interactive tool, and rerank 50 candidates rather than 100 (+0.3 nDCG on dev for twice
the cost).

### 3. Against published systems (LitSearch Table 3 columns)

| System | Params | Avg. specific R@5 | Avg. broad R@20 |
|---|---|---|---|
| BM25 (paper) | – | 50.0 | 39.9 |
| Instructor-XL (paper) | – | 52.3 | 56.5 |
| E5-large-v2 (paper) | 335M | 56.2 | 55.4 |
| GritLM-7B (paper) | 7B | 74.8 | 70.8 |
| GPT-4o rerank w/ GritLM (paper) | 7B + GPT-4o | 79.2 | 75.3 |
| **Ours: hybrid + fused rerank (test)** | 33M + 23M | **67.6** | **60.1** |

Published numbers use all 597 queries; ours use the 450-query test split (the other 147 were used
for tuning). Full eight-column table: [compare_published.md](docs/results/compare_published.md).

With a 33M-parameter embedding model, the pipeline beats every published retriever in the paper
except GritLM-7B, which is 200x larger and impractical to serve on a free CPU host.

### 4. Fine-tuning the embedding model

Zero-shot comparison (dense retrieval only, test split): bge-small reaches 51.4 R@5 vs 40.7 for
all-MiniLM-L6 ([embedding_comparison.md](docs/results/embedding_comparison.md)).

We fine-tune bge-small contrastively (MultipleNegativesRankingLoss) on 116k triples built from the
corpus citation graph: citing → cited paper, title → own abstract, with BM25 hard negatives from
ranks 5–30. No LitSearch gold paper appears in any training pair. The sweep varies learning rate
(1e-5 / 2e-5 / 5e-5) and temperature, and ablates hard negatives and each pair type; the checkpoint
is selected by dev nDCG@10.

**Status: implemented and smoke-tested end to end, but the full sweep was not run before the
deadline.** `bash scripts/run_gpu_pipeline.sh` runs the sweep, picks the best checkpoint, builds its
index and adds the SPECTER2 / e5 rows to the model comparison; `python scripts/run_experiments.py all`
then uses the fine-tuned model in every table automatically.

### 5. Query rewriting with Claude, and the idea-pitch set

* **Query rewriting.** Three prompt designs are compared on the dev split with BM25, dense and
  hybrid retrieval: keyword expansion, HyDE (write the abstract of a paper that answers the idea)
  and HyDE with explicit reasoning first ([`llm.py`](src/priorart/llm.py)).
* **Claude listwise reranking** of the top 20, as in the paper's strongest configuration.
* **Idea-pitch set.** LitSearch questions are written by researchers who know the target paper. To
  test PriorArt's actual use case, `scripts/make_idea_pitches.py` takes 200 held-out papers
  (never used in training) and has Claude rewrite each as a student's plain-language project pitch,
  with the title words, method names and dataset names removed. We then measure
  **has-it-been-done** (is the source paper found? R@5, MRR) and **how-did-others-do-it** (are the
  papers it cites found? nDCG@10).

**Status: implemented, not run before the deadline.** All three Claude roles run in the app; the
quantitative comparisons are one command each with an API key:
`python scripts/run_experiments.py prompts`, `python scripts/make_idea_pitches.py --n 200` then
`python scripts/run_experiments.py pitches`.

### 6. Error analysis and edge cases

* 35.8% of test queries miss at R@5: **77** because the gold paper never reaches the top-100
  candidates (first-stage recall), **84** because it is a candidate but ranked too low.
* **Vocabulary mismatch drives failure.** By quartile of query–paper word overlap, R@5 is
  29 / 57 / 82 / 85 (BM25: 12 / 39 / 63 / 76). Our gains are largest exactly where students'
  wording differs from the paper's.
* 27 of the 161 misses return a paper that cites or is cited by the gold paper: related work a
  student would still want, counted wrong by single-answer labels.
* **Edge cases.** Off-domain ideas (biology, cooking) get a best cross-encoder score around −10
  vs ≥ −0.6 for every in-domain query, so the app warns when an idea looks outside its coverage.
  Typos and one-phrase queries degrade confidence. Details and figures are in
  [notebooks/analysis.ipynb](notebooks/analysis.ipynb).

![Error analysis](docs/results/figures/error_analysis.png)

### 7. Latency

| Configuration (2 CPU cores, p50) | Total |
|---|---|
| Hybrid retrieval only | 38 ms |
| + cross-encoder rerank of top 50 | 2.2 s |
| + live OpenAlex search (recent papers) | 3.8 s |

Claude calls add their own latency (rewriting is on the critical path; the report runs last). All
API responses are cached, so repeated ideas return instantly. Per-stage p50/p95:
[latency.md](docs/results/latency.md).

More: [docs/architecture.md](docs/architecture.md) (design decisions and trade-offs),
[notebooks/analysis.ipynb](notebooks/analysis.ipynb) (figures, error analysis),
[docs/results/](docs/results/) (every table as markdown + CSV).

## Individual Contributions

Solo project.

## Repository layout

```
src/priorart/   data cleaning, retrieval, fine-tuning, LLM layer, evaluation, service
scripts/        entry points: data, indexing, training, experiments, deployment
app/            Gradio web app
notebooks/      analysis.ipynb (figures, error analysis, edge cases)
data/ models/   regenerated by scripts (see the README in each)
docs/           architecture, results tables, video outlines
tests/          unit tests (pytest)
```
