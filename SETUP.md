# Setup

## For graders: fastest way to try it

* **Without any API key:** follow steps 1–3 and 5 below. Without
  `ANTHROPIC_API_KEY`, the app still runs end-to-end. Query expansion and the
  written analysis are skipped, with a visible notice, and you get the ranked
  papers from hybrid retrieval + reranking.

## 1. Environment

Python 3.11+ (developed on 3.13).

```bash
cd priorart          # the cloned repository
python -m venv .venv && source .venv/bin/activate
# GPU machines: install the PyTorch build for your CUDA version first
#   https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## 2. Data (≈1.3 GB download, ~1 minute to process)

```bash
python scripts/download_data.py        # LitSearch queries + corpus from Hugging Face
python scripts/prepare_data.py         # cleaning + dev/test split -> data/processed/
python scripts/build_training_pairs.py # fine-tuning pairs (only needed to train)
```

## 3. Embedding index

You need at least one dense index. On CPU, `bge-small` takes about 60 minutes;
on a GPU it takes about 1 minute.

```bash
python scripts/build_index.py --model bge-small            # add --device cuda on a GPU
```

To reproduce everything (model comparison, fine-tuning sweep, fine-tuned
index), run the GPU pipeline. It takes about 1.5–3 h on one GPU and is safe to
re-run, since finished steps are skipped:

```bash
bash scripts/run_gpu_pipeline.sh
```

## 4. API keys (optional but recommended)

| Variable | Used for | Without it |
|---|---|---|
| `ANTHROPIC_API_KEY` | query rewriting, prior-work report, pitch dataset | features skipped with a notice |
| `OPENALEX_API_KEY` / `OPENALEX_MAILTO` | live search for recent papers | works keyless at OpenAlex's free daily allowance |
| `PRIORART_EMBEDDER` | which index the app uses | `bge-small` |
| `PRIORART_RATE_LIMIT` | requests per minute per client | 10 |

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

All Claude and OpenAlex responses are cached in `.cache/`, so re-running
experiments costs nothing after the first run.

## 5. Run the app

```bash
python app/app.py                                            # http://localhost:7860
PRIORART_EMBEDDER=models/checkpoints/best_finetuned python app/app.py   # fine-tuned model
```

Startup takes about 20 s (loading the corpus, BM25 and the models). Request logs go to
`logs/requests.jsonl`.

## 6. Reproduce the evaluation

```bash
python scripts/run_experiments.py all            # everything; add --no-llm to skip Claude calls
python scripts/make_idea_pitches.py --n 200      # idea-pitch eval set (needs ANTHROPIC_API_KEY)
python scripts/run_experiments.py pitches
python -m pytest -q tests                        # unit tests
```

Tables are written to `docs/results/*.md`. The analysis notebook
`notebooks/analysis.ipynb` makes the figures and the error analysis.

## 7. Deploy to Hugging Face Spaces

```bash
python scripts/prepare_space.py --embedder models/checkpoints/best_finetuned
huggingface-cli login
huggingface-cli upload <user>/priorart space_build . --repo-type space
```

Then add `ANTHROPIC_API_KEY` under the Space's *Settings → Secrets*.
