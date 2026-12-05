# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Central paths and defaults, so scripts, notebooks and the app agree."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PRIORART_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = ROOT / "models" / "indexes"
CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "docs" / "results"
CACHE_DIR = ROOT / ".cache"

CORPUS_PATH = PROCESSED_DIR / "corpus.parquet"
QUERIES_PATH = PROCESSED_DIR / "queries.parquet"
TRAIN_PAIRS_PATH = PROCESSED_DIR / "train_pairs.parquet"
VAL_PAIRS_PATH = PROCESSED_DIR / "val_pairs.parquet"
PITCHES_PATH = PROCESSED_DIR / "idea_pitches.parquet"

SEED = 42

# Embedding models we compare. "query"/"doc" are the prefixes each model was
# trained with; using the wrong prefix measurably hurts retrieval.
EMBEDDING_MODELS: dict[str, dict[str, str]] = {
    "minilm": {
        "hf": "sentence-transformers/all-MiniLM-L6-v2",
        "query": "",
        "doc": "",
    },
    "bge-small": {
        "hf": "BAAI/bge-small-en-v1.5",
        "query": "Represent this sentence for searching relevant passages: ",
        "doc": "",
    },
    "e5-small": {
        "hf": "intfloat/e5-small-v2",
        "query": "query: ",
        "doc": "passage: ",
    },
    "specter2": {
        # SPECTER2 base (no adapter) via sentence-transformers mean pooling.
        "hf": "allenai/specter2_base",
        "query": "",
        "doc": "",
    },
    "e5-large": {
        "hf": "intfloat/e5-large-v2",
        "query": "query: ",
        "doc": "passage: ",
    },
}

DEFAULT_EMBEDDER = "bge-small"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
# RRF weight of the cross-encoder ranking relative to the first-stage ranking.
# None = use the cross-encoder ranking alone. Chosen on the dev split
# (docs/results/fusion_tuning.md).
DEFAULT_FUSE_WEIGHT: float | None = 0.5
DEFAULT_RERANK_DEPTH = 50
# RRF constant for BM25 + dense fusion (dev: k=10 > k=60 at equal weights).
HYBRID_K_RRF = 10
# Below this raw cross-encoder score for the best candidate, warn that the idea
# may be outside the corpus. In-domain test queries: median 3.7, min -0.6;
# off-domain probes (biology, cooking): about -10 (notebooks/analysis.ipynb §4).
LOW_MATCH_SCORE = -3.0

for _d in (PROCESSED_DIR, INDEX_DIR, CHECKPOINT_DIR, RESULTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
