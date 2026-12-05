# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Encode the corpus with a bi-encoder and save the embedding index.

Usage:
    python scripts/build_index.py --model bge-small            # a model key from config
    python scripts/build_index.py --model models/checkpoints/ft-bge-small/best
    python scripts/build_index.py --model minilm --corpus raw  # for the cleaning ablation
    python scripts/build_index.py --model bge-small --update   # after a cleaning change
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config  # noqa: E402
from priorart.retrieval import EmbeddingSpec, build_dense_index, index_path, update_dense_index  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--corpus", choices=["clean", "raw"], default="clean")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None, help="cuda / cpu / mps (auto if unset)")
    p.add_argument("--update", action="store_true",
                   help="re-encode only papers whose text changed since the index was built")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)

    path = config.CORPUS_PATH if a.corpus == "clean" else config.PROCESSED_DIR / "corpus_raw.parquet"
    corpus = pd.read_parquet(path)
    spec = EmbeddingSpec.from_key(a.model)
    if a.update and index_path(spec.key, a.corpus).with_suffix(".hash.npy").exists():
        n = update_dense_index(spec, corpus, a.corpus, a.batch_size, a.device)
        print(f"re-encoded {n} changed papers")
    else:
        print(build_dense_index(spec, corpus, a.corpus, a.batch_size, a.device))


if __name__ == "__main__":
    main()
