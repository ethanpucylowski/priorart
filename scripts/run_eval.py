# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Evaluate one retrieval system on LitSearch.

Usage:
    python scripts/run_eval.py --system bm25 --split all --name bm25_all
    python scripts/run_eval.py --system "bm25+dense:bge-small>rerank" --split test
    python scripts/run_eval.py --system bm25 --corpus raw --name bm25_rawcorpus
    python scripts/run_eval.py --system "dense:bge-small" --rewrite hyde_v2   # LLM query rewriting

Writes docs/results/runs/<name>.{json,parquet}.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import data, evaluation, pipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--system", required=True)
    p.add_argument("--split", default="test", choices=["dev", "test", "all"])
    p.add_argument("--corpus", default="clean", choices=["clean", "raw"])
    p.add_argument("--rewrite", default=None, help="query-rewrite prompt id (see priorart.llm)")
    p.add_argument("--k1", type=float, default=0.9)
    p.add_argument("--b", type=float, default=0.4)
    p.add_argument("--weights", default=None, help="comma-separated RRF weights")
    p.add_argument("--name", default=None)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    weights = [float(w) for w in a.weights.split(",")] if a.weights else None
    system = pipeline.build(a.system, a.corpus, a.k1, a.b, weights)
    queries = data.load_queries(a.split)

    query_fn = None
    if a.rewrite:
        from priorart.llm import QueryRewriter
        query_fn = QueryRewriter(a.rewrite).rewrite_many

    res = evaluation.run_retriever(system, queries, query_fn=query_fn)
    name = a.name or f"{a.system}__{a.corpus}__{a.split}" + (f"__{a.rewrite}" if a.rewrite else "")
    name = name.replace("/", "_").replace(">", "_rr_").replace(":", "-").replace("+", "_plus_")
    s = evaluation.save_run(res, name)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
