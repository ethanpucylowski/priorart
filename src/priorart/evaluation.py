# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Run a retriever over LitSearch queries and summarise the results the same
way the LitSearch paper does (Table 3), plus our extra metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from . import config
from .metrics import all_metrics


def run_retriever(retriever, queries: pd.DataFrame, k: int = 100,
                  query_fn: Callable[[Sequence[str]], Sequence[str]] | None = None,
                  batch: int = 64) -> pd.DataFrame:
    """Retrieve for every query; returns one row per query with metrics, the
    ranked ids, and wall-clock latency per query."""
    texts = list(queries["query"])
    if query_fn is not None:
        texts = list(query_fn(texts))
    rows, t0 = [], time.perf_counter()
    for start in range(0, len(texts), batch):
        rows.extend(retriever.search(texts[start:start + batch], k=k))
    per_query_ms = 1000 * (time.perf_counter() - t0) / max(len(texts), 1)

    out = queries[["qid", "query", "query_set", "source", "kind", "specificity", "quality",
                   "split", "corpusids"]].copy()
    out["ranked"] = [[d for d, _ in hits] for hits in rows]
    metrics = [all_metrics(r, g) for r, g in zip(out["ranked"], out["corpusids"])]
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(metrics)], axis=1)
    out.attrs["ms_per_query"] = per_query_ms
    out.attrs["system"] = getattr(retriever, "name", "retriever")
    return out


def litsearch_table(res: pd.DataFrame) -> dict[str, float]:
    """The eight numbers in LitSearch Table 3 (percent)."""
    def m(mask, col):
        return round(float(100 * res.loc[mask, col].mean()), 1)

    inline, author = res["source"] == "inline", res["source"] == "author"
    broad, spec = res["kind"] == "broad", res["kind"] == "specific"
    return {
        "inline_broad_R@20": m(inline & broad, "R@20"),
        "inline_spec_R@5": m(inline & spec, "R@5"),
        "inline_spec_R@20": m(inline & spec, "R@20"),
        "author_broad_R@20": m(author & broad, "R@20"),
        "author_spec_R@5": m(author & spec, "R@5"),
        "author_spec_R@20": m(author & spec, "R@20"),
        "avg_broad_R@20": m(broad, "R@20"),
        "avg_spec_R@5": m(spec, "R@5"),
    }


def summary(res: pd.DataFrame) -> dict:
    overall = {k: round(float(100 * res[k].mean()), 1) for k in ["R@5", "R@20", "R@100", "MRR", "nDCG@10"]}
    return {
        "system": res.attrs.get("system"),
        "n_queries": len(res),
        "ms_per_query": round(res.attrs.get("ms_per_query", float("nan")), 1),
        "overall": overall,
        "litsearch_table3": litsearch_table(res),
    }


def save_run(res: pd.DataFrame, name: str, out_dir: Path = config.RESULTS_DIR / "runs") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = summary(res)
    (out_dir / f"{name}.json").write_text(json.dumps(s, indent=2))
    res.drop(columns=["query"]).to_parquet(out_dir / f"{name}.parquet", index=False)
    return s


# Reported numbers from Ajith et al. (2024), Table 3, for comparison.
PAPER_TABLE3 = {
    "BM25": [37.4, 38.5, 55.8, 48.6, 62.6, 73.5, 39.9, 50.0],
    "GTR-T5-large": [45.7, 38.5, 51.5, 37.1, 40.8, 55.9, 43.8, 39.6],
    "Instructor-XL": [56.3, 48.9, 60.0, 57.1, 55.9, 70.1, 56.5, 52.3],
    "E5-large-v2": [55.8, 50.4, 63.9, 54.3, 62.6, 75.8, 55.4, 56.2],
    "GritLM-7B": [69.7, 67.7, 77.9, 74.3, 82.5, 89.1, 70.8, 74.8],
    "GPT-4o rerank (w/ GritLM)": [74.7, 73.2, 79.9, 77.1, 85.8, 92.4, 75.3, 79.2],
}
TABLE3_COLS = ["inline_broad_R@20", "inline_spec_R@5", "inline_spec_R@20", "author_broad_R@20",
               "author_spec_R@5", "author_spec_R@20", "avg_broad_R@20", "avg_spec_R@5"]
