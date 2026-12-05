# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Per-stage latency of the deployed service, with caches bypassed.

Runs N distinct test queries through PriorArtService one at a time (as a user
would) and reports p50/p95 per stage, for the configurations that matter for
the accuracy/latency trade-off.

Usage:  python scripts/benchmark_latency.py [--n 30] [--with-llm]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config, data  # noqa: E402
from priorart.service import PriorArtService, SearchOptions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--with-llm", action="store_true", help="include Claude rewrite / rerank configurations")
    p.add_argument("--embedder", default=None)
    a = p.parse_args()

    svc = PriorArtService(a.embedder)
    svc.limiter.limit = 10**9  # benchmarking, not rate limiting
    queries = data.load_queries("test")["query"].sample(a.n, random_state=config.SEED).tolist()
    configs = {
        "hybrid (no rerank)": SearchOptions(rewrite=False, live=False, rerank=False),
        "hybrid + CE rerank@50": SearchOptions(rewrite=False, live=False, rerank=True),
        "hybrid + CE rerank@50 + OpenAlex": SearchOptions(rewrite=False, live=True, rerank=True),
    }
    if a.with_llm:
        configs["+ Claude rewrite"] = SearchOptions(rewrite=True, live=True, rerank=True)
        configs["+ Claude rewrite + Claude rerank@20"] = SearchOptions(rewrite=True, live=True, rerank=True,
                                                                         llm_rerank=True)
    svc.search(queries[0], configs["hybrid (no rerank)"])  # warm-up (model graph, BLAS threads)

    rows = []
    for name, opts in configs.items():
        stages: dict[str, list[float]] = {}
        for q in queries:
            svc.cache = type(svc.cache)()  # bypass the result cache
            res = svc.search(q, opts)
            for k, v in res.timings_ms.items():
                stages.setdefault(k, []).append(v)
        for stage, vals in stages.items():
            rows.append({"configuration": name, "stage": stage, "p50 ms": round(float(np.median(vals)), 1),
                         "p95 ms": round(float(np.percentile(vals, 95)), 1)})
    df = pd.DataFrame(rows)
    hw = f"{platform.processor() or platform.machine()}, {__import__('os').cpu_count()} CPUs"
    import torch
    if torch.cuda.is_available():
        hw += f", GPU {torch.cuda.get_device_name(0)}"
    md = (f"### Service latency per stage ({a.n} test queries, caches bypassed; {hw})\n\n"
          + df.to_markdown(index=False) + "\n")
    (config.RESULTS_DIR / "latency.md").write_text(md)
    df.to_csv(config.RESULTS_DIR / "latency.csv", index=False)
    print(md)
    totals = df[df["stage"] == "total"].set_index("configuration")["p50 ms"].to_dict()
    (config.RESULTS_DIR / "latency_totals.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
