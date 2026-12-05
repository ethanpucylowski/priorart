# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Hyper-parameter sweep + data ablation for fine-tuning, then pick the best
run by LitSearch *dev* nDCG@10 and copy it to models/checkpoints/best_finetuned.

Usage:  python scripts/sweep_finetune.py [--base bge-small] [--quick]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config  # noqa: E402
from priorart.finetune import FinetuneConfig, train  # noqa: E402

# name -> overrides. The first block is the learning-rate sweep; the second
# block varies one design choice at a time from the default.
SWEEP = {
    "lr1e-5": dict(lr=1e-5),
    "lr2e-5": dict(lr=2e-5),
    "lr5e-5": dict(lr=5e-5),
    "no-hard-neg": dict(use_hard_negatives=False),
    "citation-only": dict(kinds="citation"),
    "title-only": dict(kinds="title"),
    "scale50": dict(scale=50.0),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="bge-small")
    p.add_argument("--only", default=None, help="comma-separated subset of runs")
    p.add_argument("--quick", action="store_true", help="30k pairs per run instead of all")
    p.add_argument("--smoke", action="store_true", help="tiny CPU check of the whole sweep path")
    a = p.parse_args()

    names = a.only.split(",") if a.only else list(SWEEP)
    rows = []
    for name in names:
        run_name = f"{'smoke-' if a.smoke else ''}ft-{a.base}-{name}"
        out = config.CHECKPOINT_DIR / run_name
        metrics_path = out / "best_dev_metrics.json"
        if not metrics_path.exists():
            base = FinetuneConfig(base=a.base, run_name=run_name,
                                  max_train_pairs=30_000 if a.quick else None)
            if a.smoke:
                base = replace(base, max_steps=4, max_train_pairs=64, batch_size=8, eval_steps=2,
                               eval_distractors=200)
            cfg = replace(base, **SWEEP[name])
            train(cfg)
        m = json.loads(metrics_path.read_text())
        hist = json.loads((out / "log_history.json").read_text())
        steps = max((h.get("step", 0) for h in hist), default=0)
        rows.append({"run": name, **{k: v for k, v in SWEEP[name].items()},
                     "steps": steps,
                     "dev nDCG@10": round(100 * m["litsearch-dev_cosine_ndcg@10"], 1),
                     "dev R@5": round(100 * m["litsearch-dev_cosine_recall@5"], 1),
                     "dev R@20": round(100 * m["litsearch-dev_cosine_recall@20"], 1),
                     "dev MRR@10": round(100 * m["litsearch-dev_cosine_mrr@10"], 1)})

    df = pd.DataFrame(rows).fillna("")
    best = df.sort_values("dev nDCG@10", ascending=False).iloc[0]["run"]
    md = ("### Fine-tuning sweep (LitSearch dev split, 20k-paper sub-corpus)\n\n"
          + df.to_markdown(index=False) + f"\n\nSelected: **{best}** (highest dev nDCG@10).\n")
    tag = "_smoke" if a.smoke else ""
    (config.RESULTS_DIR / f"finetune_sweep{tag}.md").write_text(md)
    df.to_csv(config.RESULTS_DIR / f"finetune_sweep{tag}.csv", index=False)
    print(md)

    src = config.CHECKPOINT_DIR / f"{'smoke-' if a.smoke else ''}ft-{a.base}-{best}" / "best"
    dst = config.CHECKPOINT_DIR / ("smoke_best_finetuned" if a.smoke else "best_finetuned")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    figs = config.RESULTS_DIR / "figures"
    figs.mkdir(exist_ok=True)
    shutil.copy(src.parent / "training_curves.png", figs / f"training_curves_best{tag}.png")
    (dst / "selected_from.txt").write_text(f"ft-{a.base}-{best}\n")
    print(f"best -> {dst}")


if __name__ == "__main__":
    main()
