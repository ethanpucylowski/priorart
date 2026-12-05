# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Build the contrastive fine-tuning dataset from the corpus citation graph.

Two kinds of (anchor, positive, hard_negative) triples:

* citation  anchor = citing paper (title + start of abstract)
            positive = a paper it cites
            Teaches "papers that build on each other are close" (SPECTER-style).
* title     anchor = a paper's title, positive = its abstract alone
            Short, query-like anchors, closer to what users type.

Hard negatives come from BM25: lexically similar papers that the anchor paper
does *not* cite. These are the confusers a bi-encoder most needs to learn to
push away. We take them from ranks 5-30, not 1-4, because the very top BM25 hits
are often uncited but genuinely relevant (false negatives).

Leakage control: no pair involves a LitSearch gold paper, as anchor or
positive, so the evaluation stays clean. The split is by anchor paper, so
validation anchors never appear in training.

Usage:  python scripts/build_training_pairs.py [--max-pairs 120000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config, data  # noqa: E402
from priorart.data import doc_text, truncate_words  # noqa: E402
from priorart.retrieval import BM25Retriever  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-pairs", type=int, default=120_000)
    p.add_argument("--val-frac", type=float, default=0.03)
    p.add_argument("--neg-ranks", default="5,30")
    a = p.parse_args()
    rng = np.random.default_rng(config.SEED)
    lo, hi = map(int, a.neg_ranks.split(","))

    corpus = data.load_corpus()
    queries = data.load_queries("all")
    gold = {c for ids in queries["corpusids"] for c in ids}
    text = dict(zip(corpus["corpusid"], (doc_text(t, ab) for t, ab in zip(corpus["title"], corpus["abstract"]))))
    title = dict(zip(corpus["corpusid"], corpus["title"]))
    abstract = dict(zip(corpus["corpusid"], corpus["abstract"]))
    cites = dict(zip(corpus["corpusid"], corpus["citations"]))

    usable = corpus[~corpus["corpusid"].isin(gold) & (corpus["abstract"].str.split().str.len() >= 30)]
    usable_ids = set(usable["corpusid"])

    # --- candidate pairs ---------------------------------------------------- #
    rows = []
    for pid in usable["corpusid"]:
        for c in cites[pid]:
            if c in usable_ids and c != pid:
                rows.append(("citation", pid, truncate_words(text[pid], 120), c, text[c]))
    n_cit = len(rows)
    for pid in usable["corpusid"]:
        if len(title[pid].split()) >= 4:
            rows.append(("title", pid, title[pid], pid, abstract[pid]))
    pairs = pd.DataFrame(rows, columns=["kind", "anchor_id", "anchor", "pos_id", "positive"])
    print(f"candidates: {n_cit} citation, {len(pairs) - n_cit} title")

    # Balance the two kinds, then cap.
    per_kind = a.max_pairs // 2
    pairs = pd.concat(
        [g.sample(min(len(g), per_kind), random_state=config.SEED) for _, g in pairs.groupby("kind")],
        ignore_index=True,
    )

    # --- hard negatives from BM25 ------------------------------------------- #
    bm25 = BM25Retriever(corpus)
    negs = []
    for start in range(0, len(pairs), 2000):
        chunk = pairs.iloc[start:start + 2000]
        hits = bm25.search(list(chunk["anchor"]), k=hi)
        for (_, r), h in zip(chunk.iterrows(), hits):
            banned = {r.anchor_id, r.pos_id, *cites[r.anchor_id]} | gold
            cands = [d for d, _ in h[lo:hi] if d not in banned]
            negs.append(int(rng.choice(cands)) if cands else -1)
        print(f"  negatives {min(start + 2000, len(pairs))}/{len(pairs)}", end="\r")
    pairs["neg_id"] = negs
    pairs = pairs[pairs["neg_id"] >= 0].copy()
    pairs["negative"] = pairs["neg_id"].map(text)

    # --- split by anchor paper ---------------------------------------------- #
    anchors = pairs["anchor_id"].unique()
    rng.shuffle(anchors)
    val_anchors = set(anchors[: int(len(anchors) * a.val_frac)])
    is_val = pairs["anchor_id"].isin(val_anchors)
    pairs = pairs.sample(frac=1.0, random_state=config.SEED)
    pairs[~is_val].to_parquet(config.TRAIN_PAIRS_PATH, index=False)
    pairs[is_val].to_parquet(config.VAL_PAIRS_PATH, index=False)

    stats = {
        "train": int((~is_val).sum()), "val": int(is_val.sum()),
        "by_kind": pairs["kind"].value_counts().to_dict(),
        "hard_negative_ranks": [lo, hi],
        "excluded_gold_papers": len(gold),
    }
    (config.RESULTS_DIR / "training_pairs_stats.json").write_text(json.dumps(stats, indent=2))
    print("\n" + json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
