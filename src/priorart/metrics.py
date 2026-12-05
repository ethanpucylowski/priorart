# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Ranking metrics. ``ranked`` is a list of doc ids (best first); ``gold`` is the
set of relevant ids. All metrics are averaged over queries by the caller.

* recall@k   fraction of gold papers found in the top k. LitSearch's headline
             metric; it answers "would the user see the prior work at all?"
* MRR        1 / rank of the first gold paper. Answers "how far down do they
             have to scroll?" which matters for the 'has it been done' check.
* nDCG@k     rank-discounted gain with binary relevance, normalised by the
             ideal ranking. Rewards putting *all* gold papers near the top.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(ranked: Sequence[int], gold: Iterable[int], k: int) -> float:
    gold = set(gold)
    if not gold:
        return 0.0
    return len(gold & set(ranked[:k])) / len(gold)


def reciprocal_rank(ranked: Sequence[int], gold: Iterable[int], k: int | None = None) -> float:
    gold = set(gold)
    for i, d in enumerate(ranked[:k] if k else ranked, start=1):
        if d in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[int], gold: Iterable[int], k: int) -> float:
    gold = set(gold)
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg


def all_metrics(ranked: Sequence[int], gold: Iterable[int]) -> dict[str, float]:
    gold = list(gold)
    return {
        "R@5": recall_at_k(ranked, gold, 5),
        "R@20": recall_at_k(ranked, gold, 20),
        "R@100": recall_at_k(ranked, gold, 100),
        "MRR": reciprocal_rank(ranked, gold),
        "nDCG@10": ndcg_at_k(ranked, gold, 10),
    }
