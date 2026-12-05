# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Build a retrieval system from a short spec string, so scripts, experiments
and the app all construct systems the same way.

Spec grammar (stages joined by '+', optional '>rerank'):
    bm25
    dense:bge-small
    bm25+dense:bge-small                 (hybrid via RRF)
    bm25+dense:bge-small>rerank          (hybrid, then cross-encoder top 50, fused with first stage)
    bm25+dense:bge-small>rerank:50:none  (cross-encoder ranking alone, no fusion)
    dense:models/checkpoints/ft/best>rerank:20:1.0:BAAI/bge-reranker-base
    bm25+dense:bge-small>llmrerank:20    (Claude listwise reranking of the top 20)
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config
from .retrieval import (BM25Retriever, CrossEncoderReranker, DenseRetriever, EmbeddingSpec,
                        HybridRetriever, RerankedRetriever)


@lru_cache(maxsize=2)
def _corpus(tag: str) -> pd.DataFrame:
    path = config.CORPUS_PATH if tag == "clean" else config.PROCESSED_DIR / "corpus_raw.parquet"
    return pd.read_parquet(path)


@lru_cache(maxsize=4)
def _bm25(tag: str, k1: float, b: float) -> BM25Retriever:
    return BM25Retriever(_corpus(tag), k1=k1, b=b)


@lru_cache(maxsize=4)
def _dense(key: str, tag: str) -> DenseRetriever:
    return DenseRetriever(EmbeddingSpec.from_key(key), corpus_tag=tag)


def build(spec: str, corpus_tag: str = "clean", bm25_k1: float = 0.9, bm25_b: float = 0.4,
          weights: list[float] | None = None, k_rrf: int = config.HYBRID_K_RRF):
    first, _, rr = spec.partition(">")
    stages = []
    for part in first.split("+"):
        if part == "bm25":
            stages.append(_bm25(corpus_tag, bm25_k1, bm25_b))
        elif part.startswith("dense:"):
            stages.append(_dense(part.split(":", 1)[1], corpus_tag))
        else:
            raise ValueError(f"Unknown stage {part!r}")
    system = stages[0] if len(stages) == 1 else HybridRetriever(stages, weights=weights, k_rrf=k_rrf)
    if rr.startswith("llmrerank"):
        from .llm import LLMReranker
        depth = int(rr.split(":")[1]) if ":" in rr else 20
        c = _corpus(corpus_tag)
        text = dict(zip(c["corpusid"], zip(c["title"], c["abstract"])))
        system = RerankedRetriever(system, LLMReranker(text, depth=depth))
    elif rr:
        # rerank | rerank:<depth> | rerank:<depth>:<fuse_weight> | rerank:<depth>:<fuse>:<model>
        parts = rr.split(":") + ["", "", ""]
        depth = int(parts[1]) if parts[1] else config.DEFAULT_RERANK_DEPTH
        if parts[2] == "none":  # cross-encoder ranking alone
            fuse = None
        else:
            fuse = float(parts[2]) if parts[2] else config.DEFAULT_FUSE_WEIGHT
        model = ":".join(p for p in parts[3:] if p) or config.DEFAULT_RERANKER
        system = RerankedRetriever(system, _reranker(corpus_tag, model, depth, fuse))
    return system


@lru_cache(maxsize=4)
def _reranker(tag: str, model: str, depth: int, fuse: float | None) -> CrossEncoderReranker:
    return CrossEncoderReranker(_corpus(tag), model=model, depth=depth, fuse_weight=fuse)
