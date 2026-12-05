# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Retrievers: BM25 (lexical), dense bi-encoder (semantic), hybrid fusion, and a
cross-encoder reranker. Each retriever exposes ``search(queries, k)`` and
returns, per query, a list of ``(corpusid, score)`` sorted by score.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from . import config
from .data import doc_text

log = logging.getLogger(__name__)

Hits = list[tuple[int, float]]


class Retriever(Protocol):
    name: str

    def search(self, queries: Sequence[str], k: int = 100) -> list[Hits]: ...


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25Retriever:
    """Okapi BM25 over title + abstract, English stop words + Snowball stemming.

    Uses ``bm25s`` (sparse-matrix BM25) because ``rank_bm25`` takes minutes per
    query batch on 64k documents.
    """

    def __init__(self, corpus: pd.DataFrame, k1: float = 0.9, b: float = 0.4, method: str = "lucene",
                 stem: bool = True, stopwords: bool = True):
        import bm25s
        import Stemmer

        self.name = f"bm25(k1={k1},b={b}{'' if stem else ',nostem'}{'' if stopwords else ',nostop'})"
        self.ids = corpus["corpusid"].to_numpy()
        self._stemmer = Stemmer.Stemmer("english") if stem else None
        self._stop = "en" if stopwords else None
        texts = [doc_text(t, a) for t, a in zip(corpus["title"], corpus["abstract"])]
        tokens = bm25s.tokenize(texts, stopwords=self._stop, stemmer=self._stemmer, show_progress=False)
        self._model = bm25s.BM25(k1=k1, b=b, method=method)
        self._model.index(tokens, show_progress=False)

    def search(self, queries: Sequence[str], k: int = 100) -> list[Hits]:
        import bm25s

        tok = bm25s.tokenize(list(queries), stopwords=self._stop, stemmer=self._stemmer, show_progress=False)
        docs, scores = self._model.retrieve(tok, k=k, show_progress=False, n_threads=1)
        return [
            [(int(self.ids[d]), float(s)) for d, s in zip(drow, srow)]
            for drow, srow in zip(docs, scores)
        ]


# --------------------------------------------------------------------------- #
# Dense
# --------------------------------------------------------------------------- #
def _load_st(model_name_or_path: str, device: str | None = None):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name_or_path, device=device)
    model.max_seq_length = min(model.max_seq_length or 512, 256)
    return model


@dataclass
class EmbeddingSpec:
    """A bi-encoder plus the prefixes it expects for queries and documents."""

    key: str
    model: str
    query_prefix: str = ""
    doc_prefix: str = ""

    @classmethod
    def from_key(cls, key: str) -> "EmbeddingSpec":
        if key in config.EMBEDDING_MODELS:
            m = config.EMBEDDING_MODELS[key]
            return cls(key, m["hf"], m["query"], m["doc"])
        # A local fine-tuned checkpoint: prefixes are stored next to it.
        path = Path(key)
        if not path.is_absolute() and not path.exists() and (config.ROOT / path).exists():
            path = config.ROOT / path
        meta = path / "priorart_prefixes.json"
        prefixes = json.loads(meta.read_text()) if meta.exists() else {}
        return cls(path.name, str(path), prefixes.get("query", ""), prefixes.get("doc", ""))


def index_path(spec_key: str, corpus_tag: str = "clean") -> Path:
    return config.INDEX_DIR / f"{spec_key}__{corpus_tag}.npy"


def build_dense_index(
    spec: EmbeddingSpec,
    corpus: pd.DataFrame,
    corpus_tag: str = "clean",
    batch_size: int = 64,
    device: str | None = None,
) -> Path:
    """Encode every paper once and save L2-normalised float16 embeddings."""
    model = _load_st(spec.model, device)
    texts = [spec.doc_prefix + doc_text(t, a) for t, a in zip(corpus["title"], corpus["abstract"])]
    t0 = time.time()
    emb = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True,
        convert_to_numpy=True,
    )
    out = index_path(spec.key, corpus_tag)
    np.save(out, emb.astype(np.float16))
    np.save(out.with_suffix(".ids.npy"), corpus["corpusid"].to_numpy())
    np.save(out.with_suffix(".hash.npy"), _text_hashes(texts))
    meta = {"model": spec.model, "n": len(texts), "dim": int(emb.shape[1]),
            "seconds": round(time.time() - t0, 1), "device": str(model.device)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log.info("Built %s in %.0fs", out.name, meta["seconds"])
    return out


def _text_hashes(texts: Sequence[str]) -> np.ndarray:
    import hashlib

    return np.array([hashlib.md5(t.encode()).hexdigest()[:16] for t in texts])


def update_dense_index(spec: EmbeddingSpec, corpus: pd.DataFrame, corpus_tag: str = "clean",
                       batch_size: int = 64, device: str | None = None) -> int:
    """Re-encode only papers whose text changed since the index was built
    (e.g. after a cleaning fix). Returns the number of re-encoded papers."""
    out = index_path(spec.key, corpus_tag)
    ids = np.load(out.with_suffix(".ids.npy"))
    if not np.array_equal(ids, corpus["corpusid"].to_numpy()):
        raise ValueError("Corpus ids/order changed; rebuild the index instead.")
    texts = [spec.doc_prefix + doc_text(t, a) for t, a in zip(corpus["title"], corpus["abstract"])]
    new_h = _text_hashes(texts)
    old_h = np.load(out.with_suffix(".hash.npy"))
    changed = np.flatnonzero(new_h != old_h)
    if len(changed):
        emb = np.load(out)
        model = _load_st(spec.model, device)
        emb[changed] = model.encode([texts[i] for i in changed], batch_size=batch_size,
                                    normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
        np.save(out, emb)
        np.save(out.with_suffix(".hash.npy"), new_h)
    log.info("Updated %s: re-encoded %d papers", out.name, len(changed))
    return int(len(changed))


class DenseRetriever:
    """Exact inner-product search (FAISS ``IndexFlatIP``) over cosine-normalised
    embeddings. 64k x 384 fits comfortably in memory; exact search takes ~10 ms
    per query, so an approximate index is not worth its recall loss here."""

    def __init__(self, spec: EmbeddingSpec, corpus_tag: str = "clean", device: str | None = None):
        import faiss

        self.spec = spec
        self.name = f"dense({spec.key})"
        path = index_path(spec.key, corpus_tag)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/build_index.py --model {spec.key}")
        emb = np.load(path).astype(np.float32)
        self.ids = np.load(path.with_suffix(".ids.npy"))
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.model = _load_st(spec.model, device)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            [self.spec.query_prefix + q for q in queries], batch_size=32,
            normalize_embeddings=True, convert_to_numpy=True,
        ).astype(np.float32)

    def search(self, queries: Sequence[str], k: int = 100) -> list[Hits]:
        scores, idx = self.index.search(self.encode_queries(queries), k)
        return [
            [(int(self.ids[i]), float(s)) for i, s in zip(irow, srow) if i >= 0]
            for irow, srow in zip(idx, scores)
        ]


# --------------------------------------------------------------------------- #
# Hybrid fusion
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(runs: Sequence[Hits], weights: Sequence[float] | None = None,
                           k_rrf: int = 60, top: int = 100) -> Hits:
    """RRF (Cormack et al., 2009): score(d) = sum_i w_i / (k + rank_i(d)).

    Rank-based, so it needs no score calibration between BM25 (unbounded) and
    cosine similarity (in [-1, 1]).
    """
    weights = weights or [1.0] * len(runs)
    fused: dict[int, float] = {}
    for run, w in zip(runs, weights):
        for rank, (doc, _) in enumerate(run, start=1):
            fused[doc] = fused.get(doc, 0.0) + w / (k_rrf + rank)
    return sorted(fused.items(), key=lambda x: -x[1])[:top]


@dataclass
class HybridRetriever:
    retrievers: list
    weights: list[float] | None = None
    k_rrf: int = 60
    depth: int = 100
    name: str = field(init=False)

    def __post_init__(self):
        self.name = "hybrid(" + "+".join(r.name for r in self.retrievers) + ")"

    def search(self, queries: Sequence[str], k: int = 100) -> list[Hits]:
        runs = [r.search(queries, k=max(k, self.depth)) for r in self.retrievers]
        return [
            reciprocal_rank_fusion([run[i] for run in runs], self.weights, self.k_rrf, top=k)
            for i in range(len(queries))
        ]


# --------------------------------------------------------------------------- #
# Cross-encoder reranker
# --------------------------------------------------------------------------- #
class CrossEncoderReranker:
    """Re-scores (query, paper) pairs jointly with full cross-attention.

    A bi-encoder compresses each paper into one vector before seeing the query;
    a cross-encoder reads both together, so it can match specific details
    (datasets, constraints) at ~100x the cost. We therefore only apply it to the
    top ``depth`` candidates of the first-stage retriever.
    """

    def __init__(self, corpus: pd.DataFrame, model: str = config.DEFAULT_RERANKER,
                 depth: int = 50, device: str | None = None, fuse_weight: float | None = None):
        """``fuse_weight``: if set, the final order is RRF of the first-stage
        ranking (weight 1) and the cross-encoder ranking (weight ``fuse_weight``)
        instead of the cross-encoder ranking alone. Useful when the reranker
        was trained on a different domain and is individually noisy."""
        from sentence_transformers import CrossEncoder

        fuse = f",fuse{fuse_weight}" if fuse_weight is not None else ""
        self.name = f"rerank({model.split('/')[-1]},top{depth}{fuse})"
        self.depth = depth
        self.fuse_weight = fuse_weight
        self.model = CrossEncoder(model, device=device, max_length=384)
        self.text = dict(zip(corpus["corpusid"],
                             (doc_text(t, a) for t, a in zip(corpus["title"], corpus["abstract"]))))
        self._model_name = model

    # Shared across instances (keyed by model) so experiments that compare
    # depths / fusion weights / first stages never score the same pair twice.
    _SCORE_CACHE: dict[tuple[str, str, int], float] = {}

    def scores(self, query: str, docs: list[int]) -> list[float]:
        c, m = self._SCORE_CACHE, self._model_name
        todo = [d for d in docs if (m, query, d) not in c]
        if todo:
            s = self.model.predict([(query, self.text[d]) for d in todo], batch_size=32,
                                   show_progress_bar=False)
            c.update({(m, query, d): float(v) for d, v in zip(todo, s)})
        return [c[(m, query, d)] for d in docs]

    def rerank(self, query: str, hits: Hits) -> Hits:
        head, tail = hits[: self.depth], hits[self.depth:]
        if not head:
            return hits
        scores = self.scores(query, [d for d, _ in head])
        reranked = sorted(zip((d for d, _ in head), scores), key=lambda x: -x[1])
        if self.fuse_weight is not None:
            reranked = reciprocal_rank_fusion([head, reranked], [1.0, self.fuse_weight], top=len(head))
        # Keep tail below the reranked head so recall@k for k > depth is unchanged.
        floor = min(s for _, s in reranked) - 1.0
        return reranked + [(d, floor - i) for i, (d, _) in enumerate(tail)]


@dataclass
class RerankedRetriever:
    first_stage: object
    reranker: object  # CrossEncoderReranker or llm.LLMReranker
    name: str = field(init=False)

    def __post_init__(self):
        self.name = f"{self.first_stage.name}>{self.reranker.name}"

    def search(self, queries: Sequence[str], k: int = 100) -> list[Hits]:
        first = self.first_stage.search(queries, k=max(k, self.reranker.depth))
        workers = getattr(self.reranker, "workers", 1)
        if workers > 1:  # LLM reranker: calls are I/O bound, run them concurrently
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as pool:
                out = list(pool.map(lambda qh: self.reranker.rerank(*qh), zip(queries, first)))
            return [h[:k] for h in out]
        return [self.reranker.rerank(q, h)[:k] for q, h in zip(queries, first)]
