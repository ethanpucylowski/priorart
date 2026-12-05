# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""The end-to-end PriorArt service used by the web app.

    idea ──► [Claude query rewrite] ──► BM25 ─┐
                                      dense ──┼─► RRF fusion ─► cross-encoder rerank ─► top k
                       [OpenAlex live search] ┘                                          │
                                                                    [Claude prior-work report]

Production concerns handled here (not in the UI): input validation, per-client
rate limiting, result caching, per-stage latency measurement, structured
request logging, and graceful degradation (if Claude or OpenAlex fails, the
user still gets retrieval results plus a warning).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from . import config, llm, openalex
from .data import doc_text, load_corpus
from .retrieval import (BM25Retriever, CrossEncoderReranker, DenseRetriever, EmbeddingSpec,
                        reciprocal_rank_fusion)

log = logging.getLogger("priorart.service")

MIN_IDEA_CHARS, MAX_IDEA_CHARS = 20, 2000


class InputError(ValueError):
    pass


class RateLimitError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Small production utilities
# --------------------------------------------------------------------------- #
class SlidingWindowRateLimiter:
    """At most ``limit`` requests per ``window_s`` per client key."""

    def __init__(self, limit: int = 10, window_s: float = 60.0):
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                retry = int(self.window_s - (now - q[0])) + 1
                raise RateLimitError(f"Too many requests; try again in {retry}s.")
            q.append(now)


class LRUCache:
    def __init__(self, maxsize: int = 256):
        self.maxsize = maxsize
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
            self.misses += 1
            return None

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)


class RequestLogger:
    """One JSON line per request: options, per-stage latency, outcome. Ideas
    are stored as a hash plus length, not verbatim, since users may type
    unpublished ideas."""

    def __init__(self, path: Path = config.ROOT / "logs" / "requests.jsonl"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
@dataclass
class SearchOptions:
    k: int = 10
    rewrite: bool = True
    rewrite_prompt: str = "hyde"
    live: bool = True
    rerank: bool = True
    llm_rerank: bool = False
    llm_rerank_depth: int = 20
    first_stage_depth: int = 100
    rerank_depth: int = config.DEFAULT_RERANK_DEPTH

    def key(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)


@dataclass
class SearchResult:
    papers: list[dict]
    timings_ms: dict[str, float]
    rewritten_query: str | None = None
    warnings: list[str] = field(default_factory=list)
    best_match_score: float | None = None  # raw cross-encoder score of the closest paper


class PriorArtService:
    def __init__(self, embedder: str | None = None, reranker: str = config.DEFAULT_RERANKER,
                 device: str | None = None):
        embedder = embedder or os.environ.get("PRIORART_EMBEDDER", config.DEFAULT_EMBEDDER)
        t0 = time.time()
        self.corpus = load_corpus()
        self.meta = {
            int(i): {"corpusid": int(i), "title": t or (" ".join(a.split()[:12]) + " …"), "abstract": a,
                     "url": f"https://api.semanticscholar.org/CorpusID:{int(i)}", "source": "local"}
            for i, t, a in zip(self.corpus["corpusid"], self.corpus["title"], self.corpus["abstract"])
        }
        self.bm25 = BM25Retriever(self.corpus)
        self.dense = DenseRetriever(EmbeddingSpec.from_key(embedder), device=device)
        self.reranker = CrossEncoderReranker(self.corpus, model=reranker, device=device)
        self.rewriter = {pid: llm.QueryRewriter(pid) for pid in llm.REWRITE_PROMPTS}
        self.llm_reranker = llm.LLMReranker(text={})
        self.cache = LRUCache()
        self.limiter = SlidingWindowRateLimiter(
            limit=int(os.environ.get("PRIORART_RATE_LIMIT", 10)), window_s=60)
        self.logger = RequestLogger()
        log.info("Service ready in %.1fs (embedder=%s)", time.time() - t0, embedder)

    # -- validation --------------------------------------------------------- #
    @staticmethod
    def validate(idea: str) -> str:
        idea = " ".join((idea or "").split())
        if len(idea) < MIN_IDEA_CHARS:
            raise InputError(f"Please describe your idea in at least {MIN_IDEA_CHARS} characters.")
        if len(idea) > MAX_IDEA_CHARS:
            raise InputError(f"Please keep the idea under {MAX_IDEA_CHARS} characters.")
        return idea

    # -- search ------------------------------------------------------------- #
    def search(self, idea: str, opts: SearchOptions | None = None, client_key: str = "anon") -> SearchResult:
        opts = opts or SearchOptions()
        idea = self.validate(idea)
        self.limiter.check(client_key)
        cache_key = hashlib.sha256((idea.lower() + opts.key()).encode()).hexdigest()
        if (cached := self.cache.get(cache_key)) is not None:
            self._log(idea, opts, cached, cache_hit=True)
            return cached

        timings, warnings = {}, []
        query, rewritten = idea, None

        if opts.rewrite and not llm.available():
            warnings.append(f"Query expansion is off ({llm.NO_KEY_MSG}); searched with your text as written.")
        elif opts.rewrite:
            t = time.perf_counter()
            try:
                rewritten = self.rewriter[opts.rewrite_prompt].expansion(idea)
                query = f"{idea}\n{rewritten}"
            except Exception as e:  # degrade gracefully: search with the raw idea
                warnings.append(f"Query rewriting unavailable ({type(e).__name__}); searched with your text as written.")
                log.warning("rewrite failed: %r", e)
            timings["rewrite"] = 1000 * (time.perf_counter() - t)

        t = time.perf_counter()
        bm = self.bm25.search([query], k=opts.first_stage_depth)[0]
        timings["bm25"] = 1000 * (time.perf_counter() - t)
        t = time.perf_counter()
        de = self.dense.search([query], k=opts.first_stage_depth)[0]
        timings["dense"] = 1000 * (time.perf_counter() - t)
        fused = reciprocal_rank_fusion([bm, de], k_rrf=config.HYBRID_K_RRF, top=opts.first_stage_depth)
        local = [dict(self.meta[d], key=d) for d, _ in fused[: opts.rerank_depth]]

        fresh, best_match = [], None
        if opts.live:
            t = time.perf_counter()
            try:
                seen = {c["title"].lower() for c in local}
                fresh = [dict(w, key=w["id"]) for w in openalex.search(idea, n=25)
                         if w["title"].lower() not in seen]
            except Exception as e:
                warnings.append("Live search for recent papers is unavailable right now; showing indexed papers only.")
                log.warning("openalex failed: %r", e)
            timings["openalex"] = 1000 * (time.perf_counter() - t)

        pool = {c["key"]: c for c in local + fresh}
        # First-stage evidence: the local hybrid ranking and OpenAlex's own ranking.
        runs = [[(c["key"], 0.0) for c in local], [(c["key"], 0.0) for c in fresh]]
        weights = [1.0, 1.0]
        if opts.rerank:
            t = time.perf_counter()
            items = list(pool.values())
            scores = self.reranker.model.predict(
                [(query, doc_text(c["title"], c["abstract"])) for c in items],
                batch_size=32, show_progress_bar=False)
            runs.append(sorted(((c["key"], float(s)) for c, s in zip(items, scores)), key=lambda x: -x[1]))
            best_match = runs[-1][0][1] if runs[-1] else None
            if best_match is not None and best_match < config.LOW_MATCH_SCORE:
                warnings.append("None of the papers PriorArt searched is a close match. Your idea may be outside "
                                "its coverage (mostly ML/NLP papers), or genuinely new. Treat the list below "
                                "with caution.")
            fuse = config.DEFAULT_FUSE_WEIGHT
            if fuse is None:  # trust the cross-encoder alone
                runs, weights = runs[-1:], [1.0]
            else:
                weights.append(fuse)
            timings["rerank"] = 1000 * (time.perf_counter() - t)
        ranked = reciprocal_rank_fusion([r for r in runs if r], [w for r, w in zip(runs, weights) if r],
                                        top=len(pool))
        papers = [dict(pool[key], score=round(s, 4)) for key, s in ranked]

        if opts.llm_rerank and not llm.available():
            warnings.append(f"Claude reranking is off ({llm.NO_KEY_MSG}).")
        elif opts.llm_rerank:
            t = time.perf_counter()
            try:
                head = papers[: opts.llm_rerank_depth]
                order = self.llm_reranker.order(
                    idea, list(range(len(head))), text={i: (p["title"], p["abstract"]) for i, p in enumerate(head)})
                papers = [head[i] for i in order] + papers[opts.llm_rerank_depth:]
            except Exception as e:
                warnings.append(f"Claude reranking unavailable ({type(e).__name__}); showing the model ranking.")
                log.warning("llm rerank failed: %r", e)
            timings["llm_rerank"] = 1000 * (time.perf_counter() - t)
        papers = papers[: opts.k]

        timings["total"] = sum(timings.values())
        result = SearchResult(papers=papers, timings_ms={k: round(v, 1) for k, v in timings.items()},
                              rewritten_query=rewritten, warnings=warnings, best_match_score=best_match)
        self.cache.put(cache_key, result)
        self._log(idea, opts, result, cache_hit=False)
        return result

    # -- report ------------------------------------------------------------- #
    def report(self, idea: str, papers: list[dict], n: int = 8) -> tuple[dict, float]:
        if not llm.available():
            raise RuntimeError(f"The written analysis is off ({llm.NO_KEY_MSG}).")
        t = time.perf_counter()
        rep = llm.prior_work_report(self.validate(idea), papers[:n])
        return rep, round(1000 * (time.perf_counter() - t), 1)

    def _log(self, idea: str, opts: SearchOptions, res: SearchResult, cache_hit: bool) -> None:
        self.logger.write({
            "ts": time.time(), "idea_sha": hashlib.sha256(idea.encode()).hexdigest()[:12],
            "idea_len": len(idea), "opts": opts.__dict__, "cache_hit": cache_hit,
            "timings_ms": res.timings_ms, "n_results": len(res.papers), "warnings": res.warnings,
        })
