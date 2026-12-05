# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Claude integration: query rewriting before retrieval, and the prior-work
report after retrieval.

Every call goes through ``ClaudeClient``, which adds an on-disk cache (identical
prompts are never paid for twice, which also makes experiments reproducible),
retries with exponential backoff, and a timeout.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

from . import config

log = logging.getLogger(__name__)

REWRITE_MODEL = os.environ.get("PRIORART_REWRITE_MODEL", "claude-haiku-5-5")
REPORT_MODEL = os.environ.get("PRIORART_REPORT_MODEL", "claude-sonnet-5-5")


# --------------------------------------------------------------------------- #
# Client with cache + retries
# --------------------------------------------------------------------------- #
class ClaudeClient:
    def __init__(self, cache_path=config.CACHE_DIR / "llm_cache.sqlite", max_retries: int = 4,
                 timeout: float = 60.0):
        self._cache_path = str(cache_path)
        self._lock = threading.Lock()
        with sqlite3.connect(self._cache_path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self.max_retries = max_retries
        self.timeout = timeout
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set (see SETUP.md).")
            self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=0)
        return self._client

    @staticmethod
    def request_kwargs(system: str, user: str, model: str, max_tokens: int) -> dict:
        return {"model": model, "max_tokens": max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}

    def _get(self, key: str) -> str | None:
        with self._lock, sqlite3.connect(self._cache_path) as db:
            row = db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _put(self, key: str, value: str) -> None:
        with self._lock, sqlite3.connect(self._cache_path) as db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))

    def complete(self, system: str, user: str, model: str, max_tokens: int = 800) -> str:
        # Note: anthropic SDK 2.x removed sampling parameters such as `temperature`
        # from messages.create, so we pass only the arguments it accepts.
        key = hashlib.sha256(json.dumps([model, system, user, max_tokens]).encode()).hexdigest()
        if (hit := self._get(key)) is not None:
            return hit
        import anthropic

        for attempt in range(self.max_retries + 1):
            try:
                msg = self.client.messages.create(**self.request_kwargs(system, user, model, max_tokens))
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                self._put(key, text)
                return text
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.APITimeoutError, anthropic.InternalServerError) as e:
                if attempt == self.max_retries:
                    raise
                wait = 2 ** attempt
                log.warning("Claude call failed (%s); retrying in %ss", type(e).__name__, wait)
                time.sleep(wait)
        raise RuntimeError("unreachable")


_CLIENT: ClaudeClient | None = None


def available() -> bool:
    """True if Claude can be called (a key is configured)."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


NO_KEY_MSG = "set ANTHROPIC_API_KEY to enable it"


def client() -> ClaudeClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = ClaudeClient()
    return _CLIENT


# --------------------------------------------------------------------------- #
# Query rewriting (three prompt designs, compared in docs/results)
# --------------------------------------------------------------------------- #
REWRITE_SYSTEM = (
    "You help researchers search a database of machine learning and NLP paper abstracts. "
    "You never mention that you are an AI and you output only what is asked."
)

REWRITE_PROMPTS: dict[str, str] = {
    # P1: keyword expansion. Cheap; targets the vocabulary mismatch between a
    # student's phrasing and paper jargon.
    "keywords": (
        "Research idea or question:\n{query}\n\n"
        "List 10-20 search terms a paper on this would use: the task name, method names, "
        "model families, datasets, and common synonyms or acronyms. "
        "Output one comma-separated line, nothing else."
    ),
    # P2: HyDE (Gao et al., 2023). Write the abstract of a paper that would
    # answer the question; abstracts are what we index, so this moves the query
    # into document space.
    "hyde": (
        "Research idea or question:\n{query}\n\n"
        "Write the abstract (120-180 words) of a published paper that directly addresses this. "
        "Use the technical vocabulary such a paper would use. Output only the abstract."
    ),
    # P3: HyDE with explicit reasoning first (chain of thought), then the
    # abstract. Reasoning is stripped before retrieval.
    "hyde_cot": (
        "Research idea or question:\n{query}\n\n"
        "First, think briefly inside <analysis> tags: what is the task, what kind of method or "
        "resource is being asked for, what setting or constraint is specific, and what terms "
        "would papers in this area use (including older or alternative names)?\n"
        "Then write the abstract (120-180 words) of a published paper that directly addresses "
        "the idea inside <abstract> tags, using that vocabulary."
    ),
}


def _extract_abstract(text: str) -> str:
    m = re.search(r"<abstract>(.*?)(?:</abstract>|$)", text, flags=re.S)
    return (m.group(1) if m else re.sub(r"<analysis>.*?</analysis>", "", text, flags=re.S)).strip()


@dataclass
class QueryRewriter:
    prompt_id: str = "hyde"
    keep_original: bool = True  # query2doc-style: original + expansion
    model: str = REWRITE_MODEL
    workers: int = 8

    def __post_init__(self):
        if self.prompt_id not in REWRITE_PROMPTS:
            raise ValueError(f"Unknown prompt {self.prompt_id!r}; options: {list(REWRITE_PROMPTS)}")

    def expansion(self, query: str) -> str:
        out = client().complete(REWRITE_SYSTEM, REWRITE_PROMPTS[self.prompt_id].format(query=query),
                                model=self.model, max_tokens=600)
        return _extract_abstract(out) if self.prompt_id == "hyde_cot" else out.strip()

    def rewrite(self, query: str) -> str:
        exp = self.expansion(query)
        return f"{query}\n{exp}" if self.keep_original else exp

    def rewrite_many(self, queries: Sequence[str]) -> list[str]:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self.rewrite, queries))


# --------------------------------------------------------------------------- #
# Listwise LLM reranking (RankGPT-style, as in the LitSearch paper)
# --------------------------------------------------------------------------- #
RERANK_SYSTEM = ("You rank research papers by how well they match a literature search request. "
                 "Output only a JSON list of paper numbers.")
RERANK_USER = """Search request:
\"\"\"{query}\"\"\"

Papers:
{papers}

Rank ALL {n} papers from most to least relevant to the request. A paper is most relevant if it is
exactly what the request describes. Output a JSON list of the {n} numbers, e.g. [3, 1, 2, ...]."""


@dataclass
class LLMReranker:
    """Re-orders the top ``depth`` candidates with one Claude call per query."""

    text: dict  # corpusid -> (title, abstract)
    depth: int = 20
    model: str = REWRITE_MODEL
    abstract_words: int = 90
    workers: int = 8

    @property
    def name(self) -> str:
        return f"llmrerank({self.model},top{self.depth})"

    def order(self, query: str, docs: list, text: dict | None = None) -> list:
        text = text if text is not None else self.text
        lines = []
        for i, d in enumerate(docs, start=1):
            title, abstract = text[d]
            lines.append(f"[{i}] {title}\n{' '.join(abstract.split()[:self.abstract_words])}")
        out = client().complete(RERANK_SYSTEM, RERANK_USER.format(query=query, papers="\n\n".join(lines), n=len(docs)),
                                model=self.model, max_tokens=300)
        try:
            ranks = [int(x) for x in json.loads(re.search(r"\[.*?\]", out, flags=re.S).group(0))]
        except (AttributeError, ValueError, json.JSONDecodeError):
            log.warning("unparseable LLM ranking; keeping first-stage order")
            return docs
        seen, ordered = set(), []
        for r in ranks:  # ignore out-of-range / duplicate numbers (hallucination guard)
            if 1 <= r <= len(docs) and r not in seen:
                seen.add(r)
                ordered.append(docs[r - 1])
        return ordered + [d for i, d in enumerate(docs, start=1) if i not in seen]

    def rerank(self, query: str, hits: list[tuple[int, float]]) -> list[tuple[int, float]]:
        head, tail = [d for d, _ in hits[: self.depth]], hits[self.depth:]
        ordered = self.order(query, head)
        n = len(ordered)
        return [(d, float(n - i)) for i, d in enumerate(ordered)] + [(d, -1.0 - i) for i, (d, _) in enumerate(tail)]


# --------------------------------------------------------------------------- #
# Prior-work report
# --------------------------------------------------------------------------- #
REPORT_SYSTEM = """You are a careful research advisor. A student describes a project idea; you
are given candidate papers retrieved from a literature database. Judge ONLY from the titles and
abstracts provided. Never invent papers, results, or details that are not in the abstracts. If the
candidates do not cover the idea, say so plainly; that is a useful answer.

Return JSON only, with this schema:
{
  "verdict": "already_done" | "closely_related_work_exists" | "partially_explored" | "appears_novel",
  "verdict_explanation": "2-3 sentences: why, citing papers as [1], [2]...",
  "papers": [
    {"id": <int, the bracket number>,
     "overlap": "same_idea" | "high" | "partial" | "low",
     "what_overlaps": "one sentence",
     "how_they_did_it": "method / data / evaluation in one or two sentences, from the abstract",
     "difference_from_idea": "one sentence"}
  ],
  "gaps_and_suggestions": ["1-3 concrete ways the student's project could differ or build on this work"]
}
Include in "papers" only candidates with overlap above "low", most similar first (at most 8)."""

REPORT_USER = """Student's project idea:
\"\"\"{idea}\"\"\"

Candidate papers:
{papers}"""


VERDICTS = ["already_done", "closely_related_work_exists", "partially_explored", "appears_novel"]


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("No JSON object in model output")
    return json.loads(m.group(0))


def prior_work_report(idea: str, papers: list[dict], model: str = REPORT_MODEL,
                      max_abstract_words: int = 160) -> dict:
    """``papers``: list of dicts with title, abstract (and anything else, passed through)."""
    lines = []
    for i, p in enumerate(papers, start=1):
        abstract = " ".join(p["abstract"].split()[:max_abstract_words])
        lines.append(f"[{i}] {p['title']}\n{abstract}")
    text = client().complete(REPORT_SYSTEM, REPORT_USER.format(idea=idea, papers="\n\n".join(lines)),
                             model=model, max_tokens=2000)
    try:
        report = _parse_json(text)
    except (ValueError, json.JSONDecodeError):
        log.warning("Report was not valid JSON; returning raw text")
        return {"verdict": "unknown", "verdict_explanation": text, "papers": [], "gaps_and_suggestions": []}

    # Validate: drop any paper id that was not in the candidate list (hallucination guard).
    valid = []
    for item in report.get("papers", []):
        try:
            idx = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= len(papers):
            valid.append({**item, "paper": papers[idx - 1]})
    report["papers"] = valid
    if report.get("verdict") not in VERDICTS:
        report["verdict"] = "unknown"
    return report
