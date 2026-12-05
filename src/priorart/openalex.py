# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Live search of OpenAlex for papers newer than the LitSearch snapshot.

The local index (64k papers, mostly ACL Anthology + ICLR up to 2024) cannot
know about recent work, and for a "has this been done?" tool recency matters.
At query time we optionally pull recent works from OpenAlex and let the
cross-encoder rank them together with the local candidates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import urllib.parse
import urllib.request

from . import config

log = logging.getLogger(__name__)

API = "https://api.openalex.org/works"
_lock = threading.Lock()
_last_call = [0.0]
MIN_INTERVAL_S = 0.2  # stay well under OpenAlex's rate limit


def _abstract(inv: dict | None) -> str:
    """OpenAlex stores abstracts as an inverted index {word: [positions]}."""
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def _cache_db():
    db = sqlite3.connect(str(config.CACHE_DIR / "openalex_cache.sqlite"))
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, ts REAL, value TEXT)")
    return db


def search(query: str, n: int = 25, since: str = "2024-01-01", timeout: float = 8.0,
           cache_ttl_s: float = 7 * 24 * 3600) -> list[dict]:
    params = {
        "search": " ".join(query.split()[:60]),
        "per-page": str(n),
        "filter": f"from_publication_date:{since},type:article|preprint",
        "select": "id,title,publication_year,doi,cited_by_count,abstract_inverted_index,primary_location",
    }
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    if os.environ.get("OPENALEX_MAILTO"):
        params["mailto"] = os.environ["OPENALEX_MAILTO"]
    url = f"{API}?{urllib.parse.urlencode(params)}"
    key = hashlib.sha256(json.dumps([params["search"], n, since]).encode()).hexdigest()

    with _lock, _cache_db() as db:
        row = db.execute("SELECT ts, value FROM cache WHERE key=?", (key,)).fetchone()
    if row and time.time() - row[0] < cache_ttl_s:
        return json.loads(row[1])

    with _lock:  # simple client-side rate limit
        wait = MIN_INTERVAL_S - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "PriorArt (course project)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.load(r)

    works = []
    for w in payload.get("results", []):
        abstract = _abstract(w.get("abstract_inverted_index"))
        if not w.get("title") or len(abstract.split()) < 30:
            continue
        loc = (w.get("primary_location") or {}).get("landing_page_url")
        works.append({
            "id": w["id"], "title": w["title"], "abstract": abstract,
            "year": w.get("publication_year"), "url": w.get("doi") or loc or w["id"],
            "cited_by": w.get("cited_by_count", 0), "source": "openalex",
        })
    with _lock, _cache_db() as db:
        db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, time.time(), json.dumps(works)))
    return works
