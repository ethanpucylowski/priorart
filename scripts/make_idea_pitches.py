# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Build the "idea pitch" evaluation set with Claude.

LitSearch queries are written by researchers who already know the paper. Our
users are students describing an idea *before* they know the literature. To
evaluate that case, we take held-out papers and ask Claude to rewrite each one
as a plain-language project pitch with the title words, method names and
dataset names removed. Ground truth per pitch:

* ``source_id``    the paper itself: "has this been done?" (known-item search)
* ``related_ids``  papers it cites (in our corpus): "how did others do it?"

Held-out means the paper never appears in the fine-tuning pairs (as anchor,
positive or negative) and is not a LitSearch gold paper.

Usage:  ANTHROPIC_API_KEY=... python scripts/make_idea_pitches.py --n 200
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config, data, llm  # noqa: E402

SYSTEM = "You turn paper abstracts into short project proposals written by a student. Output only the proposal."
PROMPT = """Here is a paper's title and abstract:

Title: {title}
Abstract: {abstract}

Write 2-4 sentences in the voice of a student pitching this as their own course-project idea,
before they have read any related work. Describe the goal and the rough approach in plain words.
Rules: do not reuse distinctive words from the title; do not name the proposed method, model,
system or dataset; do not mention results or numbers. Output only the pitch."""

STOP = set("a an the of for and in on to with via from by using is are we our".split())


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--model", default=llm.REWRITE_MODEL)
    a = p.parse_args()

    corpus = data.load_corpus()
    gold = {c for ids in data.load_queries("all")["corpusids"] for c in ids}
    used = set()
    for path in (config.TRAIN_PAIRS_PATH, config.VAL_PAIRS_PATH):
        df = pd.read_parquet(path, columns=["anchor_id", "pos_id", "neg_id"])
        used |= set(df["anchor_id"]) | set(df["pos_id"]) | set(df["neg_id"])
    ids = set(corpus["corpusid"])
    corpus["n_cites"] = corpus["citations"].map(lambda c: sum(1 for x in c if x in ids))
    pool = corpus[~corpus["corpusid"].isin(gold | used)
                  & (corpus["n_cites"] >= 3)
                  & (corpus["abstract"].str.split().str.len() >= 80)
                  & (corpus["title"].str.split().str.len() >= 4)]
    print(f"eligible held-out papers: {len(pool)}")
    sample = pool.sample(min(a.n, len(pool)), random_state=config.SEED)

    client = llm.client()
    rows = []
    for i, r in enumerate(sample.itertuples(), start=1):
        pitch = client.complete(SYSTEM, PROMPT.format(title=r.title, abstract=r.abstract),
                                model=a.model, max_tokens=300).strip()
        overlap = len(content_words(pitch) & content_words(r.title)) / max(len(content_words(r.title)), 1)
        rows.append({"qid": f"pitch{i:04d}", "query": pitch, "source_id": int(r.corpusid),
                     "related_ids": [int(x) for x in r.citations if x in ids],
                     "title": r.title, "title_overlap": round(overlap, 3)})
        print(f"  {i}/{len(sample)}", end="\r")
    out = pd.DataFrame(rows)
    out.to_parquet(config.PITCHES_PATH, index=False)
    print(f"\nwrote {len(out)} pitches -> {config.PITCHES_PATH}")
    print(f"mean title-word overlap: {out['title_overlap'].mean():.2f} "
          "(lower = harder, less lexical leakage)")


if __name__ == "__main__":
    main()
