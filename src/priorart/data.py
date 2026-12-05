# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Loading and cleaning the LitSearch corpus and queries.

The raw corpus (``corpus_clean`` from princeton-nlp/LitSearch) has real
quality problems that hurt retrieval:

* ~12% of papers have an empty abstract (text only exists in ``full_paper``)
* ~10.5% of papers have an empty title
* ~300 "abstracts" are actually multi-page dumps (up to 3,300 words)
* PDF-extraction artifacts: hyphenated line breaks, stray whitespace, unicode
  ligatures, running headers in titles ("Published as a conference paper at
  ICLR 2021 ..."), ALL-CAPS titles

``clean_corpus`` fixes these and records what it changed, so the impact can be
measured (see ``scripts/run_eval.py --raw-corpus``).
"""

from __future__ import annotations

import glob
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

MAX_ABSTRACT_WORDS = 300
FALLBACK_ABSTRACT_WORDS = 250

# Headers that usually end the abstract in extracted full text.
_SECTION_END = re.compile(
    r"\n\s*(?:\d+\.?\s*|I\.?\s+)?(?:INTRODUCTION|Introduction|Keywords|Index Terms|1\s+Introduction)\b"
)
_ABSTRACT_START = re.compile(r"\b(?:Abstract|ABSTRACT)\b[\s.:\-—]*")
_DATE_LINE = re.compile(r"^\s*\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}\s*$")
_EMAIL = re.compile(r"\S+@\S+")
_ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d+\s*\[[^\]]+\]\s*\d*\s*\w*\s*\d*")


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #
def normalize_text(text: str | None) -> str:
    """Unicode-normalise, undo PDF hyphenation, and collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)  # also expands ligatures (ﬁ -> fi)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # "lan-\nguage" -> "language"
    text = _ARXIV_STAMP.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


_VENUE_HEADER = re.compile(
    r"^(?:Published as a (?:conference|workshop) paper at ICLR \d{4}|Under review as a conference paper at ICLR \d{4}"
    r"|Workshop track - ICLR \d{4}"
    r"|(?:arXiv\s+)?preprint(?:[.,]|\s+and\b)\s*(?:under review[.,]?)?|arXiv\s+(?:submission|version)\b)\s*",
    flags=re.I)
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_JUNK_TITLE = re.compile(rf"^(?:{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH}\s+\d{{4}}|{_MONTH}\s+\d{{4}}|[\d\s.,-]+)$",
                         flags=re.I)


def clean_title(title: str) -> str:
    """Strip running PDF headers ("Published as a conference paper at ICLR
    2021 ...") and turn ALL-CAPS titles into title case."""
    title = _VENUE_HEADER.sub("", title).strip()
    if _JUNK_TITLE.match(title):  # dates / page numbers recovered as titles
        return ""
    letters = [c for c in title if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.9 and len(title) > 12:
        small = {"the", "and", "for", "with", "from", "into", "of", "in", "on", "to", "a", "an", "via", "by",
                 "or", "at", "as", "is", "are"}
        words = []
        for i, w in enumerate(title.split()):
            core = w.strip(":,.;()?!").lower()
            if core in small:
                words.append(w.lower() if i > 0 else w.capitalize())
            elif w.isalpha() and len(w) <= 3:  # likely an acronym: NLP, GAN, RL
                words.append(w)
            else:
                words.append(w.capitalize())
        title = " ".join(words)
    return title


def truncate_words(text: str, n: int) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n])


def abstract_from_full_text(full: str | None, n_words: int = FALLBACK_ABSTRACT_WORDS) -> str:
    """Recover an abstract-like passage from extracted full text.

    Strategy: take the text after an "Abstract" header up to the introduction;
    if there is no header, take the start of the introduction (the closest thing
    to a summary that most papers have).
    """
    if not full:
        return ""
    m = _ABSTRACT_START.search(full[:8000])
    if m:
        rest = full[m.end():]
        end = _SECTION_END.search(rest)
        chunk = rest[: end.start()] if end else rest
    else:
        intro = re.search(r"\b(?:INTRODUCTION|Introduction)\b", full[:15000])
        chunk = full[intro.end():] if intro else full
    chunk = _EMAIL.sub(" ", chunk)
    chunk = re.sub(r"^\s*(?:\d+\.?\s*)?(?:INTRODUCTION|Introduction)\b", "", chunk)
    return truncate_words(normalize_text(chunk), n_words)


def title_from_full_text(full: str | None) -> str:
    """First line of the full text if it looks like a title (not a date/author line)."""
    if not full:
        return ""
    # Only trust the very first line. When it is a date, the next lines are
    # author names/affiliations, not the title (checked by hand on 30 samples).
    first = full.lstrip().split("\n", 1)[0].strip()
    if not first or _DATE_LINE.match(first) or _EMAIL.search(first):
        return ""
    n = len(first.split())
    if 3 <= n <= 25 and not first.lower().startswith(("abstract", "published")) and not _JUNK_TITLE.match(first):
        return normalize_text(first)
    return ""


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
@dataclass
class CleaningReport:
    n_papers: int
    filled_abstracts: int
    filled_titles: int
    fixed_titles: int
    truncated_abstracts: int
    still_empty: int

    def as_dict(self) -> dict[str, int]:
        return self.__dict__.copy()


FULL_TEXT_PREFIX_CHARS = 20_000  # abstracts/titles live at the start of a paper


def load_raw_corpus(with_full_text: bool = True) -> pd.DataFrame:
    """Load the raw corpus. Full texts are ~6 GB uncompressed, so we stream row
    groups and keep only the first 20k characters (enough for title/abstract)."""
    import pyarrow.parquet as pq

    cols = ["corpusid", "title", "abstract", "citations"] + (["full_paper"] if with_full_text else [])
    files = sorted(glob.glob(str(config.RAW_DIR / "litsearch" / "corpus_clean_*.parquet")))
    if not files:
        raise FileNotFoundError("Run `python scripts/download_data.py` first.")
    parts = []
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            chunk = pf.read_row_group(rg, columns=cols).to_pandas()
            if with_full_text:
                chunk["full_paper"] = chunk["full_paper"].str.slice(0, FULL_TEXT_PREFIX_CHARS)
            parts.append(chunk)
    return pd.concat(parts, ignore_index=True)


def clean_corpus(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    df = raw.copy()
    df["title"] = df["title"].map(normalize_text)
    df["abstract"] = df["abstract"].map(normalize_text)

    empty_abs = df["abstract"] == ""
    df.loc[empty_abs, "abstract"] = df.loc[empty_abs, "full_paper"].map(abstract_from_full_text)

    empty_title = df["title"] == ""
    df.loc[empty_title, "title"] = df.loc[empty_title, "full_paper"].map(title_from_full_text)
    before = df["title"].copy()
    df["title"] = df["title"].map(clean_title)
    fixed_titles = int((before != df["title"]).sum())

    too_long = df["abstract"].str.split().str.len() > MAX_ABSTRACT_WORDS
    df.loc[too_long, "abstract"] = df.loc[too_long, "abstract"].map(
        lambda t: truncate_words(t, MAX_ABSTRACT_WORDS)
    )

    still_empty = (df["title"] == "") & (df["abstract"] == "")
    report = CleaningReport(
        n_papers=len(df),
        filled_abstracts=int((empty_abs & (df["abstract"] != "")).sum()),
        filled_titles=int((empty_title & (df["title"] != "")).sum()),
        fixed_titles=fixed_titles,
        truncated_abstracts=int(too_long.sum()),
        still_empty=int(still_empty.sum()),
    )
    df["citations"] = df["citations"].map(lambda c: [int(x) for x in c])
    return df.drop(columns=["full_paper"]), report


def raw_corpus_view(raw: pd.DataFrame) -> pd.DataFrame:
    """The corpus exactly as LitSearch ships it (for the cleaning ablation)."""
    df = raw[["corpusid", "title", "abstract", "citations"]].copy()
    df["title"] = df["title"].fillna("")
    df["abstract"] = df["abstract"].fillna("")
    return df


def doc_text(title: str, abstract: str) -> str:
    """How a paper is presented to every retriever: title + abstract."""
    if title and abstract:
        return f"{title}. {abstract}"
    return title or abstract


def load_corpus() -> pd.DataFrame:
    return pd.read_parquet(config.CORPUS_PATH)


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #
def load_raw_queries() -> pd.DataFrame:
    q = pd.read_parquet(config.RAW_DIR / "litsearch" / "query.parquet")
    q = q.reset_index().rename(columns={"index": "qid"})
    q["corpusids"] = q["corpusids"].map(lambda c: [int(x) for x in c])
    # LitSearch groups: inline-citation vs author-written; broad vs specific.
    q["source"] = np.where(q["query_set"].str.startswith("inline"), "inline", "author")
    q["kind"] = np.where(q["specificity"] == 1, "specific", "broad")
    return q


def split_queries(q: pd.DataFrame, dev_frac: float = 0.25, seed: int = config.SEED) -> pd.DataFrame:
    """Stratified dev/test split.

    Dev is used for every choice we make (prompt, fusion weights, fine-tuning
    checkpoint, hyper-parameters); test is touched only for final numbers.
    """
    rng = np.random.default_rng(seed)
    q = q.copy()
    q["split"] = "test"
    for _, idx in q.groupby(["query_set", "specificity"]).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        n_dev = int(round(len(idx) * dev_frac))
        q.loc[idx[:n_dev], "split"] = "dev"
    return q


def load_queries(split: str | None = None) -> pd.DataFrame:
    q = pd.read_parquet(config.QUERIES_PATH)
    q["corpusids"] = q["corpusids"].map(lambda c: [int(x) for x in c])
    return q if split in (None, "all") else q[q["split"] == split].reset_index(drop=True)
