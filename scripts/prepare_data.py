# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Clean the corpus and split the queries into dev/test.

Writes data/processed/{corpus,corpus_raw,queries}.parquet and
docs/results/cleaning_report.json.

Usage:  python scripts/prepare_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config, data  # noqa: E402


def main() -> None:
    raw = data.load_raw_corpus(with_full_text=True)
    data.raw_corpus_view(raw).to_parquet(config.PROCESSED_DIR / "corpus_raw.parquet", index=False)

    corpus, report = data.clean_corpus(raw)
    corpus.to_parquet(config.CORPUS_PATH, index=False)

    queries = data.split_queries(data.load_raw_queries())
    queries.to_parquet(config.QUERIES_PATH, index=False)

    gold = {c for ids in queries["corpusids"] for c in ids}
    gold_rows = corpus[corpus["corpusid"].isin(gold)]
    summary = {
        "cleaning": report.as_dict(),
        "n_queries": len(queries),
        "split_sizes": queries["split"].value_counts().to_dict(),
        "n_gold_papers": len(gold),
        "gold_with_empty_text_after_cleaning": int(
            ((gold_rows["title"] == "") & (gold_rows["abstract"] == "")).sum()
        ),
    }
    (config.RESULTS_DIR / "cleaning_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
