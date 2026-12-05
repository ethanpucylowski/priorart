# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Download the LitSearch benchmark (queries + clean corpus) from Hugging Face.

Usage:  python scripts/download_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config  # noqa: E402

BASE = "https://huggingface.co/datasets/princeton-nlp/LitSearch/resolve/main"
FILES = {"query.parquet": "query/full-00000-of-00001.parquet"} | {
    f"corpus_clean_{i}.parquet": f"corpus_clean/full-0000{i}-of-00006.parquet" for i in range(6)
}


def main() -> None:
    out = config.RAW_DIR / "litsearch"
    out.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        dest = out / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"✓ {name} (cached)")
            continue
        print(f"↓ {name}")
        urllib.request.urlretrieve(f"{BASE}/{remote}", dest)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
