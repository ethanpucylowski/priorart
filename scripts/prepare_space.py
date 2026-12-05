# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Assemble a self-contained Hugging Face Space in ./space_build/.

    python scripts/prepare_space.py --embedder models/checkpoints/best_finetuned
    huggingface-cli upload <your-username>/priorart space_build . --repo-type space

Then set the secret ANTHROPIC_API_KEY in the Space settings. The Space runs on
the free CPU tier: the index is pre-built here, so only queries are encoded at
request time (~50-150 ms each on CPU).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config  # noqa: E402
from priorart.retrieval import EmbeddingSpec, index_path  # noqa: E402

ROOT = config.ROOT

SPACE_README = """---
title: PriorArt
emoji: 📚
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
app_file: app/app.py
pinned: false
---
PriorArt: describe a research idea, find out whether it has been done and how others approached it.
Source code: see the project GitHub repository.
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", default=config.DEFAULT_EMBEDDER)
    p.add_argument("--out", default="space_build")
    a = p.parse_args()

    out = ROOT / a.out
    if out.exists():
        shutil.rmtree(out)
    (out / "data/processed").mkdir(parents=True)
    (out / "models/indexes").mkdir(parents=True)

    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "app", out / "app", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(config.CORPUS_PATH, out / "data/processed/corpus.parquet")

    spec = EmbeddingSpec.from_key(a.embedder)
    idx = index_path(spec.key)
    for suffix in [".npy", ".ids.npy", ".json"]:
        f = idx.with_suffix(suffix) if suffix != ".npy" else idx
        shutil.copy(f, out / "models/indexes" / f.name)
    embedder_env = spec.key
    if Path(a.embedder).exists():  # fine-tuned checkpoint: ship it with the Space
        dst = out / "models/checkpoints" / Path(a.embedder).name
        shutil.copytree(a.embedder, dst)
        embedder_env = f"models/checkpoints/{Path(a.embedder).name}"

    reqs = [l for l in (ROOT / "requirements.txt").read_text().splitlines()
            if l and not l.startswith("#") and not l.startswith(("pytest", "jupyter", "torch"))]
    (out / "requirements.txt").write_text("\n".join(["torch"] + reqs) + "\n")
    (out / "README.md").write_text(SPACE_README)
    # The app reads PRIORART_EMBEDDER; bake the default in so no Space variable is needed.
    app = (out / "app/app.py").read_text().replace(
        "SERVICE = PriorArtService()", f"SERVICE = PriorArtService(os.environ.get('PRIORART_EMBEDDER', {embedder_env!r}))")
    app = app.replace("import html\n", "import html\nimport os\n", 1)
    (out / "app/app.py").write_text(app)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Space ready in {out} ({size:.0f} MB). Embedder: {embedder_env}")


if __name__ == "__main__":
    main()
