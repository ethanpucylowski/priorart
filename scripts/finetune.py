# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Fine-tune a bi-encoder on citation/title pairs (GPU recommended).

Usage:
    python scripts/finetune.py                                  # default config
    python scripts/finetune.py --lr 5e-5 --run-name ft-lr5e-5
    python scripts/finetune.py --max-steps 5 --max-train-pairs 512 --eval-distractors 500  # CPU smoke test

Then build the full index and evaluate:
    python scripts/build_index.py --model models/checkpoints/<run>/best --device cuda
    python scripts/run_eval.py --system "dense:models/checkpoints/<run>/best" --split test
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart.finetune import FinetuneConfig, train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    for f in dataclasses.fields(FinetuneConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        elif f.name == "max_train_pairs":
            p.add_argument(flag, type=int, default=f.default)
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    cfg = FinetuneConfig(**vars(p.parse_args()))
    logging.basicConfig(level=logging.INFO)
    print(train(cfg))


if __name__ == "__main__":
    main()
