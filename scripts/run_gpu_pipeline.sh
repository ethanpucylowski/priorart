#!/usr/bin/env bash
# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
# Everything that needs a GPU, in order. Run from the repo root:
#     bash scripts/run_gpu_pipeline.sh
# Takes roughly 1.5-3 hours on a single modern GPU (most of it is the sweep).
# Each step skips work that already exists, so it is safe to re-run after a crash.
set -euo pipefail
export PYTHONUNBUFFERED=1
DEV=${DEVICE:-cuda}

python -c "import torch; assert torch.cuda.is_available(), 'No CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"

# 0. Data (skipped if already present)
[ -f data/processed/corpus.parquet ] || { python scripts/download_data.py && python scripts/prepare_data.py; }
[ -f data/processed/train_pairs.parquet ] || python scripts/build_training_pairs.py

# 1. Zero-shot embedding indexes for the model comparison
for m in minilm bge-small e5-small specter2 e5-large; do
  [ -f "models/indexes/${m}__clean.npy" ] || python scripts/build_index.py --model "$m" --device "$DEV" --batch-size 128
done
# raw-corpus index for the cleaning ablation
[ -f "models/indexes/bge-small__raw.npy" ] || python scripts/build_index.py --model bge-small --corpus raw --device "$DEV" --batch-size 128

# 2. Fine-tuning sweep (7 runs) -> models/checkpoints/best_finetuned
python scripts/sweep_finetune.py --base bge-small

# 3. Full-corpus index for the selected fine-tuned model
[ -f "models/indexes/best_finetuned__clean.npy" ] || \
  python scripts/build_index.py --model models/checkpoints/best_finetuned --device "$DEV" --batch-size 128

echo "GPU steps done. Next (CPU is fine): python scripts/run_experiments.py all"
