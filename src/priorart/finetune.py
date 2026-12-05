# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""Contrastive fine-tuning of the bi-encoder.

Loss: MultipleNegativesRankingLoss (InfoNCE). For a batch of B triples
(anchor_i, positive_i, hard_negative_i), each anchor is scored against all 2B
candidate papers in the batch, and the loss is cross-entropy with the true
positive as the target:

    L = -1/B * sum_i log( exp(s * cos(a_i, p_i)) / sum_j exp(s * cos(a_i, c_j)) )

where s is the inverse temperature ("scale"). Every other paper in the batch
acts as a negative for free, so larger batches give harder, more numerous
negatives. That's why we use the no-duplicates batch sampler: a duplicate
positive in the batch would be a false negative.

Training-time model selection uses nDCG@10 on the LitSearch *dev* split,
searched over a 20k-paper sub-corpus (all gold papers + random distractors) so
evaluation takes seconds; final numbers come from scripts/run_eval.py over the
full 64k corpus on the *test* split.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data
from .data import doc_text

log = logging.getLogger(__name__)


@dataclass
class FinetuneConfig:
    base: str = "bge-small"
    run_name: str = "ft-bge-small"
    lr: float = 2e-5
    epochs: float = 1.0
    batch_size: int = 64
    warmup_ratio: float = 0.1
    scheduler: str = "cosine"  # linear | cosine | constant_with_warmup
    weight_decay: float = 0.01
    scale: float = 20.0  # 1 / temperature
    use_hard_negatives: bool = True
    kinds: str = "citation,title"  # which pair kinds to train on
    max_train_pairs: int | None = None
    eval_steps: int = 200
    early_stopping_patience: int = 4
    max_steps: int = -1  # >0 for smoke tests
    eval_distractors: int = 20_000
    precision: str = "auto"  # auto | fp16 | bf16 | fp32
    seed: int = config.SEED


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _dev_evaluator(spec, n_distractors: int, seed: int):
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

    corpus = data.load_corpus()
    dev = data.load_queries("dev")
    gold = {c for ids in dev["corpusids"] for c in ids}
    rest = corpus[~corpus["corpusid"].isin(gold)].sample(n_distractors, random_state=seed)
    sub = pd.concat([corpus[corpus["corpusid"].isin(gold)], rest])
    docs = {str(i): spec.doc_prefix + doc_text(t, a) for i, t, a in zip(sub["corpusid"], sub["title"], sub["abstract"])}
    qs = {str(q): spec.query_prefix + t for q, t in zip(dev["qid"], dev["query"])}
    rel = {str(q): {str(c) for c in ids} for q, ids in zip(dev["qid"], dev["corpusids"])}
    return InformationRetrievalEvaluator(
        qs, docs, rel, name="litsearch-dev", ndcg_at_k=[10], mrr_at_k=[10],
        accuracy_at_k=[5, 20], precision_recall_at_k=[5, 20], map_at_k=[100], batch_size=128,
        show_progress_bar=False,
    )


def _pairs_dataset(path: Path, spec, cfg: FinetuneConfig, limit: int | None):
    from datasets import Dataset

    df = pd.read_parquet(path)
    df = df[df["kind"].isin(cfg.kinds.split(","))]
    if limit:
        df = df.head(limit)
    cols = {
        "anchor": [spec.query_prefix + a for a in df["anchor"]],
        "positive": [spec.doc_prefix + p for p in df["positive"]],
    }
    if cfg.use_hard_negatives:
        cols["negative"] = [spec.doc_prefix + n for n in df["negative"]]
    return Dataset.from_dict(cols)


def train(cfg: FinetuneConfig) -> Path:
    import torch
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers
    from transformers import EarlyStoppingCallback

    from .retrieval import EmbeddingSpec

    _set_seed(cfg.seed)
    spec = EmbeddingSpec.from_key(cfg.base)
    out_dir = config.CHECKPOINT_DIR / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "finetune_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    model = SentenceTransformer(spec.model)
    model.max_seq_length = 256

    train_ds = _pairs_dataset(config.TRAIN_PAIRS_PATH, spec, cfg, cfg.max_train_pairs)
    val_limit = 2000 if cfg.max_steps <= 0 else min(2000, cfg.max_train_pairs or 2000)
    val_ds = _pairs_dataset(config.VAL_PAIRS_PATH, spec, cfg, val_limit)
    loss = losses.MultipleNegativesRankingLoss(model, scale=cfg.scale)
    evaluator = _dev_evaluator(spec, cfg.eval_distractors, cfg.seed)

    cuda = torch.cuda.is_available()
    bf16 = cfg.precision == "bf16" or (cfg.precision == "auto" and cuda and torch.cuda.is_bf16_supported())
    fp16 = cfg.precision == "fp16" or (cfg.precision == "auto" and cuda and not bf16)

    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.lr,
        warmup_steps=cfg.warmup_ratio,  # transformers v5: a float < 1 is a ratio of total steps
        prediction_loss_only=True,
        lr_scheduler_type=cfg.scheduler,
        weight_decay=cfg.weight_decay,  # decoupled L2 regularisation (AdamW)
        max_grad_norm=1.0,  # gradient clipping
        fp16=fp16,
        bf16=bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_litsearch-dev_cosine_ndcg@10",
        greater_is_better=True,
        logging_steps=max(1, min(25, cfg.eval_steps)),
        report_to="none",
        seed=cfg.seed,
        dataloader_drop_last=True,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, loss=loss,
        evaluator=evaluator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )
    log.info("Zero-shot dev metrics: %s", evaluator(model))
    trainer.train()

    best = out_dir / "best"
    model.save(str(best))
    (best / "priorart_prefixes.json").write_text(json.dumps({"query": spec.query_prefix, "doc": spec.doc_prefix}))
    history = trainer.state.log_history
    (out_dir / "log_history.json").write_text(json.dumps(history, indent=2))
    final = evaluator(model)
    (out_dir / "best_dev_metrics.json").write_text(json.dumps(final, indent=2))
    plot_curves(history, out_dir / "training_curves.png", title=cfg.run_name)
    return best


def plot_curves(history: list[dict], path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(h["step"], h["loss"]) for h in history if "loss" in h]
    va = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    nd = [(h["step"], h["eval_litsearch-dev_cosine_ndcg@10"]) for h in history
          if "eval_litsearch-dev_cosine_ndcg@10" in h]
    lr = [(h["step"], h["learning_rate"]) for h in history if "learning_rate" in h]

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    if tr:
        ax[0].plot(*zip(*tr), label="train", lw=1, alpha=0.8)
    if va:
        ax[0].plot(*zip(*va), "o-", label="validation (held-out pairs)")
    ax[0].set(title="Contrastive loss", xlabel="step")
    ax[0].legend()
    if nd:
        ax[1].plot(*zip(*nd), "o-", color="tab:green")
    ax[1].set(title="LitSearch dev nDCG@10", xlabel="step")
    if lr:
        ax[2].plot(*zip(*lr), color="tab:purple")
    ax[2].set(title="Learning rate (warm-up + schedule)", xlabel="step")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
