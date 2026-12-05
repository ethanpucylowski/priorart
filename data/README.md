# data/

Not committed (about 1.3 GB). Recreate with:

```bash
python scripts/download_data.py        # -> data/raw/litsearch/ (LitSearch queries + clean corpus, Hugging Face)
python scripts/prepare_data.py         # -> data/processed/corpus.parquet, corpus_raw.parquet, queries.parquet
python scripts/build_training_pairs.py # -> data/processed/train_pairs.parquet, val_pairs.parquet
python scripts/make_idea_pitches.py    # -> data/processed/idea_pitches.parquet (committed; needs ANTHROPIC_API_KEY)
```

| File | Rows | What |
|---|---|---|
| `corpus.parquet` | 64,183 | cleaned title + abstract + in-corpus citations |
| `corpus_raw.parquet` | 64,183 | the same papers as shipped by LitSearch (for the cleaning ablation) |
| `queries.parquet` | 597 | LitSearch questions, gold paper ids, our dev (147) / test (450) split |
| `train_pairs.parquet` / `val_pairs.parquet` | 116,273 / 3,714 | (anchor, positive, hard negative) triples for fine-tuning |
| `idea_pitches.parquet` | 200 | held-out papers rewritten as student project pitches |
