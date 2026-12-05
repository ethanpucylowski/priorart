# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""All experiments behind the README's Evaluation section.

Each sub-command writes a markdown table (and CSV) to docs/results/.

    python scripts/run_experiments.py reproduce    # BM25 vs LitSearch Table 3       (all 597 queries)
    python scripts/run_experiments.py cleaning     # raw vs cleaned corpus            (test)
    python scripts/run_experiments.py embeddings   # every dense index that exists    (test)
    python scripts/run_experiments.py fusion       # RRF weights / k, rerank depth    (dev: tuning)
    python scripts/run_experiments.py ablation     # fusion x rerank x rewrite        (test)
    python scripts/run_experiments.py prompts      # 3 query-rewrite prompts          (dev, needs API key)
    python scripts/run_experiments.py pitches      # idea-pitch set                   (needs make_idea_pitches)
    python scripts/run_experiments.py compare      # our best vs published systems    (test)

Dev is used for every choice; test only for reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart import config, data, evaluation, pipeline  # noqa: E402
from priorart.retrieval import BM25Retriever, index_path  # noqa: E402

OUT = config.RESULTS_DIR
METRICS = ["R@5", "R@20", "R@100", "MRR", "nDCG@10"]
BEST_FT = config.CHECKPOINT_DIR / "best_finetuned"  # symlink/copy of the selected checkpoint


def pct(x: float) -> float:
    return round(float(100 * x), 1)


def write_table(df: pd.DataFrame, name: str, title: str, note: str = "") -> None:
    df.to_csv(OUT / f"{name}.csv", index=False)
    md = f"### {title}\n\n{df.to_markdown(index=False)}\n"
    if note:
        md += f"\n{note}\n"
    (OUT / f"{name}.md").write_text(md)
    print(md)


def row(res: pd.DataFrame, label: str, **extra) -> dict:
    r = {"system": label, **extra}
    r.update({m: pct(res[m].mean()) for m in METRICS})
    r["ms/query"] = round(res.attrs.get("ms_per_query", float("nan")), 1)
    return r


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = config.SEED) -> tuple[float, float, float]:
    """Mean difference (b - a) in points with a 95% CI, resampling queries."""
    rng = np.random.default_rng(seed)
    d = b - a
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    return pct(d.mean()), pct(np.percentile(boots, 2.5)), pct(np.percentile(boots, 97.5))


def available_dense() -> list[str]:
    keys = [k for k in config.EMBEDDING_MODELS if index_path(k).exists()]
    if BEST_FT.exists() and index_path(BEST_FT.name).exists():
        keys.append(str(BEST_FT))
    return keys


def best_dense() -> str:
    keys = available_dense()
    if str(BEST_FT) in keys:
        return str(BEST_FT)
    return config.DEFAULT_EMBEDDER if config.DEFAULT_EMBEDDER in keys else keys[0]


def run(spec: str, split: str, corpus: str = "clean", query_fn=None, **kw) -> pd.DataFrame:
    return evaluation.run_retriever(pipeline.build(spec, corpus, **kw), data.load_queries(split),
                                    query_fn=query_fn)


# --------------------------------------------------------------------------- #
def exp_reproduce() -> None:
    raw = pd.read_parquet(config.PROCESSED_DIR / "corpus_raw.parquet")
    q = data.load_queries("all")
    rows = [dict(system="LitSearch paper (reported)", **dict(zip(evaluation.TABLE3_COLS, evaluation.PAPER_TABLE3["BM25"])))]
    for k1, b, stem, stop in [(1.5, 0.75, False, False), (1.2, 0.75, False, False),
                              (0.9, 0.4, False, False), (0.9, 0.4, True, True)]:
        r = BM25Retriever(raw, k1, b, stem=stem, stopwords=stop)
        res = evaluation.run_retriever(r, q)
        rows.append({"system": f"ours: {r.name}", **evaluation.litsearch_table(res)})
    df = pd.DataFrame(rows)
    paper = np.array(evaluation.PAPER_TABLE3["BM25"])
    df["max |Δ| vs paper"] = [round(float(np.abs(np.array(r[evaluation.TABLE3_COLS], dtype=float) - paper).max()), 1)
                              for _, r in df.iterrows()]
    write_table(df, "reproduce_bm25", "Reproducing LitSearch BM25 (Table 3, all 597 queries, raw corpus)",
                "Column groups follow the paper: inline-citation vs author-written questions; broad questions "
                "use R@20, specific use R@5 and R@20. The author-broad cell has only 35 queries, so one query "
                "moves it by 2.9 points.")


def exp_cleaning() -> None:
    rows = []
    for corpus in ["raw", "clean"]:
        res = run("bm25", "test", corpus)
        rows.append(row(res, "bm25", corpus=corpus))
        for key in ["minilm", "bge-small"]:
            if index_path(key, corpus).exists():
                rows.append(row(run(f"dense:{key}", "test", corpus), f"dense:{key}", corpus=corpus))
    write_table(pd.DataFrame(rows), "cleaning_ablation", "Effect of corpus cleaning (test split)",
                "Cleaning recovers abstracts for 7,979 papers and titles for 6,077, and truncates 1,605 run-on "
                "abstracts. See docs/results/cleaning_report.json.")


def exp_embeddings() -> None:
    rows = []
    for key in available_dense():
        res = run(f"dense:{key}", "test")
        meta_path = index_path(Path(key).name if "/" in key else key).with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        rows.append(row(res, f"dense:{Path(key).name}", index_build_s=meta.get("seconds"),
                        device=meta.get("device")))
    write_table(pd.DataFrame(rows).sort_values("nDCG@10", ascending=False), "embedding_comparison",
                "Embedding model comparison (dense retrieval only, test split)")


def exp_fusion(reranker_model: str = config.DEFAULT_RERANKER) -> None:
    """Tune on dev: BM25/dense RRF weights and constant; reranker depth; and
    how much to trust the cross-encoder (fusion weight; None = CE ranking only)."""
    from priorart.retrieval import CrossEncoderReranker, RerankedRetriever

    dense = best_dense()
    dev = data.load_queries("dev")
    rows = []
    for w in ["1,1", "1,2", "2,1"]:
        for k_rrf in [10, 60]:
            res = run(f"bm25+dense:{dense}", "dev", weights=[float(x) for x in w.split(",")], k_rrf=k_rrf)
            rows.append(row(res, "hybrid", weights_bm25_dense=w, k_rrf=k_rrf))
    first = pipeline.build(f"bm25+dense:{dense}")
    ce = CrossEncoderReranker(pipeline._corpus("clean"), model=reranker_model)  # one score cache for all settings
    for depth in [20, 50, 100]:
        for fuse in [None, 0.5, 1.0, 2.0]:
            ce.depth, ce.fuse_weight = depth, fuse
            res = evaluation.run_retriever(RerankedRetriever(first, ce), dev)
            rows.append(row(res, "hybrid>rerank", reranker=reranker_model.split("/")[-1], rerank_depth=depth,
                            ce_fuse_weight="CE only" if fuse is None else fuse))
    df = pd.DataFrame(rows)
    write_table(df, f"fusion_tuning{'' if reranker_model == config.DEFAULT_RERANKER else '__' + reranker_model.split('/')[-1]}",
                f"Fusion and reranking hyper-parameters (dev split, reranker {reranker_model.split('/')[-1]})",
                "ms/query for rerank rows is not comparable: scores are cached across settings.")


def exp_ablation(with_rewrite: bool) -> None:
    dense = best_dense()
    systems = [("bm25", "BM25 only", "none"), (f"dense:{dense}", "dense only", "none"),
               (f"bm25+dense:{dense}", "hybrid (RRF)", "none"),
               (f"dense:{dense}>rerank", "dense + rerank", "CE fused"),
               (f"bm25+dense:{dense}>rerank:50:none", "hybrid + rerank (CE only)", "CE only"),
               (f"bm25+dense:{dense}>rerank", "hybrid + rerank", "CE fused")]
    results, rows = {}, []
    for spec, label, rr in systems:
        res = run(spec, "test")
        results[label] = res
        rows.append(row(res, label, fusion="hybrid" in label, rerank=rr, rewrite=False))
    if with_rewrite:
        from priorart.llm import QueryRewriter
        rw = QueryRewriter(_best_prompt()).rewrite_many
        for spec, label, rr in [(f"bm25+dense:{dense}", "hybrid + rewrite", "none"),
                                (f"bm25+dense:{dense}>rerank", "hybrid + rerank + rewrite", "CE fused"),
                                (f"bm25+dense:{dense}>llmrerank:20", "hybrid + Claude rerank", "Claude top-20")]:
            res = run(spec, "test", query_fn=rw if "rewrite" in label else None)
            results[label] = res
            rows.append(row(res, label, fusion=True, rerank=rr, rewrite="rewrite" in label))
    write_table(pd.DataFrame(rows), "ablation", f"Ablation of pipeline components (test split, dense = {Path(dense).name})")

    # Significance of each added component (paired bootstrap over test queries).
    pairs = [("BM25 only", "hybrid (RRF)"), ("dense only", "hybrid (RRF)"),
             ("hybrid (RRF)", "hybrid + rerank (CE only)"), ("hybrid (RRF)", "hybrid + rerank"),
             ("dense only", "dense + rerank")]
    if with_rewrite:
        pairs += [("hybrid + rerank", "hybrid + rerank + rewrite"), ("hybrid (RRF)", "hybrid + Claude rerank")]
    sig = []
    for a, b in pairs:
        for m in ["R@5", "nDCG@10"]:
            d, lo, hi = paired_bootstrap(results[a][m].to_numpy(), results[b][m].to_numpy())
            sig.append({"comparison": f"{a} → {b}", "metric": m, "Δ (points)": d, "95% CI": f"[{lo}, {hi}]",
                        "significant": lo > 0 or hi < 0})
    write_table(pd.DataFrame(sig), "ablation_significance", "Paired bootstrap of each component (test split)")
    for label, res in results.items():
        evaluation.save_run(res, "ablation__" + label.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", ""))


def _best_prompt() -> str:
    path = OUT / "prompt_comparison.csv"
    if path.exists():
        df = pd.read_csv(path)
        return str(df[df["prompt"] != "none"].sort_values("nDCG@10", ascending=False)["prompt"].iloc[0])
    return "hyde"


def exp_prompts() -> None:
    from priorart.llm import REWRITE_PROMPTS, QueryRewriter
    dense = best_dense()
    rows = []
    for spec, label in [("bm25", "bm25"), (f"dense:{dense}", "dense"), (f"bm25+dense:{dense}", "hybrid")]:
        rows.append(row(run(spec, "dev"), label, prompt="none"))
        for pid in REWRITE_PROMPTS:
            rows.append(row(run(spec, "dev", query_fn=QueryRewriter(pid).rewrite_many), label, prompt=pid))
    write_table(pd.DataFrame(rows), "prompt_comparison", "Query-rewrite prompt designs (dev split)")


def exp_pitches(with_rewrite: bool) -> None:
    if not config.PITCHES_PATH.exists():
        sys.exit("Run scripts/make_idea_pitches.py first.")
    p = pd.read_parquet(config.PITCHES_PATH)
    base = p[["qid", "query"]].assign(query_set="pitch", source="pitch", kind="pitch", specificity=1,
                                      quality=1, split="pitch")
    known = base.assign(corpusids=p["source_id"].map(lambda x: [int(x)]))
    related = base.assign(corpusids=p["related_ids"].map(list))
    dense = best_dense()
    specs = [("bm25", "BM25 only"), (f"dense:{dense}", "dense only"),
             (f"bm25+dense:{dense}>rerank", "hybrid + rerank")]
    rows = []
    for spec, label in specs:
        variants = [(None, False)]
        if with_rewrite and "rerank" in spec:
            from priorart.llm import QueryRewriter
            variants.append((QueryRewriter(_best_prompt()).rewrite_many, True))
        for fn, rw in variants:
            sys_ = pipeline.build(spec)
            rk = evaluation.run_retriever(sys_, known, query_fn=fn)
            rr = evaluation.run_retriever(sys_, related, query_fn=fn)
            rows.append({"system": label + (" + rewrite" if rw else ""),
                         "has-it-been-done R@5": pct(rk["R@5"].mean()),
                         "has-it-been-done R@20": pct(rk["R@20"].mean()),
                         "has-it-been-done MRR": pct(rk["MRR"].mean()),
                         "related-work R@20": pct(rr["R@20"].mean()),
                         "related-work nDCG@10": pct(rr["nDCG@10"].mean())})
            if rw or label == "hybrid + rerank":
                evaluation.save_run(rk, f"pitches_known__{label.replace(' ', '_')}{'_rw' if rw else ''}")
    write_table(pd.DataFrame(rows), "pitch_eval",
                f"Idea-pitch evaluation ({len(p)} held-out papers rewritten as student pitches)",
                "has-it-been-done: is the source paper retrieved? related-work: are the papers it cites retrieved?")


def exp_compare() -> None:
    """Our systems on LitSearch Table 3 columns vs published numbers.
    Published numbers are on all 597 queries; ours on the 450 test queries."""
    rows = [dict(system=f"{k} (paper)", **dict(zip(evaluation.TABLE3_COLS, v)))
            for k, v in evaluation.PAPER_TABLE3.items()]
    # Reuse the ablation runs (same test queries) instead of recomputing.
    for label in ["BM25_only", "dense_only", "hybrid_RRF", "hybrid_plus_rerank",
                  "hybrid_plus_rerank_plus_rewrite", "hybrid_plus_Claude_rerank"]:
        path = OUT / "runs" / f"ablation__{label}.parquet"
        if path.exists():
            res = pd.read_parquet(path)
            rows.append({"system": f"ours: {label.replace('_plus_', ' + ').replace('_', ' ')} (test)",
                         **evaluation.litsearch_table(res)})
    write_table(pd.DataFrame(rows), "compare_published", "Comparison with published LitSearch systems",
                "Published rows use all 597 queries; ours use the 450-query test split (the other 147 were "
                "used for tuning). Our dense model is bge-small (33M parameters); GritLM-7B has 7B.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["reproduce", "cleaning", "embeddings", "fusion", "ablation", "prompts",
                                   "pitches", "compare", "all"])
    p.add_argument("--no-llm", action="store_true", help="skip anything that calls Claude")
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    llm_ok = not a.no_llm
    todo = [a.exp] if a.exp != "all" else ["reproduce", "cleaning", "embeddings", "fusion"] + \
        (["prompts"] if llm_ok else []) + ["ablation", "compare"] + (["pitches"] if config.PITCHES_PATH.exists() else [])
    for e in todo:
        print(f"\n===== {e} =====")
        {"reproduce": exp_reproduce, "cleaning": exp_cleaning, "embeddings": exp_embeddings,
         "fusion": exp_fusion, "prompts": exp_prompts, "compare": exp_compare,
         "ablation": lambda: exp_ablation(llm_ok), "pitches": lambda: exp_pitches(llm_ok)}[e]()


if __name__ == "__main__":
    main()
