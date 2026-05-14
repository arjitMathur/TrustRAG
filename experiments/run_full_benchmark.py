"""Comprehensive TrustRAG Benchmark.

Compares ALL existing pipeline configurations on SQuAD:

  Phase 1 - Retrieval Method x Top-K  (retrieval-only, FAST)
  Phase 2 - Reranking Methods          (retrieval-only, FAST)
  Phase 3 - Chunk Strategy             (retrieval-only, FAST)
  Phase 4 - HyDE Modes                 (LLM query expansion, MODERATE)
  Phase 5 - End-to-End Pipeline        (full LLM generation, SLOW)

Usage::

    cd D:\\NLP\\nlp_project
    .venv\\Scripts\\activate
    python experiments\\run_full_benchmark.py --limit 200

    # To run all 10570 questions (retrieval phases only fast, LLM phases use --llm-limit):
    python experiments\\run_full_benchmark.py --limit 0 --llm-limit 100
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["HF_HOME"] = str(ROOT / ".hf_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.metrics import (
    exact_match, f1_score, faithfulness, answer_relevance,
    mrr, ndcg_at_k, precision_at_k, recall_at_k,
)
from main import apply_reranking
from models.embeddings import EmbeddingModel
from models.llm import LLMGenerator
from models.trust import TrustAwareResponder
from retrieval.factory import build_retriever
from utils.config import deep_update, load_config
from utils.document_loader import chunk_documents, load_documents

CONFIG_PATH = ROOT / "config.yaml"
OUT = ROOT / "results" / "benchmark"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _log(msg: str) -> None:
    print(msg, flush=True)


def _save_table_image(df: pd.DataFrame, title: str, path: Path) -> None:
    """Render a DataFrame as a clean PNG table."""
    numeric = df.select_dtypes(include="number").columns
    display = df.copy()
    display[numeric] = display[numeric].round(3)
    nrows, ncols = display.shape
    fig_w = max(10, ncols * 1.8)
    fig_h = max(2.5, 0.45 * nrows + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    tbl = ax.table(cellText=display.values, colLabels=display.columns,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    for j in range(ncols):
        tbl[0, j].set_facecolor("#2d3436")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(1, nrows + 1):
        color = "#f0f0f0" if i % 2 == 0 else "white"
        for j in range(ncols):
            tbl[i, j].set_facecolor(color)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _grouped_bar(df: pd.DataFrame, group_col: str, metric_cols: list,
                 title: str, path: Path, ylabel: str = "Score") -> None:
    """Grouped bar chart with value labels."""
    labels = df[group_col].tolist()
    x = np.arange(len(labels))
    n = len(metric_cols)
    w = 0.8 / max(1, n)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 6))
    colors = plt.cm.Set2(np.linspace(0, 1, n))
    for i, col in enumerate(metric_cols):
        vals = df[col].tolist()
        offset = (i - (n - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, label=col, color=colors[i], edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylim(0, min(1.15, max(df[metric_cols].max()) * 1.25 + 0.05))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


# ---------------------------------------------------------------------------
# Retrieval-only evaluation (FAST -- no LLM calls)
# ---------------------------------------------------------------------------

def evaluate_retrieval(qa: pd.DataFrame, retriever, embedder, top_k: int,
                       config: dict = None, hyde_mode: str = None,
                       generator=None) -> pd.DataFrame:
    """Evaluate retrieval quality only -- no LLM answer generation."""
    records = []
    total = len(qa)
    for idx, (_, row) in enumerate(qa.iterrows(), 1):
        q = row["question"]
        ctx = row["context"]

        # Optional HyDE embedding
        hyde_emb = None
        if hyde_mode and hyde_mode != "off" and generator:
            from retrieval.hyde import resolve_hyde_embedding
            hyde_emb = resolve_hyde_embedding(q, generator, embedder,
                                             hyde_mode=hyde_mode,
                                             num_perspectives=3)

        # Retrieve
        if hyde_emb is not None:
            try:
                docs = retriever.search(q, top_k, hyde_embedding=hyde_emb)
            except TypeError:
                docs = retriever.search(q, top_k)
        else:
            docs = retriever.search(q, top_k)

        # Optional reranking
        if config and config["retrieval"].get("rerank", False):
            docs = apply_reranking(config, q, docs, embedder)

        records.append({
            "question": q,
            "precision_at_k": precision_at_k(docs, ctx, top_k),
            "recall_at_k": recall_at_k(docs, ctx, top_k),
            "mrr": mrr(docs, ctx, top_k),
            "ndcg_at_k": ndcg_at_k(docs, ctx, top_k),
        })
        if idx % 100 == 0 or idx == total:
            _log(f"    [{idx}/{total}]")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# End-to-end evaluation (SLOW -- LLM calls)
# ---------------------------------------------------------------------------

def evaluate_e2e(qa: pd.DataFrame, retriever, responder, embedder,
                 config: dict) -> pd.DataFrame:
    """Full pipeline evaluation including LLM generation."""
    records = []
    total = len(qa)
    top_k = config["retrieval"]["top_k"]
    for idx, (_, row) in enumerate(qa.iterrows(), 1):
        q, ctx, gt = row["question"], row["context"], row["ground_truth"]

        # HyDE
        hyde_emb = None
        if config["retrieval"].get("hyde", False):
            from retrieval.hyde import resolve_hyde_embedding
            hyde_emb = resolve_hyde_embedding(
                q, responder.generator, embedder,
                hyde_mode=config["retrieval"].get("hyde_mode", "auto"),
                num_perspectives=config["retrieval"].get("hyde_num_perspectives", 3))

        if hyde_emb is not None:
            try:
                docs = retriever.search(q, top_k, hyde_embedding=hyde_emb)
            except TypeError:
                docs = retriever.search(q, top_k)
        else:
            docs = retriever.search(q, top_k)

        docs = apply_reranking(config, q, docs, embedder)
        ans = responder.answer(q, docs)
        ctx_text = "\n".join(d.text for d in docs)
        records.append({
            "question": q,
            "answer": ans.answer,
            "ground_truth": gt,
            "mode": ans.mode,
            "confidence": ans.confidence,
            "hallucination_flag": ans.hallucination_flag,
            "precision_at_k": precision_at_k(docs, ctx, top_k),
            "recall_at_k": recall_at_k(docs, ctx, top_k),
            "mrr": mrr(docs, ctx, top_k),
            "ndcg_at_k": ndcg_at_k(docs, ctx, top_k),
            "answer_relevance": answer_relevance(ans.answer, gt, embedder),
            "faithfulness": faithfulness(ans.answer, ctx_text, embedder),
            "exact_match": exact_match(ans.answer, gt),
            "f1": f1_score(ans.answer, gt),
        })
        if idx % 20 == 0 or idx == total:
            _log(f"    [{idx}/{total}] EM={records[-1]['exact_match']:.0f}  F1={records[-1]['f1']:.3f}")
    return pd.DataFrame(records)


# ===================================================================
# PHASES
# ===================================================================

def phase1_retrieval_methods(base_config, chunks, embedder, qa):
    """Phase 1: Retrieval Method x Top-K (like the reference table)."""
    _log("\n" + "=" * 60)
    _log("  PHASE 1: Retrieval Method x Top-K")
    _log("=" * 60)

    rows = []
    for method in ["bm25", "dense", "hybrid"]:
        for top_k in [3, 5, 10]:
            label = f"{method} / top-{top_k}"
            _log(f"  >> {label}")
            cfg = deep_update(base_config, {"retrieval": {"method": method,
                                                          "vector_db": "faiss",
                                                          "rerank": False}})
            retriever = build_retriever(cfg, chunks, embedder)
            res = evaluate_retrieval(qa, retriever, embedder, top_k)
            means = res.mean(numeric_only=True)
            rows.append({"Config": label, "Method": method, "Top-K": top_k,
                         **means.to_dict()})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase1_retrieval_methods.csv", index=False)

    # Pivot table like the reference image: Methods as rows, Top-K as columns
    pivot = df.pivot(index="Method", columns="Top-K", values="recall_at_k")
    pivot.columns = [f"Recall@{k}" for k in pivot.columns]
    pivot = pivot.reset_index()
    pivot.to_csv(OUT / "phase1_recall_pivot.csv", index=False)
    _save_table_image(pivot, "TABLE I: Retrieval Recall by Method & Top-K", OUT / "phase1_recall_table.png")

    pivot2 = df.pivot(index="Method", columns="Top-K", values="mrr")
    pivot2.columns = [f"MRR@{k}" for k in pivot2.columns]
    pivot2 = pivot2.reset_index()
    _save_table_image(pivot2, "TABLE II: MRR by Method & Top-K", OUT / "phase1_mrr_table.png")

    _grouped_bar(df, "Config",
                 ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"],
                 "Phase 1: Retrieval Method x Top-K", OUT / "phase1_chart.png")
    return df


def phase2_reranking(base_config, chunks, embedder, qa):
    """Phase 2: Reranking method comparison."""
    _log("\n" + "=" * 60)
    _log("  PHASE 2: Reranking Methods")
    _log("=" * 60)

    top_k = 5
    retriever = build_retriever(
        deep_update(base_config, {"retrieval": {"method": "hybrid", "vector_db": "faiss"}}),
        chunks, embedder)

    rows = []
    rerank_options = [
        ("None", {"rerank": False}),
        ("Cosine", {"rerank": True, "rerank_method": "cosine", "rerank_top_n": 3}),
        ("MMR", {"rerank": True, "rerank_method": "mmr", "rerank_top_n": 3}),
        ("Cross-Encoder", {"rerank": True, "rerank_method": "cross_encoder", "rerank_top_n": 3}),
    ]
    for label, overrides in rerank_options:
        _log(f"  >> Rerank: {label}")
        cfg = deep_update(base_config, {"retrieval": {**overrides, "method": "hybrid",
                                                       "vector_db": "faiss"}})
        res = evaluate_retrieval(qa, retriever, embedder, top_k, config=cfg)
        means = res.mean(numeric_only=True)
        rows.append({"Reranking": label, **means.to_dict()})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase2_reranking.csv", index=False)
    _save_table_image(df, "TABLE III: Reranking Method Comparison (Hybrid, Top-5)",
                      OUT / "phase2_table.png")
    _grouped_bar(df, "Reranking",
                 ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"],
                 "Phase 2: Reranking Method Comparison", OUT / "phase2_chart.png")
    return df


def phase3_chunk_strategy(base_config, embedder, qa):
    """Phase 3: Fixed vs Recursive chunking."""
    _log("\n" + "=" * 60)
    _log("  PHASE 3: Chunk Strategy")
    _log("=" * 60)

    docs = load_documents(base_config["data"]["documents_path"])
    top_k = 5
    rows = []
    for strategy in ["fixed", "recursive"]:
        _log(f"  >> Strategy: {strategy}")
        cfg = deep_update(base_config, {"data": {"chunk_strategy": strategy},
                                        "retrieval": {"method": "hybrid",
                                                      "vector_db": "faiss",
                                                      "rerank": False}})
        ch = chunk_documents(docs, cfg["data"]["chunk_size"], cfg["data"]["chunk_overlap"],
                             chunk_unit=cfg["data"].get("chunk_unit", "tokens"),
                             chunk_strategy=strategy)
        retriever = build_retriever(cfg, ch, embedder)
        res = evaluate_retrieval(qa, retriever, embedder, top_k)
        means = res.mean(numeric_only=True)
        rows.append({"Chunk Strategy": strategy, "Num Chunks": len(ch), **means.to_dict()})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase3_chunk_strategy.csv", index=False)
    _save_table_image(df, "TABLE IV: Chunk Strategy Comparison (Hybrid, Top-5)",
                      OUT / "phase3_table.png")
    _grouped_bar(df, "Chunk Strategy",
                 ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"],
                 "Phase 3: Chunk Strategy Comparison", OUT / "phase3_chart.png")
    return df


def phase4_hyde_modes(base_config, chunks, embedder, generator, qa):
    """Phase 4: HyDE mode comparison (uses LLM for query expansion)."""
    _log("\n" + "=" * 60)
    _log("  PHASE 4: HyDE Mode Comparison (LLM-based)")
    _log("=" * 60)

    top_k = 5
    cfg_base = deep_update(base_config, {
        "retrieval": {"method": "hybrid", "vector_db": "faiss",
                      "rerank": True, "rerank_method": "cross_encoder", "rerank_top_n": 3}
    })
    retriever = build_retriever(cfg_base, chunks, embedder)

    rows = []
    for label, mode in [("No HyDE", "off"), ("Standard", "standard"),
                        ("Multi-Perspective", "multi_perspective"),
                        ("Auto (Router)", "auto")]:
        _log(f"  >> HyDE: {label}")
        t0 = time.perf_counter()
        gen = None if mode == "off" else generator
        res = evaluate_retrieval(qa, retriever, embedder, top_k, config=cfg_base,
                                 hyde_mode=mode, generator=gen)
        elapsed = time.perf_counter() - t0
        means = res.mean(numeric_only=True)
        rows.append({"HyDE Mode": label,
                     "Avg Latency (s)": round(elapsed / len(qa), 2),
                     **means.to_dict()})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase4_hyde_modes.csv", index=False)
    _save_table_image(df, "TABLE V: HyDE Mode Comparison (Hybrid + CrossEncoder, Top-5)",
                      OUT / "phase4_table.png")
    _grouped_bar(df, "HyDE Mode",
                 ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"],
                 "Phase 4: HyDE Mode Comparison", OUT / "phase4_chart.png")
    return df


def phase5_end_to_end(base_config, chunks, embedder, qa):
    """Phase 5: Full pipeline end-to-end (Baseline vs TrustRAG)."""
    _log("\n" + "=" * 60)
    _log("  PHASE 5: End-to-End Pipeline Comparison (LLM-based)")
    _log("=" * 60)

    configs = {
        "Baseline\n(Hybrid only)": {
            "retrieval": {"method": "hybrid", "vector_db": "faiss",
                          "rerank": False, "hyde": False},
            "trust": {"response_mode": "generative", "enable_nli": False,
                      "enable_self_correction": False},
        },
        "Baseline\n+ CrossEncoder": {
            "retrieval": {"method": "hybrid", "vector_db": "faiss",
                          "rerank": True, "rerank_method": "cross_encoder",
                          "hyde": False},
            "trust": {"response_mode": "generative", "enable_nli": False,
                      "enable_self_correction": False},
        },
        "Baseline\n+ CE + HyDE": {
            "retrieval": {"method": "hybrid", "vector_db": "faiss",
                          "rerank": True, "rerank_method": "cross_encoder",
                          "hyde": True, "hyde_mode": "auto"},
            "trust": {"response_mode": "generative", "enable_nli": False,
                      "enable_self_correction": False},
        },
        "TrustRAG\n(Full Pipeline)": {
            "retrieval": {"method": "hybrid", "vector_db": "faiss",
                          "rerank": True, "rerank_method": "cross_encoder",
                          "hyde": True, "hyde_mode": "auto"},
            "trust": {"response_mode": "generative", "enable_nli": True,
                      "enable_self_correction": True},
        },
    }

    all_detail = []
    summary_rows = []

    for label, overrides in configs.items():
        _log(f"\n  >> Config: {label.replace(chr(10), ' ')}")
        cfg = deep_update(base_config, overrides)
        cfg["data"]["contextual_chunking"] = False
        cfg["retrieval"]["reverse_hyde"] = False

        generator = LLMGenerator(cfg, eval_mode=True)
        retriever = build_retriever(cfg, chunks, embedder)
        responder = TrustAwareResponder(cfg, embedder, generator)

        t0 = time.perf_counter()
        detail = evaluate_e2e(qa, retriever, responder, embedder, cfg)
        elapsed = time.perf_counter() - t0

        detail["config"] = label.replace("\n", " ")
        detail["total_time_sec"] = round(elapsed, 1)
        detail["avg_latency_sec"] = round(elapsed / len(qa), 2)
        all_detail.append(detail)

        means = detail.mean(numeric_only=True)
        summary_rows.append({
            "Config": label.replace("\n", " "),
            "EM": means["exact_match"],
            "F1": means["f1"],
            "Faithfulness": means["faithfulness"],
            "Ans. Relevance": means["answer_relevance"],
            "Halluc. Rate": means["hallucination_flag"],
            "P@K": means["precision_at_k"],
            "R@K": means["recall_at_k"],
            "MRR": means["mrr"],
            "Latency (s)": round(elapsed / len(qa), 2),
        })

    detailed_df = pd.concat(all_detail, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    detailed_df.to_csv(OUT / "phase5_detailed.csv", index=False)
    summary_df.to_csv(OUT / "phase5_summary.csv", index=False)
    _save_table_image(summary_df,
                      "TABLE VI: End-to-End Pipeline Comparison",
                      OUT / "phase5_table.png")

    # Bar charts
    _grouped_bar(summary_df, "Config", ["EM", "F1", "Faithfulness", "Ans. Relevance"],
                 "Phase 5: Answer Quality Comparison", OUT / "phase5_answer_quality.png")
    _grouped_bar(summary_df, "Config", ["P@K", "R@K", "MRR"],
                 "Phase 5: Retrieval Quality Comparison", OUT / "phase5_retrieval_quality.png")

    # Hallucination bar
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#FF6B6B", "#FFA07A", "#FFD700", "#4ECDC4"]
    ax.bar(summary_df["Config"], summary_df["Halluc. Rate"],
           color=colors[:len(summary_df)], edgecolor="white", width=0.5)
    for i, (c, v) in enumerate(zip(summary_df["Config"], summary_df["Halluc. Rate"])):
        ax.text(i, v + 0.005, f"{v:.1%}", ha="center", fontweight="bold", fontsize=11)
    ax.set_ylabel("Hallucination Rate")
    ax.set_title("Hallucination Detection Across Configurations", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "phase5_hallucination.png", dpi=180)
    plt.close()

    # Radar chart
    _radar_chart(summary_df)

    return detailed_df, summary_df


def _radar_chart(summary_df: pd.DataFrame) -> None:
    """Radar/spider chart for end-to-end comparison."""
    metrics = ["P@K", "R@K", "F1", "Faithfulness", "Ans. Relevance"]
    labels = metrics
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = plt.cm.Set1(np.linspace(0, 0.5, len(summary_df)))

    for i, (_, row) in enumerate(summary_df.iterrows()):
        vals = [row[m] for m in metrics] + [row[metrics[0]]]
        ax.plot(angles, vals, "o-", linewidth=2, label=row["Config"], color=colors[i])
        ax.fill(angles, vals, alpha=0.1, color=colors[i])

    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_ylim(0, 1)
    ax.set_title("Performance Radar", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "phase5_radar.png", dpi=180)
    plt.close()


# ===================================================================
# MAIN
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="TrustRAG Full Benchmark")
    parser.add_argument("--limit", type=int, default=200,
                        help="Max questions for retrieval-only phases (0 = all)")
    parser.add_argument("--llm-limit", type=int, default=50,
                        help="Max questions for LLM-based phases (4 & 5)")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip LLM-based phases (4 & 5)")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    base_config = load_config(CONFIG_PATH)

    # Load dataset
    qa_full = pd.read_csv(base_config["data"]["dataset_path"])
    total_available = len(qa_full)

    retrieval_limit = args.limit if args.limit > 0 else total_available
    llm_limit = args.llm_limit

    qa_retrieval = qa_full.head(retrieval_limit)
    qa_llm = qa_full.head(llm_limit)

    _log(f"+{'=' * 56}+")
    _log(f"|  TrustRAG Comprehensive Benchmark                      |")
    _log(f"|  Total questions available : {total_available:<6}                     |")
    _log(f"|  Retrieval phases (1-3)    : {len(qa_retrieval):<6} questions            |")
    _log(f"|  LLM phases (4-5)          : {len(qa_llm):<6} questions            |")
    _log(f"+{'=' * 56}+")

    # Load documents & build chunks once
    docs = load_documents(base_config["data"]["documents_path"])
    chunks = chunk_documents(
        docs, base_config["data"]["chunk_size"], base_config["data"]["chunk_overlap"],
        chunk_unit=base_config["data"].get("chunk_unit", "tokens"),
        chunk_strategy=base_config["data"].get("chunk_strategy", "recursive"))

    embedder = EmbeddingModel(
        base_config["embedding"]["model_name"],
        base_config["embedding"].get("fallback_dim", 384),
        base_config["embedding"].get("allow_download", False))

    _log(f"\n  Chunks: {len(chunks)}")

    t_total = time.perf_counter()

    # Phase 1: Retrieval Method x Top-K
    p1 = phase1_retrieval_methods(base_config, chunks, embedder, qa_retrieval)

    # Phase 2: Reranking
    p2 = phase2_reranking(base_config, chunks, embedder, qa_retrieval)

    # Phase 3: Chunk Strategy
    p3 = phase3_chunk_strategy(base_config, embedder, qa_retrieval)

    if not args.skip_llm:
        # Phase 4: HyDE Modes
        generator = LLMGenerator(base_config, eval_mode=True)
        p4 = phase4_hyde_modes(base_config, chunks, embedder, generator, qa_llm)

        # Phase 5: End-to-End
        p5_detail, p5_summary = phase5_end_to_end(base_config, chunks, embedder, qa_llm)

    elapsed = time.perf_counter() - t_total
    _log(f"\n{'=' * 60}")
    _log(f"  BENCHMARK COMPLETE")
    _log(f"  Total time: {elapsed / 60:.1f} minutes")
    _log(f"  Results saved to: {OUT}")
    _log(f"{'=' * 60}")
    _log(f"\n  Files generated:")
    for f in sorted(OUT.iterdir()):
        size_kb = f.stat().st_size / 1024
        _log(f"    {f.name:40s} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
