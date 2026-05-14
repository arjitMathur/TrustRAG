"""TrustRAG A/B Experiment: Baseline (Naive RAG) vs TrustRAG (Full Pipeline).

This script runs the same set of SQuAD questions through two configurations:

  A) **Baseline** — Hybrid retrieval only.  No reranker, no HyDE, no NLI,
     no self-correction, generative response mode.
  B) **TrustRAG** — Full pipeline: Hybrid + Cross-Encoder reranking + HyDE
     (latency-aware auto) + NLI hallucination detection + Self-Correction
     loop + adaptive response mode.

It then generates comparison charts, a summary table, and saves all raw
results as CSVs into ``results/ab_test/``.

Usage::

    cd D:\\NLP\\nlp_project
    .venv\\Scripts\\activate
    python experiments/run_ab_test.py

Expected runtime: ~15-25 min on local Ollama (30 questions × 2 configs).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# ─── Setup paths ────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["HF_HOME"] = str(ROOT / ".hf_cache")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.evaluator import evaluate_qa
from main import apply_reranking, build_pipeline
from utils.config import deep_update, load_config

# ─── Configuration ──────────────────────────────────────────────────────────

CONFIG_PATH = ROOT / "config.yaml"
OUTPUT_DIR = ROOT / "results" / "ab_test"

# The two configurations we compare
CONFIGS = {
    "Baseline (Naive RAG)": {
        "retrieval": {
            "method": "hybrid",
            "vector_db": "faiss",
            "top_k": 5,
            "rerank": False,
            "hyde": False,
        },
        "trust": {
            "response_mode": "generative",
            "enable_nli": False,
            "enable_self_correction": False,
        },
        "data": {
            "contextual_chunking": False,
        },
    },
    "TrustRAG (Full Pipeline)": {
        "retrieval": {
            "method": "hybrid",
            "vector_db": "faiss",
            "top_k": 5,
            "rerank": True,
            "rerank_method": "cross_encoder",
            "hyde": True,
            "hyde_mode": "auto",
        },
        "trust": {
            "response_mode": "generative",
            "enable_nli": True,
            "enable_self_correction": True,
        },
        "data": {
            "contextual_chunking": False,
        },
    },
}


# ─── Evaluation loop ───────────────────────────────────────────────────────

def run_ab_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run both configurations and return (detailed_df, summary_df)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_config = load_config(CONFIG_PATH)

    # Load the QA dataset
    qa = pd.read_csv(base_config["data"]["dataset_path"])
    eval_limit = base_config["experiments"].get("eval_limit", 30)
    if eval_limit:
        qa = qa.head(int(eval_limit))

    print(f"+{'='*46}+")
    print(f"|    TrustRAG A/B Experiment                   |")
    print(f"|    Questions: {len(qa):<4}                            |")
    print(f"|    Configs:   Baseline vs TrustRAG            |")
    print(f"+{'='*46}+")

    all_results = []

    for config_name, overrides in CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"  Running: {config_name}")
        print(f"{'='*60}")

        config = deep_update(base_config, overrides)

        # Build the pipeline (loads documents, builds retriever, etc.)
        t0 = time.perf_counter()
        retriever, responder, embedder = build_pipeline(config, eval_mode=True)
        build_time = time.perf_counter() - t0
        print(f"  Pipeline built in {build_time:.1f}s")

        # Run evaluation for each question
        t0 = time.perf_counter()
        results = _evaluate_with_reranking(qa, config, retriever, responder, embedder)
        total_time = time.perf_counter() - t0
        avg_latency = total_time / max(1, len(qa))

        # Tag results with config info
        results["config"] = config_name
        results["build_latency_sec"] = round(build_time, 3)
        results["avg_query_latency_sec"] = round(avg_latency, 3)

        all_results.append(results)

        # Print quick summary
        print(f"\n  Completed in {total_time:.1f}s ({avg_latency:.1f}s/question)")
        print(f"  Avg F1:             {results['f1'].mean():.3f}")
        print(f"  Avg Exact Match:    {results['exact_match'].mean():.3f}")
        print(f"  Avg Faithfulness:   {results['faithfulness'].mean():.3f}")
        print(f"  Hallucination Rate: {results['hallucination_flag'].mean():.3f}")

    # Combine results
    detailed = pd.concat(all_results, ignore_index=True)

    # Build summary
    metrics = [
        "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
        "answer_relevance", "faithfulness",
        "exact_match", "f1", "hallucination_flag",
        "avg_query_latency_sec",
    ]
    summary = detailed.groupby("config")[metrics].mean().reset_index()
    summary = summary.rename(columns={"hallucination_flag": "hallucination_rate"})

    # Save CSVs
    detailed.to_csv(OUTPUT_DIR / "detailed_results.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary_comparison.csv", index=False)
    print(f"\n\n{'='*60}")
    print(f"  RESULTS SAVED TO: {OUTPUT_DIR}")
    print(f"{'='*60}")
    print(summary.round(3).to_string(index=False))

    # Generate all charts
    _generate_charts(summary, detailed)

    return detailed, summary


def _evaluate_with_reranking(
    qa: pd.DataFrame,
    config: dict,
    retriever,
    responder,
    embedder,
) -> pd.DataFrame:
    """Evaluate with reranking support (the standard evaluator doesn't do this)."""
    from evaluation.metrics import (
        answer_relevance, exact_match, f1_score, faithfulness,
        mrr, ndcg_at_k, precision_at_k, recall_at_k,
    )

    records = []
    total = len(qa)
    for idx, (_, row) in enumerate(qa.iterrows(), 1):
        question = row["question"]

        # Retrieve
        hyde_embedding = None
        if config["retrieval"].get("hyde", False):
            from retrieval.hyde import resolve_hyde_embedding
            hyde_embedding = resolve_hyde_embedding(
                question,
                responder.generator,
                embedder,
                hyde_mode=config["retrieval"].get("hyde_mode", "auto"),
                num_perspectives=config["retrieval"].get("hyde_num_perspectives", 3),
            )

        if hyde_embedding is not None:
            try:
                retrieved = retriever.search(question, config["retrieval"]["top_k"], hyde_embedding=hyde_embedding)
            except TypeError:
                retrieved = retriever.search(question, config["retrieval"]["top_k"])
        else:
            retrieved = retriever.search(question, config["retrieval"]["top_k"])

        # Rerank
        retrieved = apply_reranking(config, question, retrieved, embedder)

        # Answer
        rag_answer = responder.answer(question, retrieved)
        retrieved_context = "\n".join(doc.text for doc in retrieved)

        records.append({
            "question": question,
            "ground_truth": row["ground_truth"],
            "answer": rag_answer.answer,
            "mode": rag_answer.mode,
            "confidence": rag_answer.confidence,
            "retrieval_similarity": rag_answer.retrieval_similarity,
            "answer_similarity": rag_answer.answer_similarity,
            "hallucination_flag": rag_answer.hallucination_flag,
            "answer_source": rag_answer.answer_source,
            "is_grounded": rag_answer.is_grounded,
            "precision_at_k": precision_at_k(retrieved, row["context"], config["retrieval"]["top_k"]),
            "recall_at_k": recall_at_k(retrieved, row["context"], config["retrieval"]["top_k"]),
            "answer_relevance": answer_relevance(rag_answer.answer, row["ground_truth"], embedder),
            "faithfulness": faithfulness(rag_answer.answer, retrieved_context, embedder),
            "exact_match": exact_match(rag_answer.answer, row["ground_truth"]),
            "f1": f1_score(rag_answer.answer, row["ground_truth"]),
            "mrr": mrr(retrieved, row["context"], config["retrieval"]["top_k"]),
            "ndcg_at_k": ndcg_at_k(retrieved, row["context"], config["retrieval"]["top_k"]),
        })

        if idx % 5 == 0 or idx == total:
            print(f"  [{idx}/{total}] Processed: {question[:60]}...")

    return pd.DataFrame(records)


# ─── Chart Generation ───────────────────────────────────────────────────────

COLORS = {
    "Baseline (Naive RAG)": "#FF6B6B",
    "TrustRAG (Full Pipeline)": "#4ECDC4",
}


def _generate_charts(summary: pd.DataFrame, detailed: pd.DataFrame) -> None:
    """Generate all comparison charts."""
    print("\n  Generating charts...")

    _chart_main_comparison(summary)
    _chart_retrieval_metrics(summary)
    _chart_hallucination_reduction(summary)
    _chart_latency_comparison(summary)
    _chart_radar(summary)
    _chart_summary_table(summary)
    _chart_per_question_f1(detailed)

    print(f"  [OK] All charts saved to {OUTPUT_DIR}")


def _chart_main_comparison(summary: pd.DataFrame) -> None:
    """Side-by-side bars for the key answer quality metrics."""
    metrics = ["exact_match", "f1", "answer_relevance", "faithfulness"]
    labels = ["Exact Match", "F1 Score", "Answer Relevance", "Faithfulness"]

    configs = summary["config"].tolist()
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, config_name in enumerate(configs):
        row = summary[summary["config"] == config_name].iloc[0]
        values = [row[m] for m in metrics]
        offset = (i - 0.5) * width + width / 2
        bars = ax.bar(x + offset, values, width, label=config_name,
                      color=COLORS.get(config_name, f"C{i}"), edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Score")
    ax.set_title("Answer Quality: Baseline vs TrustRAG", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "answer_quality_comparison.png", dpi=180)
    plt.close()


def _chart_retrieval_metrics(summary: pd.DataFrame) -> None:
    """Side-by-side bars for retrieval metrics."""
    metrics = ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"]
    labels = ["Precision@K", "Recall@K", "MRR", "nDCG@K"]

    configs = summary["config"].tolist()
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, config_name in enumerate(configs):
        row = summary[summary["config"] == config_name].iloc[0]
        values = [row[m] for m in metrics]
        offset = (i - 0.5) * width + width / 2
        bars = ax.bar(x + offset, values, width, label=config_name,
                      color=COLORS.get(config_name, f"C{i}"), edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Score")
    ax.set_title("Retrieval Performance: Baseline vs TrustRAG", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "retrieval_comparison.png", dpi=180)
    plt.close()


def _chart_hallucination_reduction(summary: pd.DataFrame) -> None:
    """Bar chart showing hallucination rate reduction."""
    configs = summary["config"].tolist()
    rates = summary["hallucination_rate"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(configs, rates, color=[COLORS.get(c, "gray") for c in configs],
                  edgecolor="white", linewidth=0.5, width=0.5)

    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.1%}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    # Calculate and show reduction percentage
    if len(rates) == 2 and rates[0] > 0:
        reduction = (rates[0] - rates[1]) / rates[0] * 100
        ax.annotate(
            f"↓ {reduction:.0f}% reduction",
            xy=(1, rates[1]), xytext=(1.3, max(rates) * 0.7),
            fontsize=11, fontweight="bold", color="#2d3436",
            arrowprops=dict(arrowstyle="->", color="#2d3436", lw=1.5),
        )

    ax.set_ylabel("Hallucination Rate")
    ax.set_title("Hallucination Rate: NLI + Self-Correction Impact", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(rates) * 1.4 + 0.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hallucination_reduction.png", dpi=180)
    plt.close()


def _chart_latency_comparison(summary: pd.DataFrame) -> None:
    """Bar chart comparing average query latency."""
    configs = summary["config"].tolist()
    latencies = summary["avg_query_latency_sec"].tolist()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(configs, latencies, color=[COLORS.get(c, "gray") for c in configs],
                  edgecolor="white", linewidth=0.5, width=0.5)

    for bar, val in zip(bars, latencies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_ylabel("Average Query Latency (seconds)")
    ax.set_title("Latency vs Accuracy Tradeoff", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "latency_comparison.png", dpi=180)
    plt.close()


def _chart_radar(summary: pd.DataFrame) -> None:
    """Radar / spider chart comparing multiple dimensions."""
    metrics = ["precision_at_k", "recall_at_k", "f1", "faithfulness", "answer_relevance"]
    labels = ["Precision", "Recall", "F1", "Faithfulness", "Relevance"]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for _, row in summary.iterrows():
        config_name = row["config"]
        values = [row[m] for m in metrics]
        values += values[:1]
        color = COLORS.get(config_name, "gray")
        ax.plot(angles, values, "o-", linewidth=2, label=config_name, color=color)
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_ylim(0, 1)
    ax.set_title("Performance Radar: Baseline vs TrustRAG", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "radar_comparison.png", dpi=180)
    plt.close()


def _chart_summary_table(summary: pd.DataFrame) -> None:
    """Render the summary DataFrame as a clean table image."""
    display_cols = [
        "config", "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
        "exact_match", "f1", "faithfulness", "hallucination_rate",
        "avg_query_latency_sec",
    ]
    col_labels = [
        "Configuration", "P@K", "R@K", "MRR", "nDCG@K",
        "EM", "F1", "Faith.", "Halluc. Rate",
        "Latency (s)",
    ]
    table_data = summary[display_cols].copy()
    numeric_cols = table_data.select_dtypes(include="number").columns
    table_data[numeric_cols] = table_data[numeric_cols].round(3)

    fig, ax = plt.subplots(figsize=(16, 2.5))
    ax.axis("off")
    table = ax.table(
        cellText=table_data.values,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Style header row
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2d3436")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Color the rows
    for i, config_name in enumerate(summary["config"], start=1):
        color = "#ffe0e0" if "Baseline" in config_name else "#d4f5f0"
        for j in range(len(col_labels)):
            table[i, j].set_facecolor(color)

    ax.set_title("A/B Test Summary", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "summary_table.png", dpi=180, bbox_inches="tight")
    plt.close()


def _chart_per_question_f1(detailed: pd.DataFrame) -> None:
    """Show F1 score per question, grouped by config."""
    configs = detailed["config"].unique()
    if len(configs) != 2:
        return

    baseline = detailed[detailed["config"] == configs[0]].reset_index(drop=True)
    trustrag = detailed[detailed["config"] == configs[1]].reset_index(drop=True)

    n = min(len(baseline), len(trustrag))
    x = np.arange(n)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - 0.2, baseline["f1"].values[:n], 0.4, label=configs[0],
           color=COLORS.get(configs[0], "C0"), alpha=0.8)
    ax.bar(x + 0.2, trustrag["f1"].values[:n], 0.4, label=configs[1],
           color=COLORS.get(configs[1], "C1"), alpha=0.8)

    ax.set_xlabel("Question Index")
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Question F1 Score Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "per_question_f1.png", dpi=180)
    plt.close()


# ─── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    start = time.perf_counter()
    detailed_df, summary_df = run_ab_test()
    elapsed = time.perf_counter() - start
    print(f"\n  Total experiment time: {elapsed/60:.1f} minutes")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print(f"\n  Files generated:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"    - {f.name}")
