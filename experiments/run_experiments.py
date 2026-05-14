from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from evaluation.evaluator import evaluate_qa, summarize
from models.embeddings import EmbeddingModel
from models.llm import LLMGenerator
from models.trust import TrustAwareResponder
from retrieval.factory import build_retriever
from utils.config import deep_update, load_config
from utils.document_loader import chunk_documents, load_documents


def run(config_path: str = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    base_config = load_config(config_path)
    output_dir = Path(base_config["experiments"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_docs = load_documents(base_config["data"]["documents_path"])
    chunks = chunk_documents(
        raw_docs,
        base_config["data"]["chunk_size"],
        base_config["data"]["chunk_overlap"],
        chunk_unit=base_config["data"].get("chunk_unit", "tokens"),
        chunk_strategy=base_config["data"].get("chunk_strategy"),
    )
    qa_path = base_config["data"]["dataset_path"]
    qa = pd.read_csv(qa_path)
    eval_limit = base_config["experiments"].get("eval_limit")
    if eval_limit:
        qa = qa.head(int(eval_limit))
    embedder = EmbeddingModel(
        base_config["embedding"]["model_name"],
        base_config["embedding"].get("fallback_dim", 384),
        base_config["embedding"].get("allow_download", False),
    )
    generator = LLMGenerator(base_config, eval_mode=True)

    all_rows = []
    for method in base_config["experiments"]["retrieval_methods"]:
        for vector_db in base_config["experiments"]["vector_dbs"]:
            if method == "bm25" and vector_db != base_config["experiments"]["vector_dbs"][0]:
                continue
            for response_mode in base_config["experiments"]["response_modes"]:
                config = deep_update(
                    base_config,
                    {"retrieval": {"method": method, "vector_db": vector_db}, "trust": {"response_mode": response_mode}},
                )
                start = time.perf_counter()
                retriever = build_retriever(config, chunks, embedder)
                build_latency = time.perf_counter() - start
                responder = TrustAwareResponder(config, embedder, generator)

                start = time.perf_counter()
                results = evaluate_qa(qa, retriever, responder, embedder, config["retrieval"]["top_k"])
                query_latency = (time.perf_counter() - start) / max(1, len(qa))
                results["retrieval_method"] = method
                results["vector_db"] = vector_db if method != "bm25" else "none"
                results["configured_response_mode"] = response_mode
                results["trust_layer_enabled"] = response_mode == "adaptive"
                results["build_latency_sec"] = build_latency
                results["query_latency_sec"] = query_latency
                all_rows.append(results)
                print(f"Finished method={method} vector_db={vector_db} mode={response_mode}")

    detailed = pd.concat(all_rows, ignore_index=True)
    summary = summarize(detailed, ["retrieval_method", "vector_db", "configured_response_mode", "trust_layer_enabled"])
    latency = detailed.groupby(["retrieval_method", "vector_db", "configured_response_mode"])[
        ["build_latency_sec", "query_latency_sec"]
    ].mean().reset_index()
    summary = summary.merge(latency, on=["retrieval_method", "vector_db", "configured_response_mode"])
    diagnostics = (
        detailed.groupby(["retrieval_method", "vector_db", "configured_response_mode"])
        .agg(
            embedding_backend=("embedding_backend", _mode_value),
            embedding_fallback_rate=("embedding_fallback_used", "mean"),
            vector_db_actual=("vector_db_actual", _mode_value),
            vector_db_fallback_rate=("vector_db_fallback_used", "mean"),
            llm_provider_actual=("llm_provider_actual", _mode_value),
            llm_fallback_rate=("llm_fallback_used", "mean"),
        )
        .reset_index()
    )
    summary = summary.merge(diagnostics, on=["retrieval_method", "vector_db", "configured_response_mode"])

    detailed.to_csv(output_dir / "detailed_results.csv", index=False)
    summary.to_csv(output_dir / "summary_results.csv", index=False)
    _plot_results(summary, output_dir)
    return detailed, summary


def _plot_results(summary: pd.DataFrame, output_dir: Path) -> None:
    label = summary["retrieval_method"] + "/" + summary["vector_db"] + "/" + summary["configured_response_mode"]

    _bar_plot(label, summary["answer_relevance"], "Answer Relevance", output_dir / "accuracy_comparison.png")
    _bar_plot(label, summary["hallucination_rate"], "Hallucination Rate", output_dir / "hallucination_rate.png")
    _bar_plot(label, summary["query_latency_sec"], "Mean Query Latency (s)", output_dir / "latency_comparison.png")
    _grouped_metric_plot(
        summary,
        ["precision_at_k", "recall_at_k"],
        "Retrieval Performance (Precision & Recall)",
        output_dir / "retrieval_performance.png",
    )
    _grouped_metric_plot(
        summary,
        ["exact_match", "f1", "faithfulness"],
        "SQuAD Answer Metrics",
        output_dir / "squad_answer_metrics.png",
    )
    _summary_table(summary, output_dir / "summary_table.png")


def _bar_plot(labels, values, title: str, path: Path) -> None:
    plt.figure(figsize=(12, 5))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=70, ha="right", fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _grouped_metric_plot(summary: pd.DataFrame, metrics: list[str], title: str, path: Path) -> None:
    labels = summary["retrieval_method"] + "/" + summary["vector_db"] + "/" + summary["configured_response_mode"]
    x = range(len(labels))
    width = 0.8 / max(1, len(metrics))
    plt.figure(figsize=(12, 5))
    for metric_index, metric in enumerate(metrics):
        offsets = [item + (metric_index - (len(metrics) - 1) / 2) * width for item in x]
        plt.bar(offsets, summary[metric], width=width, label=metric)
    plt.xticks(list(x), labels, rotation=70, ha="right", fontsize=8)
    plt.ylim(0, 1)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _summary_table(summary: pd.DataFrame, path: Path) -> None:
    columns = [
        "retrieval_method",
        "vector_db",
        "configured_response_mode",
        "precision_at_k",
        "recall_at_k",
        "exact_match",
        "f1",
        "faithfulness",
        "hallucination_rate",
        "vector_db_actual",
        "llm_provider_actual",
    ]
    table_data = summary[columns].copy()
    numeric_cols = table_data.select_dtypes(include="number").columns
    table_data[numeric_cols] = table_data[numeric_cols].round(3)
    height = max(2.8, 0.35 * len(table_data) + 1.2)
    fig, ax = plt.subplots(figsize=(14, height))
    ax.axis("off")
    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _mode_value(series: pd.Series):
    mode = series.dropna().mode()
    return mode.iloc[0] if not mode.empty else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TrustRAG experiments")
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _, summary_df = run(args.config)
    print(summary_df.round(3).to_string(index=False))
