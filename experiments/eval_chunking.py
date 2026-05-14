"""Chunking & Re-ranking Evaluation Pipeline.

Compares three configurations on the same QA dataset:

  1. Fixed chunking  (no rerank)
  2. Recursive chunking  (no rerank)
  3. Recursive chunking + re-rank

Metrics:
  - Hit@K:  does the correct context appear in the top-K retrieved chunks?
  - Mean similarity:  average cosine score of top-K chunks vs query
  - Qualitative:  prints top-3 chunks for each question

Usage:
    cd D:\\NLP\\project
    python experiments/eval_chunking.py --config config.yaml --limit 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from models.embeddings import EmbeddingModel
from retrieval.factory import build_retriever
from retrieval.reranker import rerank
from utils.config import deep_update, load_config
from utils.document_loader import chunk_fixed, chunk_recursive, load_documents


# ─── Metrics ─────────────────────────────────────────────────────────────────


def hit_at_k(retrieved_texts: list[str], ground_context: str, k: int) -> float:
    """1.0 if the ground-truth context overlaps with any top-K chunk, else 0.0.

    We use token overlap ≥ 45% as the relevance threshold — same definition
    used in the main evaluation pipeline.
    """
    for text in retrieved_texts[:k]:
        if _is_relevant(text, ground_context):
            return 1.0
    return 0.0


def mean_similarity(scores: list[float]) -> float:
    """Average retrieval similarity score across top-K chunks."""
    return sum(scores) / len(scores) if scores else 0.0


def _is_relevant(text: str, ground_context: str) -> bool:
    """Check if a retrieved chunk is relevant to the ground-truth context."""
    text_norm = _normalize(text)
    context_norm = _normalize(ground_context)
    if context_norm in text_norm or text_norm in context_norm:
        return True
    context_terms = set(context_norm.split())
    text_terms = set(text_norm.split())
    return len(context_terms & text_terms) / max(1, len(context_terms)) >= 0.45


def _normalize(text: str) -> str:
    import re
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ─── Configurations ──────────────────────────────────────────────────────────


CONFIGS = [
    {"label": "fixed",              "chunk_strategy": "fixed",     "rerank": False},
    {"label": "recursive",          "chunk_strategy": "recursive", "rerank": False},
    {"label": "recursive+rerank",   "chunk_strategy": "recursive", "rerank": True},
]


# ─── Runner ──────────────────────────────────────────────────────────────────


def run_evaluation(config_path: str = "config.yaml", limit: int | None = 20) -> pd.DataFrame:
    base_config = load_config(config_path)
    top_k = base_config["retrieval"]["top_k"]

    # Load QA data
    qa_path = base_config["data"]["dataset_path"]
    qa = pd.read_csv(qa_path)
    if limit:
        qa = qa.head(limit)
    print(f"Loaded {len(qa)} QA rows from {qa_path}")

    # Load raw documents once
    raw_docs = load_documents(base_config["data"]["documents_path"])
    print(f"Loaded {len(raw_docs)} raw document sections")

    # Shared embedding model
    embedder = EmbeddingModel(
        base_config["embedding"]["model_name"],
        base_config["embedding"].get("fallback_dim", 384),
        base_config["embedding"].get("allow_download", False),
    )
    print(f"Embedding backend: {embedder.backend}")

    all_results = []

    for cfg in CONFIGS:
        label = cfg["label"]
        print(f"\n{'='*60}")
        print(f"  Config: {label}")
        print(f"{'='*60}")

        # Chunk documents with the selected strategy
        chunk_size = base_config["data"]["chunk_size"]
        chunk_overlap = base_config["data"]["chunk_overlap"]

        start = time.perf_counter()
        if cfg["chunk_strategy"] == "fixed":
            chunks = chunk_fixed(raw_docs, chunk_size, chunk_overlap)
        else:
            chunks = chunk_recursive(raw_docs, chunk_size, chunk_overlap)
        chunk_time = time.perf_counter() - start

        print(f"  Chunks produced: {len(chunks)}  ({chunk_time:.3f}s)")

        # Build retriever
        retrieval_config = deep_update(base_config, {
            "data": {"chunk_strategy": cfg["chunk_strategy"]},
            "retrieval": {"rerank": cfg["rerank"]},
        })
        retriever = build_retriever(retrieval_config, chunks, embedder)

        # Evaluate each question
        hits = []
        sims = []
        for row_idx, (_, row) in enumerate(qa.iterrows()):
            question = row["question"]
            ground_context = row["context"]

            # Retrieve
            retrieved = retriever.search(question, top_k)

            # Optionally re-rank
            if cfg["rerank"]:
                retrieved = rerank(question, retrieved, embedder, top_n=top_k)

            retrieved_texts = [doc.text for doc in retrieved]
            retrieved_scores = [doc.score for doc in retrieved]

            hit = hit_at_k(retrieved_texts, ground_context, top_k)
            sim = mean_similarity(retrieved_scores)
            hits.append(hit)
            sims.append(sim)

            # Print qualitative output for first 3 questions
            if row_idx < 3:
                print(f"\n  Q{row_idx+1}: {question[:100]}...")
                for i, doc in enumerate(retrieved[:3], 1):
                    print(f"    [{i}] score={doc.score:.4f}  text={doc.text[:120]}...")
                print(f"    Hit@{top_k}: {'YES' if hit else 'NO'}  MeanSim: {sim:.4f}")

        avg_hit = sum(hits) / len(hits) if hits else 0
        avg_sim = sum(sims) / len(sims) if sims else 0

        all_results.append({
            "config": label,
            "chunk_strategy": cfg["chunk_strategy"],
            "rerank": cfg["rerank"],
            "num_chunks": len(chunks),
            f"hit_at_{top_k}": round(avg_hit, 4),
            "mean_similarity": round(avg_sim, 4),
            "chunk_time_sec": round(chunk_time, 4),
        })

        print(f"\n  -- Summary: Hit@{top_k}={avg_hit:.3f}  MeanSim={avg_sim:.3f}  Chunks={len(chunks)}")

    # Final comparison table
    results_df = pd.DataFrame(all_results)
    print(f"\n{'='*60}")
    print("  FINAL COMPARISON")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))

    # Save to CSV
    output_dir = Path(base_config["experiments"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "chunking_comparison.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    return results_df


# ─── CLI ─────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate chunking strategies and re-ranking")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--limit", type=int, default=20, help="Max QA rows to evaluate (0 = all)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args.config, args.limit or None)
