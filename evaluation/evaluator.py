from __future__ import annotations

import pandas as pd

from evaluation.metrics import (
    answer_relevance,
    exact_match,
    f1_score,
    faithfulness,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from models.embeddings import EmbeddingModel
from models.trust import TrustAwareResponder


def evaluate_qa(rows: pd.DataFrame, retriever, responder: TrustAwareResponder, embedder: EmbeddingModel, top_k: int) -> pd.DataFrame:
    records = []
    for _, row in rows.iterrows():
        question = row["question"]
        retrieved = retriever.search(question, top_k)
        rag_answer = responder.answer(question, retrieved)
        diagnostics = dict(rag_answer.diagnostics)
        if hasattr(retriever, "diagnostics"):
            diagnostics.update(retriever.diagnostics())
        retrieved_context = "\n".join(doc.text for doc in retrieved)
        records.append(
            {
                "question": question,
                "answer": rag_answer.answer,
                "mode": rag_answer.mode,
                "confidence": rag_answer.confidence,
                "retrieval_similarity": rag_answer.retrieval_similarity,
                "answer_similarity": rag_answer.answer_similarity,
                "hallucination_flag": rag_answer.hallucination_flag,
                "answer_source": rag_answer.answer_source,
                "is_grounded": rag_answer.is_grounded,
                "route": diagnostics.get("route"),
                "embedding_backend": diagnostics.get("embedding_backend"),
                "embedding_fallback_used": diagnostics.get("embedding_fallback_used"),
                "vector_db_actual": diagnostics.get("vector_db_actual"),
                "vector_db_fallback_used": diagnostics.get("vector_db_fallback_used"),
                "llm_provider_actual": diagnostics.get("llm_provider_actual"),
                "llm_model": diagnostics.get("llm_model"),
                "llm_fallback_used": diagnostics.get("llm_fallback_used"),
                "precision_at_k": precision_at_k(retrieved, row["context"], top_k),
                "recall_at_k": recall_at_k(retrieved, row["context"], top_k),
                "answer_relevance": answer_relevance(rag_answer.answer, row["ground_truth"], embedder),
                "faithfulness": faithfulness(rag_answer.answer, retrieved_context, embedder),
                "exact_match": exact_match(rag_answer.answer, row["ground_truth"]),
                "f1": f1_score(rag_answer.answer, row["ground_truth"]),
                "mrr": mrr(retrieved, row["context"], top_k),
                "ndcg_at_k": ndcg_at_k(retrieved, row["context"], top_k),
            }
        )
    return pd.DataFrame(records)


def summarize(results: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metrics = [
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "answer_relevance",
        "faithfulness",
        "hallucination_flag",
        "exact_match",
        "f1",
    ]
    summary = results.groupby(group_cols)[metrics].mean().reset_index()
    return summary.rename(columns={"hallucination_flag": "hallucination_rate"})
