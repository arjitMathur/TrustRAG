from __future__ import annotations

import math
import re

from models.embeddings import EmbeddingModel
from utils.schema import RetrievedDocument


def precision_at_k(retrieved: list[RetrievedDocument], ground_context: str, k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    relevant = sum(1 for doc in top if _is_relevant(doc.text, ground_context))
    return relevant / len(top)


def recall_at_k(retrieved: list[RetrievedDocument], ground_context: str, k: int) -> float:
    top = retrieved[:k]
    return 1.0 if any(_is_relevant(doc.text, ground_context) for doc in top) else 0.0


def answer_relevance(answer: str, ground_truth: str, embedder: EmbeddingModel) -> float:
    return embedder.similarity(answer, ground_truth)


def faithfulness(answer: str, context: str, embedder: EmbeddingModel) -> float:
    return embedder.similarity(answer, context)


def exact_match(answer: str, ground_truth: str) -> float:
    return float(_normalize(answer) == _normalize(ground_truth))


def f1_score(answer: str, ground_truth: str) -> float:
    pred = _normalize(answer).split()
    gold = _normalize(ground_truth).split()
    common = set(pred) & set(gold)
    if not pred or not gold or not common:
        return 0.0
    precision = len(common) / len(pred)
    recall = len(common) / len(gold)
    return 2 * precision * recall / (precision + recall)


def mrr(retrieved: list[RetrievedDocument], ground_context: str, k: int) -> float:
    """Mean Reciprocal Rank: 1 / rank of the first relevant document."""
    for i, doc in enumerate(retrieved[:k], start=1):
        if _is_relevant(doc.text, ground_context):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[RetrievedDocument], ground_context: str, k: int) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = 1.0 if _is_relevant(doc.text, ground_context) else 0.0
        dcg += rel / math.log2(i + 1)
    # Ideal DCG: assume all K slots are relevant
    ideal_dcg = sum(1.0 / math.log2(i + 1) for i in range(1, k + 1))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def _is_relevant(text: str, ground_context: str) -> bool:
    text_norm = _normalize(text)
    context_norm = _normalize(ground_context)
    if context_norm in text_norm or text_norm in context_norm:
        return True
    context_terms = set(context_norm.split())
    text_terms = set(text_norm.split())
    return len(context_terms & text_terms) / max(1, len(context_terms)) >= 0.45


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
