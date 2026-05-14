from __future__ import annotations

from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from utils.schema import Document, RetrievedDocument


class HybridRetriever:
    def __init__(
        self,
        docs: list[Document],
        bm25: BM25Retriever,
        dense: DenseRetriever,
        dense_weight: float = 0.6,
    ):
        self.docs = docs
        self.bm25 = bm25
        self.dense = dense
        self.dense_weight = dense_weight

    def search(self, query: str, top_k: int = 3, hyde_embedding=None) -> list[RetrievedDocument]:
        pool_size = max(top_k * 4, 10)
        # BM25 always uses the original text query (keyword matching)
        sparse = self.bm25.search(query, pool_size)
        # Dense uses HyDE embedding if provided, otherwise encodes query
        if hyde_embedding is not None:
            dense = self.dense.search_by_vector(hyde_embedding, pool_size)
        else:
            dense = self.dense.search(query, pool_size)
        sparse_norm = _normalize({doc.text: doc.score for doc in sparse})
        dense_norm = _normalize({doc.text: doc.score for doc in dense})
        metadata = {doc.text: doc.metadata for doc in sparse + dense}
        texts = set(sparse_norm) | set(dense_norm)
        scored = []
        for text in texts:
            score = (1 - self.dense_weight) * sparse_norm.get(text, 0.0) + self.dense_weight * dense_norm.get(text, 0.0)
            scored.append(RetrievedDocument(text=text, score=score, metadata=metadata.get(text, {})))
        return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]

    def diagnostics(self) -> dict:
        return self.dense.diagnostics()


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    min_score = min(scores.values())
    if max_score == min_score:
        return {key: 1.0 for key in scores}
    return {key: (value - min_score) / (max_score - min_score) for key, value in scores.items()}
