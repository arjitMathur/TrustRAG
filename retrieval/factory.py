from __future__ import annotations

from models.embeddings import EmbeddingModel
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from utils.schema import Document


def build_retriever(config: dict, docs: list[Document], embedder: EmbeddingModel):
    retrieval_cfg = config["retrieval"]
    method = retrieval_cfg["method"].lower()
    bm25 = BM25Retriever(docs)
    dense = DenseRetriever(
        docs,
        embedder,
        vector_db=retrieval_cfg.get("vector_db", "chroma"),
        vector_db_path=retrieval_cfg.get("vector_db_path"),
    )
    if method == "bm25":
        return bm25
    if method == "dense":
        return dense
    if method == "hybrid":
        return HybridRetriever(docs, bm25, dense, dense_weight=retrieval_cfg.get("hybrid_dense_weight", 0.6))
    raise ValueError(f"Unknown retrieval method: {method}")
