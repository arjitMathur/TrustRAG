from __future__ import annotations

from models.embeddings import EmbeddingModel
from retrieval.vectorstores import build_vector_store, vector_store_diagnostics
from utils.schema import Document, RetrievedDocument


class DenseRetriever:
    def __init__(
        self,
        docs: list[Document],
        embedder: EmbeddingModel,
        vector_db: str = "chroma",
        vector_db_path: str | None = None,
    ):
        self.embedder = embedder
        self.docs = docs
        self.vectors = embedder.encode([doc.text for doc in docs])
        self.store = build_vector_store(vector_db, docs, self.vectors, persist_dir=vector_db_path)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        query_vector = self.embedder.encode([query])[0]
        return self.store.search(query_vector, top_k)

    def search_by_vector(self, query_vector, top_k: int = 3) -> list[RetrievedDocument]:
        """Search using a pre-computed query embedding (used by HyDE)."""
        return self.store.search(query_vector, top_k)

    def diagnostics(self) -> dict:
        return vector_store_diagnostics(self.store)
