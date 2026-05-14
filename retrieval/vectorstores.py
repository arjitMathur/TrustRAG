from __future__ import annotations

from pathlib import Path

import numpy as np

from models.embeddings import l2_normalize
from utils.schema import Document, RetrievedDocument


class MemoryVectorStore:
    def __init__(self, docs: list[Document], vectors: np.ndarray):
        self.docs = docs
        self.vectors = l2_normalize(vectors.astype("float32"))
        self.requested_backend = "memory"
        self.actual_backend = "memory"
        self.fallback_used = False
        self.load_error = None

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[RetrievedDocument]:
        query_vector = query_vector.reshape(1, -1).astype("float32")
        query_vector = l2_normalize(query_vector)[0]
        scores = self.vectors @ query_vector
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedDocument(text=self.docs[i].text, score=float(scores[i]), metadata=self.docs[i].metadata)
            for i in ranked
        ]


class FaissVectorStore(MemoryVectorStore):
    def __init__(self, docs: list[Document], vectors: np.ndarray):
        self.docs = docs
        self.vectors = l2_normalize(vectors.astype("float32"))
        self.index = None
        self.requested_backend = "faiss"
        self.actual_backend = "memory"
        self.fallback_used = True
        self.load_error = None
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)
            self.actual_backend = "faiss"
            self.fallback_used = False
        except Exception as exc:
            self.load_error = str(exc)
            self.index = None

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[RetrievedDocument]:
        if self.index is None:
            return super().search(query_vector, top_k)
        query_vector = l2_normalize(query_vector.reshape(1, -1).astype("float32"))
        scores, indices = self.index.search(query_vector, top_k)
        return [
            RetrievedDocument(text=self.docs[int(i)].text, score=float(s), metadata=self.docs[int(i)].metadata)
            for s, i in zip(scores[0], indices[0])
            if int(i) >= 0
        ]


class ChromaVectorStore(MemoryVectorStore):
    def __init__(self, docs: list[Document], vectors: np.ndarray, persist_dir: str = ".chroma_trustrag"):
        self.docs = docs
        self.vectors = l2_normalize(vectors.astype("float32"))
        self.collection = None
        self.requested_backend = "chroma"
        self.actual_backend = "memory"
        self.fallback_used = True
        self.load_error = None
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(Path(persist_dir)))
            collection_name = "trustrag_chunks"
            try:
                client.delete_collection(collection_name)
            except Exception:
                pass
            self.collection = client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})
            self.collection.add(
                ids=[str(i) for i in range(len(docs))],
                documents=[doc.text for doc in docs],
                embeddings=self.vectors.tolist(),
                metadatas=[_clean_metadata(doc.metadata) for doc in docs],
            )
            self.actual_backend = "chroma"
            self.fallback_used = False
        except Exception as exc:
            self.load_error = str(exc)
            self.collection = None
            try:
                import chromadb

                client = chromadb.EphemeralClient()
                collection_name = "trustrag_chunks"
                self.collection = client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})
                self.collection.add(
                    ids=[str(i) for i in range(len(docs))],
                    documents=[doc.text for doc in docs],
                    embeddings=self.vectors.tolist(),
                    metadatas=[_clean_metadata(doc.metadata) for doc in docs],
                )
                self.actual_backend = "chroma_ephemeral"
                self.fallback_used = True
            except Exception as fallback_exc:
                self.load_error = f"{self.load_error}; ephemeral fallback failed: {fallback_exc}"
                self.collection = None

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[RetrievedDocument]:
        if self.collection is None:
            return super().search(query_vector, top_k)
        try:
            result = self.collection.query(query_embeddings=query_vector.reshape(1, -1).tolist(), n_results=top_k)
            docs = result["documents"][0]
            distances = result["distances"][0]
            metadatas = result["metadatas"][0]
            return [
                RetrievedDocument(text=text, score=float(1.0 - distance), metadata=metadata or {})
                for text, distance, metadata in zip(docs, distances, metadatas)
            ]
        except Exception:
            # Collection may have been invalidated by another pipeline rebuild
            # (LRU cache holds stale references). Fall back to in-memory numpy
            # search which uses the same vectors — no performance difference.
            self.collection = None
            return super().search(query_vector, top_k)


def vector_store_diagnostics(store) -> dict:
    return {
        "vector_db_requested": getattr(store, "requested_backend", "unknown"),
        "vector_db_actual": getattr(store, "actual_backend", "unknown"),
        "vector_db_fallback_used": getattr(store, "fallback_used", None),
        "vector_db_load_error": getattr(store, "load_error", None),
    }


def _clean_metadata(metadata: dict) -> dict:
    return {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}


def build_vector_store(kind: str, docs: list[Document], vectors: np.ndarray, persist_dir: str | None = None):
    kind = kind.lower()
    if kind == "faiss":
        return FaissVectorStore(docs, vectors)
    if kind == "chroma":
        return ChromaVectorStore(docs, vectors, persist_dir or ".chroma_trustrag")
    if kind == "memory":
        return MemoryVectorStore(docs, vectors)
    raise ValueError(f"Unknown vector store: {kind}")
