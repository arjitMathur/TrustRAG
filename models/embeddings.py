from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

import numpy as np


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


@dataclass
class EmbeddingModel:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    fallback_dim: int = 384
    allow_download: bool = False

    def __post_init__(self) -> None:
        self._model = None
        self.backend = "hashing_fallback"
        self.fallback_used = True
        self.load_error = None
        try:
            from sentence_transformers import SentenceTransformer

            allow_download = self.allow_download or os.environ.get("TRUSTRAG_ALLOW_MODEL_DOWNLOAD", "0") == "1"
            if allow_download:
                # Temporarily lift offline restriction for this model load only;
                # cross-encoder / NLI models keep the global offline default.
                _saved = os.environ.pop("HF_HUB_OFFLINE", None)
                try:
                    self._model = SentenceTransformer(self.model_name, local_files_only=False)
                finally:
                    if _saved is not None:
                        os.environ["HF_HUB_OFFLINE"] = _saved
            else:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            self.backend = "sentence_transformers"
            self.fallback_used = False
        except Exception as exc:
            self.load_error = str(exc)
            self._model = None

    def diagnostics(self) -> dict:
        return {
            "embedding_model": self.model_name,
            "embedding_backend": self.backend,
            "embedding_fallback_used": self.fallback_used,
            "embedding_load_error": self.load_error,
        }

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is not None:
            vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return vectors.astype("float32")
        return self._hashing_encode(texts)

    def _hashing_encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.fallback_dim), dtype="float32")
        for row, text in enumerate(texts):
            tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
            for token in tokens:
                digest = hashlib.md5(token.encode("utf-8")).hexdigest()
                idx = int(digest[:8], 16) % self.fallback_dim
                sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
                vectors[row, idx] += sign
        return l2_normalize(vectors)

    def similarity(self, left: str, right: str) -> float:
        vectors = self.encode([left, right])
        return float(np.dot(vectors[0], vectors[1]))
