from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from utils.schema import Document, RetrievedDocument


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(doc.text) for doc in docs]
        self.doc_freq: Counter[str] = Counter()
        for toks in self.tokens:
            self.doc_freq.update(set(toks))
        self.avg_len = float(np.mean([len(t) for t in self.tokens])) if self.tokens else 0.0

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        query_terms = tokenize(query)
        scores = [self._score(query_terms, i) for i in range(len(self.docs))]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedDocument(text=self.docs[i].text, score=float(scores[i]), metadata=self.docs[i].metadata)
            for i in ranked
            if scores[i] > 0
        ]

    def diagnostics(self) -> dict:
        return {
            "vector_db_requested": "none",
            "vector_db_actual": "none",
            "vector_db_fallback_used": False,
            "vector_db_load_error": None,
        }

    def _score(self, query_terms: list[str], doc_idx: int) -> float:
        toks = self.tokens[doc_idx]
        tf = Counter(toks)
        score = 0.0
        n_docs = max(1, len(self.docs))
        doc_len = max(1, len(toks))
        for term in query_terms:
            if term not in tf:
                continue
            df = self.doc_freq.get(term, 0)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf[term] + self.k1 * (1 - self.b + self.b * doc_len / max(self.avg_len, 1))
            score += idf * (tf[term] * (self.k1 + 1)) / denom
        return score
