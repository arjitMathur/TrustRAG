from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedDocument:
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


@dataclass
class RagAnswer:
    question: str
    answer: str
    mode: str
    confidence: float
    retrieval_similarity: float
    answer_similarity: float
    hallucination_flag: bool
    retrieved_docs: list[RetrievedDocument]
    answer_source: str = "rag"
    is_grounded: bool = True
    diagnostics: dict = field(default_factory=dict)
    # Query-context relevance check (new trust signal)
    query_context_sim: float = 0.0
    retrieval_verdict: str = "unchecked"  # "low_context_relevance" | "possible_hallucination" | "valid"
