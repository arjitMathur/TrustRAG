"""HyDE: Hypothetical Document Embeddings (Gao et al., 2022).

Instead of embedding the short user question for dense retrieval, we ask
the LLM to generate a *hypothetical answer* — a fake passage that would
answer the question.  We then embed that hypothetical passage and use its
embedding to search the vector store.

Why it works:
  Questions and answers live in different regions of embedding space.
  Questions are short and interrogative; real answer passages are long and
  declarative.  A hypothetical answer, even if factually wrong, has the
  right vocabulary, structure, and topic — which is all the embedding model
  needs to find the real answer in the vector store.

Key design for TrustRAG:
  HyDE is applied ONLY to the dense retriever.  BM25 still uses the
  original query, because BM25 relies on exact keyword matching and a
  long hypothetical answer introduces too many generic words.

TrustRAG extends standard HyDE with three additional strategies:

  1. **Multi-Perspective HyDE** — generates multiple hypothetical answers
     from different angles (factual, analytical, contextual) and averages
     their embeddings for broader recall on complex queries.

  2. **Reverse HyDE (Doc2Query)** — at *index time*, generates synthetic
     questions that each chunk could answer.  These are appended to the
     chunk text before embedding, so user queries match against
     question-shaped text (question ↔ question) instead of
     question ↔ passage.  Zero query-time latency.

  3. **Latency-Aware Router** — a deterministic heuristic that classifies
     incoming queries as "simple" or "complex" and automatically picks
     the best HyDE strategy without any LLM call.

Usage:
  Enabled via ``config.yaml``::

     retrieval:
       hyde: true
       hyde_mode: auto  # standard | multi_perspective | reverse | auto
"""

from __future__ import annotations

import re

import numpy as np

from utils.schema import Document


# ─── Query Complexity Classifier ────────────────────────────────────────────
#
# Deterministic heuristic (no LLM call) that classifies a query as
# "simple" or "complex".  Used by the latency-aware router to decide
# whether single-perspective HyDE (fast) or multi-perspective HyDE
# (slower but higher recall) should be used.


def classify_query_complexity(question: str) -> str:
    """Classify query as 'simple' or 'complex' using deterministic heuristics.

    Simple queries: short, contain named entities, direct factual questions.
    Complex queries: long, abstract, multi-part, comparative.

    Returns 'simple' or 'complex'.
    """
    words = question.split()
    has_named_entity = bool(re.search(r"\b[A-Z][a-z]{2,}", question))
    comparison_keywords = [
        "compare", "difference", "versus", "vs", "between",
        "how does", "relate", "impact", "affect", "influence",
        "explain", "describe", "discuss", "analyze", "evaluate",
    ]
    has_comparison = any(kw in question.lower() for kw in comparison_keywords)
    is_multi_part = "and" in question.lower() and "?" in question

    if len(words) <= 10 and has_named_entity and not has_comparison:
        return "simple"
    if has_comparison or is_multi_part or len(words) > 15:
        return "complex"
    return "simple"


# ─── Standard HyDE (Single Perspective) ─────────────────────────────────────


def generate_hyde_embedding(
    question: str,
    generator,
    embedder,
) -> np.ndarray | None:
    """Generate a hypothetical answer and return its embedding.

    Returns None if the LLM fails to produce a response, allowing the
    caller to fall back to the standard query embedding.
    """
    prompt = (
        "Write a short factual passage (2-3 sentences) that directly "
        "answers the following question. Do not repeat the question. "
        "Do not say 'I don't know'. Just write the passage.\n\n"
        f"Question: {question}\nPassage:"
    )
    try:
        hypothetical_doc = generator.generate_with_raw_prompt(prompt)
        if not hypothetical_doc or not hypothetical_doc.strip():
            return None
        # Embed the hypothetical document (NOT the original question)
        return embedder.encode([hypothetical_doc])[0]
    except Exception:
        return None


# ─── Multi-Perspective HyDE ─────────────────────────────────────────────────
#
# Generates multiple hypothetical answers from different angles (factual,
# analytical, contextual), embeds each one, and averages the embeddings
# into a single "multi-perspective" query vector.
#
# This covers a broader region of the embedding space, pulling in evidence
# that a single-perspective HyDE would miss — particularly useful for
# vague or multi-faceted queries.


def generate_multi_perspective_hyde(
    question: str,
    generator,
    embedder,
    num_perspectives: int = 3,
) -> np.ndarray | None:
    """Generate multiple hypothetical answers from different perspectives.

    Each perspective uses a different prompt style (factual, analytical,
    contextual).  All successful hypothetical documents are embedded and
    their vectors are averaged into a single query embedding.

    Falls back to standard single-perspective HyDE if fewer than 2
    perspectives produce usable output.
    """
    perspective_prompts = [
        (
            "Write a short factual passage (2-3 sentences) that directly "
            "answers the following question. Focus on concrete facts, names, "
            "dates, and numbers.\n\n"
            f"Question: {question}\nPassage:"
        ),
        (
            "Write a short analytical passage (2-3 sentences) that answers "
            "the following question. Focus on causes, reasons, and "
            "explanations.\n\n"
            f"Question: {question}\nPassage:"
        ),
        (
            "Write a short contextual passage (2-3 sentences) that answers "
            "the following question. Focus on background details, related "
            "events, and broader context.\n\n"
            f"Question: {question}\nPassage:"
        ),
    ]

    # Use only as many perspectives as requested
    prompts_to_use = perspective_prompts[:num_perspectives]
    embeddings = []

    for prompt in prompts_to_use:
        try:
            hypothetical_doc = generator.generate_with_raw_prompt(prompt)
            if hypothetical_doc and hypothetical_doc.strip():
                vec = embedder.encode([hypothetical_doc])[0]
                embeddings.append(vec)
        except Exception:
            continue

    if len(embeddings) < 2:
        # Not enough perspectives succeeded — fall back to standard HyDE
        return generate_hyde_embedding(question, generator, embedder)

    # Average all perspective embeddings and L2-normalize
    averaged = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(averaged)
    if norm > 1e-12:
        averaged = averaged / norm
    return averaged


# ─── Reverse HyDE / Doc2Query ───────────────────────────────────────────────
#
# At *index time* (during document reload), generates synthetic questions
# for each chunk.  These questions are appended to the chunk text before
# embedding, so the vector database stores question-shaped text alongside
# the original passage.
#
# At query time, the user's real question naturally has high cosine
# similarity with these pre-generated questions (question ↔ question
# matching), dramatically improving retrieval accuracy with zero
# additional query-time latency.


def generate_doc2query(
    chunks: list[Document],
    generator,
    num_queries: int = 3,
) -> list[Document]:
    """Generate synthetic questions for each chunk and append them to the text.

    For each chunk, the LLM generates ``num_queries`` diverse questions
    that the chunk could answer.  These questions are stored in metadata
    and appended to the chunk text so they are included in the embedding.

    This is a pre-computation step that runs at index time (document reload),
    adding zero latency at query time.
    """
    enriched: list[Document] = []
    for chunk in chunks:
        prompt = (
            f"Read the following passage and generate {num_queries} diverse "
            "questions that this passage could answer. Return ONLY the "
            "questions, one per line. Do not number them. Do not add any "
            "other text.\n\n"
            f"Passage: {chunk.text}\nQuestions:"
        )
        try:
            response = generator.generate_with_raw_prompt(prompt)
            if response and response.strip():
                # Parse questions: split by newline, filter empty lines
                questions = [
                    q.strip().lstrip("0123456789.-) ")
                    for q in response.strip().split("\n")
                    if q.strip() and len(q.strip()) > 5
                ][:num_queries]  # Keep only the requested number
            else:
                questions = []
        except Exception:
            questions = []

        # Append generated questions to the chunk text for embedding
        metadata = dict(chunk.metadata)
        metadata["doc2query"] = questions
        if questions:
            enriched_text = chunk.text + " " + " ".join(questions)
        else:
            enriched_text = chunk.text
        enriched.append(Document(text=enriched_text, metadata=metadata))
    return enriched


# ─── Latency-Aware HyDE Router ──────────────────────────────────────────────
#
# Deterministic routing function that picks the best HyDE strategy based
# on the hyde_mode setting and query complexity.  Uses NO LLM calls for
# the routing decision itself — only pure Python heuristics.


def resolve_hyde_embedding(
    question: str,
    generator,
    embedder,
    hyde_mode: str = "auto",
    num_perspectives: int = 3,
) -> np.ndarray | None:
    """Latency-aware HyDE router.

    Selects the optimal HyDE strategy based on the configured mode:

    - ``'standard'``:          Single hypothetical document (original HyDE).
    - ``'multi_perspective'``: Multiple perspectives averaged.
    - ``'reverse'``:           No query-time HyDE; relies on Doc2Query
                               pre-computation at index time.
    - ``'auto'``:              Classify query complexity and pick the best:
                               simple → standard, complex → multi-perspective.

    Returns an embedding vector, or None if no query-time HyDE is needed.
    """
    if hyde_mode == "reverse":
        # Reverse HyDE was applied at index time — no query-time work needed
        return None

    if hyde_mode == "standard":
        return generate_hyde_embedding(question, generator, embedder)

    if hyde_mode == "multi_perspective":
        return generate_multi_perspective_hyde(
            question, generator, embedder, num_perspectives
        )

    # Auto mode: route based on query complexity
    complexity = classify_query_complexity(question)
    if complexity == "simple":
        return generate_hyde_embedding(question, generator, embedder)
    else:
        return generate_multi_perspective_hyde(
            question, generator, embedder, num_perspectives
        )
