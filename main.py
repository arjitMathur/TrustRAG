from __future__ import annotations

import os
from pathlib import Path

# Force HuggingFace models to be saved locally inside the project folder
os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / ".hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse

from models.embeddings import EmbeddingModel
from models.llm import LLMGenerator
from models.trust import TrustAwareResponder
from retrieval.factory import build_retriever
from retrieval.reranker import rerank, rerank_cross_encoder, rerank_mmr
from utils.config import load_config
from utils.document_loader import chunk_documents, load_documents


def build_pipeline(config: dict, eval_mode: bool = False):
    docs = load_documents(config["data"]["documents_path"])
    chunks = chunk_documents(
        docs,
        config["data"]["chunk_size"],
        config["data"]["chunk_overlap"],
        chunk_unit=config["data"].get("chunk_unit", "tokens"),
        chunk_strategy=config["data"].get("chunk_strategy"),
    )

    # Create the LLM generator early — needed for contextual chunking
    # and Reverse HyDE (Doc2Query) enrichment steps below.
    generator = LLMGenerator(config, eval_mode=eval_mode)

    # ─── Contextual Chunking (index-time enrichment) ─────────────────
    # Prepends an LLM-generated document summary to each chunk before
    # embedding, pulling vectors closer to relevant queries.
    if config["data"].get("contextual_chunking", False):
        from utils.document_loader import contextualize_chunks
        chunks = contextualize_chunks(chunks, generator)

    # ─── Reverse HyDE / Doc2Query (index-time enrichment) ────────────
    # Appends LLM-generated synthetic questions to each chunk before
    # embedding, enabling question↔question matching at search time.
    if config["retrieval"].get("reverse_hyde", False):
        from retrieval.hyde import generate_doc2query
        chunks = generate_doc2query(
            chunks, generator,
            num_queries=config["retrieval"].get("reverse_hyde_num_queries", 3),
        )

    embedder = EmbeddingModel(
        config["embedding"]["model_name"],
        config["embedding"].get("fallback_dim", 384),
        config["embedding"].get("allow_download", False),
    )
    retriever = build_retriever(config, chunks, embedder)
    responder = TrustAwareResponder(config, embedder, generator)
    return retriever, responder, embedder


def apply_reranking(config: dict, query: str, retrieved: list, embedder: EmbeddingModel) -> list:
    """Apply re-ranking if enabled in config.

    Supports three methods via ``retrieval.rerank_method``:
      - ``cosine``         — bi-encoder cosine re-scoring (original)
      - ``mmr``            — Maximal Marginal Relevance (original)
      - ``cross_encoder``  — cross-encoder joint scoring (NEW)

    Falls back to the old ``rerank_mmr`` boolean for backward compatibility.
    """
    retrieval_cfg = config["retrieval"]
    if not retrieval_cfg.get("rerank", False):
        return retrieved

    top_n = retrieval_cfg.get("rerank_top_n", 3)
    method = retrieval_cfg.get("rerank_method", "").lower()

    # NEW: cross-encoder re-ranking
    if method == "cross_encoder":
        model_name = retrieval_cfg.get(
            "cross_encoder_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        return rerank_cross_encoder(query, retrieved, model_name=model_name, top_n=top_n)

    # Backward-compatible: use rerank_mmr boolean if rerank_method is not set
    if method == "mmr" or retrieval_cfg.get("rerank_mmr", False):
        return rerank_mmr(
            query, retrieved, embedder,
            top_n=top_n,
            lambda_param=retrieval_cfg.get("rerank_mmr_lambda", 0.5),
        )
    return rerank(query, retrieved, embedder, top_n=top_n)


def ask(question: str, config_path: str = "config.yaml") -> None:
    config = load_config(config_path)
    retriever, responder, embedder = build_pipeline(config)

    # HyDE: generate hypothetical document embedding for dense retrieval
    hyde_embedding = None
    if config["retrieval"].get("hyde", False):
        from retrieval.hyde import resolve_hyde_embedding
        hyde_embedding = resolve_hyde_embedding(
            question,
            responder.generator,
            embedder,
            hyde_mode=config["retrieval"].get("hyde_mode", "auto"),
            num_perspectives=config["retrieval"].get("hyde_num_perspectives", 3),
        )

    # Retrieve with optional HyDE embedding
    if hyde_embedding is not None:
        try:
            retrieved = retriever.search(question, config["retrieval"]["top_k"], hyde_embedding=hyde_embedding)
        except TypeError:
            # Retriever doesn't support hyde_embedding (e.g. BM25)
            retrieved = retriever.search(question, config["retrieval"]["top_k"])
    else:
        retrieved = retriever.search(question, config["retrieval"]["top_k"])

    retrieved = apply_reranking(config, question, retrieved, embedder)
    answer = responder.answer(question, retrieved)
    diagnostics = dict(answer.diagnostics)
    if hasattr(retriever, "diagnostics"):
        diagnostics.update(retriever.diagnostics())
    print(f"Question: {question}")
    print(f"Mode: {answer.mode}")
    print(f"Answer source: {answer.answer_source}")
    print(f"Confidence: {answer.confidence:.3f}")
    print(f"Hallucination flag: {answer.hallucination_flag}")
    print(f"Answer: {answer.answer}")
    print("\nRuntime diagnostics:")
    for key, value in diagnostics.items():
        if value is not None:
            print(f"- {key}: {value}")
    print("\nTop evidence:")
    for i, doc in enumerate(answer.retrieved_docs, start=1):
        source = doc.metadata.get("source", "unknown")
        print(f"{i}. score={doc.score:.3f} source={source} text={doc.text[:220]}...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustRAG question-answering entrypoint")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--question", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not Path(args.config).exists():
        raise FileNotFoundError(f"Config not found: {args.config}")
    ask(args.question, args.config)
