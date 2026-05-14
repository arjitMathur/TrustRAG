from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

# Force HuggingFace models to be saved locally inside the project folder
os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / ".hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from typing import Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from main import apply_reranking, build_pipeline
from utils.config import deep_update, load_config


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"
STATIC_DIR = ROOT / "web" / "static"

app = FastAPI(title="TrustRAG Web App", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    embedding_allow_download: bool = True
    chat_mode: Literal["rag_only", "llm_only", "auto"] = "auto"
    retrieval_method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    vector_db: Literal["chroma", "faiss", "memory"] = "chroma"
    response_mode: Literal["generative", "extractive", "adaptive"] = "adaptive"
    provider: Literal["ollama", "local", "openai"] = "ollama"
    ollama_model: str = "llama3.2"
    top_k: int = Field(default=3, ge=1, le=10)
    threshold: float = Field(default=0.52, ge=0.0, le=1.0)
    # Chunking & re-ranking
    chunk_strategy: Literal["fixed", "recursive"] = "recursive"
    rerank: bool = False
    rerank_method: Literal["cosine", "mmr", "cross_encoder"] = "cosine"
    # Novelties
    hyde: bool = False
    hyde_mode: str = "auto"     # standard | multi_perspective | reverse | auto
    enable_nli: bool = False
    enable_self_correction: bool = False


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/config")
def get_config() -> dict:
    config = load_config(CONFIG_PATH)
    return {
        "documents_path": config["data"]["documents_path"],
        "dataset_path": config["data"].get("dataset_path"),
        "retrieval": config["retrieval"],
        "generation": config["generation"],
        "trust": config["trust"],
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/reload")
def reload_pipeline() -> dict:
    before = _get_pipeline.cache_info()
    _get_pipeline.cache_clear()
    return {
        "status": "reloaded",
        "cleared_cached_pipelines": before.currsize,
    }


@app.post("/api/ask")
def ask_question(request: AskRequest) -> dict:
    config = _request_config(request)
    retriever, responder, embedder = _get_pipeline(_cache_key(request))

    # HyDE: latency-aware hypothetical document embedding for dense retrieval
    hyde_embedding = None
    if config["retrieval"].get("hyde", False):
        from retrieval.hyde import resolve_hyde_embedding
        hyde_embedding = resolve_hyde_embedding(
            request.question,
            responder.generator,
            embedder,
            hyde_mode=config["retrieval"].get("hyde_mode", "auto"),
            num_perspectives=config["retrieval"].get("hyde_num_perspectives", 3),
        )

    # Retrieve with optional HyDE embedding
    if hyde_embedding is not None and hasattr(retriever, "search"):
        try:
            retrieved = retriever.search(request.question, request.top_k, hyde_embedding=hyde_embedding)
        except TypeError:
            retrieved = retriever.search(request.question, request.top_k)
    else:
        retrieved = retriever.search(request.question, request.top_k)

    # Apply re-ranking if enabled
    retrieved = apply_reranking(config, request.question, retrieved, embedder)
    answer = responder.answer(request.question, retrieved)
    return {
        "question": answer.question,
        "answer": answer.answer,
        "mode": answer.mode,
        "confidence": round(answer.confidence, 4),
        "retrieval_similarity": round(answer.retrieval_similarity, 4),
        "answer_similarity": round(answer.answer_similarity, 4),
        "query_context_sim": round(answer.query_context_sim, 4),
        "retrieval_verdict": answer.retrieval_verdict,
        "hallucination_flag": answer.hallucination_flag,
        "answer_source": answer.answer_source,
        "is_grounded": answer.is_grounded,
        "diagnostics": {
            **answer.diagnostics,
            **_retriever_diagnostics(retriever),
            "chunk_strategy": config["data"].get("chunk_strategy", "recursive"),
            "rerank_enabled": config["retrieval"].get("rerank", False),
        },
        "settings": {
            "embedding_allow_download": config["embedding"].get("allow_download", False),
            "chat_mode": config["trust"]["chat_mode"],
            "retrieval_method": config["retrieval"]["method"],
            "vector_db": config["retrieval"]["vector_db"],
            "response_mode": config["trust"]["response_mode"],
            "provider": config["generation"]["provider"],
            "ollama_model": config["generation"].get("ollama_model"),
            "top_k": config["retrieval"]["top_k"],
            "threshold": config["trust"]["threshold"],
            "chunk_strategy": config["data"].get("chunk_strategy", "recursive"),
            "rerank": config["retrieval"].get("rerank", False),
        },
        "evidence": [
            {
                "rank": index,
                "score": round(doc.score, 4),
                "source": doc.metadata.get("source", "unknown"),
                "metadata": doc.metadata,
                "text": doc.text,
            }
            for index, doc in enumerate(answer.retrieved_docs, start=1)
        ],
    }


def _request_config(request: AskRequest) -> dict:
    base = load_config(CONFIG_PATH)
    return deep_update(
        base,
        {
            "data": {
                "chunk_strategy": request.chunk_strategy,
            },
            "embedding": {
                "allow_download": request.embedding_allow_download,
            },
            "retrieval": {
                "method": request.retrieval_method,
                "vector_db": request.vector_db,
                "top_k": request.top_k,
                "rerank": request.rerank,
                "rerank_method": request.rerank_method,
                "hyde": request.hyde,
                "hyde_mode": request.hyde_mode,
            },
            "generation": {
                "provider": request.provider,
                "ollama_model": request.ollama_model.strip() or "llama3.2",
            },
            "trust": {
                "chat_mode": request.chat_mode,
                "response_mode": request.response_mode,
                "threshold": request.threshold,
                "llm_fallback_threshold": request.threshold,
                "enable_nli": request.enable_nli,
                "enable_self_correction": request.enable_self_correction,
            },
        },
    )


def _cache_key(request: AskRequest) -> tuple:
    model = request.ollama_model.strip() or "llama3.2"
    return (
        request.embedding_allow_download,
        request.chat_mode,
        request.retrieval_method,
        request.vector_db,
        request.response_mode,
        request.provider,
        model,
        request.top_k,
        request.threshold,
        request.chunk_strategy,
        request.rerank,
        request.rerank_method,
        request.hyde,
        request.hyde_mode,
        request.enable_nli,
        request.enable_self_correction,
    )


@lru_cache(maxsize=24)
def _get_pipeline(cache_key: tuple):
    (
        embedding_allow_download, chat_mode, retrieval_method, vector_db,
        response_mode, provider, ollama_model, top_k, threshold,
        chunk_strategy, rerank_enabled, rerank_method, hyde_enabled,
        hyde_mode, enable_nli, enable_self_correction,
    ) = cache_key
    base = load_config(CONFIG_PATH)
    config = deep_update(
        base,
        {
            "data": {"chunk_strategy": chunk_strategy},
            "embedding": {"allow_download": embedding_allow_download},
            "retrieval": {
                "method": retrieval_method, "vector_db": vector_db, "top_k": top_k,
                "rerank": rerank_enabled, "rerank_method": rerank_method,
                "hyde": hyde_enabled,
                "hyde_mode": hyde_mode,
            },
            "generation": {"provider": provider, "ollama_model": ollama_model},
            "trust": {
                "chat_mode": chat_mode,
                "response_mode": response_mode,
                "threshold": threshold,
                "llm_fallback_threshold": threshold,
                "enable_nli": enable_nli,
                "enable_self_correction": enable_self_correction,
            },
        },
    )
    return build_pipeline(config)


def _retriever_diagnostics(retriever) -> dict:
    if hasattr(retriever, "diagnostics"):
        return retriever.diagnostics()
    return {}
