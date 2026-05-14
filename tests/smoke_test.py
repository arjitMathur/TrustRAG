from __future__ import annotations

from pathlib import Path

from main import build_pipeline
from utils.config import load_config


def test_pipeline_smoke() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config.yaml")
    config["data"]["documents_path"] = str(root / config["data"]["documents_path"])
    config["retrieval"]["vector_db"] = "memory"
    config["generation"]["provider"] = "local"
    retriever, responder, embedder = build_pipeline(config)
    docs = retriever.search("How does TrustRAG choose answer mode?", 3)
    answer = responder.answer("How does TrustRAG choose answer mode?", docs)
    assert answer.answer
    assert answer.mode in {"generative", "extractive"}
