import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import build_pipeline, apply_reranking
from utils.config import load_config
from utils.document_loader import load_documents, chunk_documents

def test_all_novelties():
    config = load_config(ROOT / "config.yaml")
    
    # Force enable all novelties for testing
    config["data"]["documents_path"] = str(ROOT / config["data"]["documents_path"])
    config["retrieval"]["hyde"] = True
    config["retrieval"]["rerank"] = True
    config["retrieval"]["rerank_method"] = "cross_encoder"
    config["trust"]["enable_nli"] = True
    config["trust"]["enable_self_correction"] = True
    
    # Use memory DB and local LLM to avoid external dependencies failing
    config["retrieval"]["vector_db"] = "memory"
    config["generation"]["provider"] = "local"
    
    print("Building pipeline...")
    retriever, responder, embedder = build_pipeline(config)
    
    question = "Who is the author of the report?"
    
    # 1. Test HyDE
    print("Testing HyDE...")
    from retrieval.hyde import generate_hyde_embedding
    
    # Mock the LLM to avoid downloading models in the test
    original_gen = responder.generator.generate_with_raw_prompt
    responder.generator.generate_with_raw_prompt = lambda x: "This is a hypothetical answer."
    responder.generator.generate = lambda q, c: "This is a generative answer."
    responder.generator.generate_correction = lambda q, c, a, i: "This is a corrected answer."
    
    hyde_embedding = generate_hyde_embedding(question, responder.generator, embedder)
    assert hyde_embedding is not None, "HyDE embedding failed"
    
    # 2. Test Retrieval with HyDE
    print("Testing Retrieval...")
    retrieved = retriever.search(question, top_k=3, hyde_embedding=hyde_embedding)
    assert len(retrieved) > 0, "Retrieval failed"
    
    # 3. Test Cross-Encoder Reranker
    print("Testing Cross-Encoder...")
    retrieved = apply_reranking(config, question, retrieved, embedder)
    
    # 4. Test NLI & Self-Correction (Trust Layer)
    print("Testing Trust Layer (NLI + Correction)...")
    answer = responder.answer(question, retrieved)
    
    print(f"Final Answer: {answer.answer}")
    print(f"Diagnostics: {answer.diagnostics}")
    print("All novelties executed successfully!")

if __name__ == "__main__":
    test_all_novelties()
