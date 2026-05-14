# TrustRAG vs Baseline RAG Chatbot: A Comprehensive Comparison

> **Baseline:** `RAG_chatabot_with_Langchain-main` — a LangChain-based RAG chatbot with Streamlit UI
> **Improved System:** `project/` (TrustRAG) — a modular, trust-aware RAG system with adaptive response, hallucination detection, and a full evaluation framework

---

## 1. Executive Summary

The baseline project is a standard RAG chatbot that retrieves context from documents and passes it to an LLM for answer generation. It relies entirely on third-party APIs (OpenAI, Google, HuggingFace) and the LangChain framework, with no mechanism to assess whether retrieved context is actually relevant or whether the generated answer is hallucinated.

TrustRAG fundamentally rethinks this architecture by introducing a **trust-aware adaptive response layer** that computes confidence scores, detects hallucinations, validates query-context relevance, and dynamically switches between generative and extractive answers. It is fully modular, runs entirely offline on consumer hardware, includes multiple retrieval strategies, and ships with a complete experiment and evaluation framework.

The table below highlights the core differences:

| Dimension | Baseline | TrustRAG |
|---|---|---|
| Trust/Confidence layer | None | Adaptive confidence with alpha/beta weighted scoring |
| Hallucination detection | None | Multi-signal detection (cosine + rule-based + optional LLM judge) |
| Query-context relevance check | None | cosine(query, context) with 3-way verdict |
| Offline operation | No (requires API keys) | Fully offline with local models |
| Retrieval methods | Dense only (Chroma) | BM25 + Dense + Hybrid (configurable) |
| Vector stores | Chroma only | Chroma + FAISS + In-memory (with automatic fallback) |
| Chunking strategies | Single (RecursiveCharacterTextSplitter) | Two compared strategies: Fixed + Recursive with evaluation pipeline |
| Re-ranking | Cohere API (paid) | Local cosine re-ranking + MMR (zero API cost) |
| Evaluation framework | None | Full pipeline: Precision@K, Recall@K, F1, Exact Match, Faithfulness, Hallucination Rate |
| Response modes | Generative only | Generative + Extractive + Adaptive (auto-selects based on confidence) |
| Architecture | Single 973-line file | Modular (10+ focused modules) |
| Web framework | Streamlit | FastAPI + vanilla HTML/CSS/JS |
| Hardware requirements | Cloud APIs | MX450 GPU / 8-16GB RAM laptop |

---

## 2. Architectural Improvements

### 2.1 Monolithic vs Modular Architecture

**Baseline:** The entire application is a single file (`RAG_app.py`, 973 lines) containing document loading, chunking, embedding, retrieval, memory, chain creation, and the Streamlit UI — all tightly coupled together.

**TrustRAG:** A cleanly separated modular architecture:

```
project/
  models/
    embeddings.py       # Embedding model with fallback
    llm.py              # Multi-provider LLM wrapper
    hallucination.py    # Hallucination detection
    trust.py            # Trust-aware adaptive response layer
  retrieval/
    bm25.py             # Sparse retrieval
    dense.py            # Dense vector retrieval
    hybrid.py           # Hybrid (BM25 + Dense)
    vectorstores.py     # Chroma / FAISS / Memory stores
    reranker.py         # Re-ranking and MMR
    factory.py          # Retriever factory pattern
  evaluation/
    metrics.py          # Precision, Recall, F1, Exact Match, Faithfulness
    evaluator.py        # QA evaluation pipeline
  experiments/
    run_experiments.py   # Automated experiment runner
    eval_chunking.py     # Chunking strategy comparison
  utils/
    config.py            # YAML config loader
    document_loader.py   # Fixed + Recursive chunking
    schema.py            # Shared data classes
  web/static/            # Frontend (HTML + CSS + JS)
  main.py                # CLI entrypoint
  web_app.py             # FastAPI web application
  config.yaml            # Centralized configuration
```

**Why this matters:** Each component can be understood, tested, and modified independently. In a viva, you can explain any single module without needing to understand all 973 lines. Components can be swapped (e.g., change vector store from FAISS to Chroma) by editing one config line.

### 2.2 Dependency on LangChain Framework

**Baseline:** Heavily dependent on LangChain abstractions — `ConversationalRetrievalChain`, `ConversationBufferMemory`, `DocumentCompressorPipeline`, `ContextualCompressionRetriever`, `RecursiveCharacterTextSplitter`, etc. The code delegates nearly all logic to LangChain, making it opaque and hard to explain line-by-line.

**TrustRAG:** Built from scratch with no LangChain dependency. Every algorithm is implemented directly:
- BM25 scoring is implemented with the IDF formula visible in the code
- Dense retrieval uses numpy dot products on L2-normalized embeddings
- Hybrid retrieval implements min-max score normalization and weighted combination
- The trust layer computes `confidence = alpha * retrieval_sim + beta * answer_sim` explicitly

**Why this matters:** In a viva, you can explain exactly how BM25 scores a document, how hybrid retrieval combines sparse and dense scores, and how the confidence threshold works — because the math is in your code, not hidden inside a framework.

---

## 3. The Trust-Aware Adaptive Response Layer (Core Novelty)

This is the single most important improvement and does not exist in the baseline at all.

### 3.1 Confidence Scoring

**Baseline:** No confidence metric. The LLM generates an answer and it is returned as-is. There is no way to know if the system is confident or guessing.

**TrustRAG:** Computes a confidence score for every answer:

```python
confidence = alpha * retrieval_similarity + beta * answer_similarity
```

Where:
- `retrieval_similarity` = best score from the retriever (how well the query matched retrieved chunks)
- `answer_similarity` = cosine similarity between the generated answer and the context (how grounded the answer is)
- `alpha` (0.55) and `beta` (0.45) are configurable weights

**Why this matters:** The confidence score tells you how much to trust the answer. A low confidence means the system found poor evidence or the answer is poorly grounded.

### 3.2 Adaptive Response Mode

**Baseline:** Always returns whatever the LLM generates — even if the context is irrelevant.

**TrustRAG:** Three response modes:

| Mode | Behavior |
|---|---|
| **Generative** | Always use LLM-generated answer |
| **Extractive** | Always return the best-matching sentence from retrieved evidence |
| **Adaptive** (default) | If `confidence > threshold` → generative; otherwise → extractive |

The adaptive mode is the key innovation: when the system is confident, it generates a fluent answer using the LLM. When confidence is low, it falls back to returning a verbatim sentence from the evidence — which may be less fluent but is guaranteed to be factually grounded.

**Why this matters:** This prevents the "confident hallucination" problem where the LLM generates a fluent but wrong answer from poor evidence.

### 3.3 Chat Mode: Auto / RAG Only / LLM Only

**Baseline:** Always uses RAG. No option to bypass retrieval.

**TrustRAG:** Three chat modes:

| Mode | Behavior |
|---|---|
| **RAG Only** | Always answer from retrieved documents |
| **LLM Only** | Ask the LLM directly without retrieval |
| **Auto** (default) | Use RAG when evidence is strong; fall back to direct LLM when confidence < `llm_fallback_threshold` |

**Why this matters:** Auto mode handles the case where retrieved documents are simply irrelevant to the question — rather than forcing the LLM to answer from poor context, it falls back to general knowledge.

---

## 4. Hallucination Detection (Does Not Exist in Baseline)

**Baseline:** No hallucination detection of any kind. The system blindly trusts the LLM output.

**TrustRAG:** Multi-signal hallucination detection via `HallucinationDetector`:

### Signal 1: Cosine Similarity (Answer ↔ Context)
```python
similarity = embedder.similarity(answer, context)
flagged = similarity < threshold  # default threshold: 0.38
```
If the answer is semantically distant from the retrieved context, it is likely hallucinated.

### Signal 2: Rule-Based Entity Check
```python
answer_entities = set(re.findall(r"\b[A-Z][a-zA-Z0-9]+\b", answer))
context_entities = set(re.findall(r"\b[A-Z][a-zA-Z0-9]+\b", context))
introduced = answer_entities - context_entities
flagged = len(introduced) >= 3  # 3+ new entities → hallucination
```
If the answer introduces 3 or more named entities that do not appear in the context, it is flagged. This catches cases where the LLM fabricates names, dates, or proper nouns.

### Signal 3 (Optional): LLM-as-Judge
When enabled, a second LLM evaluates whether the answer is SUPPORTED or UNSUPPORTED by the context. This is optional and requires an API key.

**Why this matters:** The baseline has zero ability to detect when the LLM is making things up. TrustRAG flags hallucinations before they reach the user.

---

## 5. Query-Context Relevance Check (Does Not Exist in Baseline)

**Baseline:** No check on whether retrieved documents are actually relevant to the query.

**TrustRAG:** Before trusting retrieved context, it computes:

```python
query_context_sim = cosine(query_embedding, context_embedding)
```

Then applies a 3-way verdict:

| Condition | Verdict | Meaning |
|---|---|---|
| `query_context_sim < 0.50` | **Low Context Relevance** | Retrieved docs are irrelevant to the question |
| `answer_sim < 0.50` | **Possible Hallucination** | Answer not grounded in context |
| Both above threshold | **Valid** | Answer is grounded and context is relevant |

This catches a critical failure mode: when the retriever returns documents that are topically unrelated to the query, the LLM may generate an answer that is grounded in those documents (high answer-context similarity) but completely wrong for the actual question. The baseline has no way to detect this.

**Why this matters:** Without this check, a query like "What is the capital of France?" could retrieve chunks about French cuisine (because they share the word "French"), and the LLM would confidently answer from that irrelevant context.

---

## 6. Offline & Hardware-Efficient Operation

### 6.1 API Dependency

**Baseline:** Requires at least one active API key at all times:
- OpenAI API key for GPT-3.5/GPT-4 + OpenAI Embeddings
- OR Google API key for Gemini Pro + Google Embeddings
- OR HuggingFace API key for Mistral-7B + HF Embeddings
- PLUS (optionally) Cohere API key for re-ranking

Every query costs money (OpenAI) or is rate-limited (Google: 60 requests/minute). The system cannot function without internet.

**TrustRAG:** Fully offline with local models:
- **LLM:** Ollama running locally (llama3.2 or any pulled model)
- **Embeddings:** `sentence-transformers` models cached locally (e.g., `codefuse-ai/F2LLM-v2-160M`)
- **Vector stores:** FAISS-CPU or in-memory — no external service needed
- **Re-ranking:** Local cosine computation — no Cohere API needed

The `allow_download: false` config ensures zero network calls after initial model caching. Environment variables `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set automatically.

### 6.2 Graceful Fallback Chain

**Baseline:** If an API key is missing or invalid, the app shows an error and stops.

**TrustRAG:** Multi-level fallback chain that never crashes:

| Component | Primary | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Embeddings | sentence-transformers model | — | Deterministic hashing encoder |
| Vector store | ChromaDB persistent | Chroma ephemeral | In-memory numpy |
| LLM | Ollama/OpenAI | — | Extractive sentence selection |

Every fallback is logged in the diagnostics panel. The system always returns an answer, even if every external dependency fails.

### 6.3 Hardware Requirements

**Baseline:** Offloads computation to cloud APIs — lightweight locally but requires internet and API costs.

**TrustRAG:** Designed for a laptop with MX450 GPU and 8-16GB RAM:
- Embedding model runs on GPU (~160M parameters)
- Ollama manages LLM memory efficiently
- `keep_alive: -1` prevents repeated weight reloading between queries
- FAISS-CPU handles vector search without GPU
- Chunk sizes (180 tokens) are optimized for small context windows

---

## 7. Retrieval Improvements

### 7.1 Multiple Retrieval Methods

**Baseline:** Dense retrieval only via Chroma's built-in similarity search.

**TrustRAG:** Three retrieval strategies:

| Method | How it works |
|---|---|
| **BM25** | Sparse retrieval using term frequency-inverse document frequency (TF-IDF variant). Good for exact keyword matching. Implemented from scratch with configurable k1 and b parameters. |
| **Dense** | Semantic similarity using embedding vectors. Good for paraphrase matching. |
| **Hybrid** (default) | Combines BM25 and Dense with configurable weight: `score = (1-w) * bm25_norm + w * dense_norm`. Gets the best of both worlds. |

**Why this matters:** BM25 catches exact keyword matches that dense retrieval misses (e.g., rare proper nouns). Dense catches semantic matches that BM25 misses (e.g., synonyms). Hybrid combines both strengths.

### 7.2 Multiple Vector Stores

**Baseline:** Chroma only.

**TrustRAG:** Three vector store backends:

| Store | Characteristics |
|---|---|
| **ChromaDB** | Persistent, disk-backed, supports HNSW indexing |
| **FAISS** | Facebook's efficient similarity search library, CPU-optimized |
| **Memory** | Pure numpy in-memory store — zero dependencies, great for testing |

Each has automatic fallback: if ChromaDB fails (disk I/O error), it falls back to ephemeral Chroma, then to memory. The actual backend used is logged in diagnostics.

### 7.3 Re-ranking (Local, No API)

**Baseline:** Uses Cohere's commercial re-ranking API (requires API key + costs money) or LangChain's `ContextualCompressionRetriever` with `EmbeddingsFilter`.

**TrustRAG:** Two local re-ranking methods, zero API cost:

**Simple Cosine Re-ranking:**
```python
# Re-score each chunk by cosine(query_embedding, chunk_embedding)
# Sort by score, return top-N
```

**Maximal Marginal Relevance (MMR):**
```python
# Balance relevance (similarity to query) vs diversity
# (penalise chunks too similar to already-selected ones)
# MMR(c) = lambda * sim(query, c) - (1-lambda) * max_selected sim(c, s)
```

MMR prevents returning near-duplicate chunks from overlapping text windows — a common problem with fixed-size chunking.

---

## 8. Chunking Strategies (Comparison Framework)

### 8.1 Baseline Chunking

**Baseline:** Uses LangChain's `RecursiveCharacterTextSplitter` with hardcoded parameters:
```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1600, chunk_overlap=200)
```
No comparison, no evaluation, no alternative strategies.

### 8.2 TrustRAG Chunking

Two explicitly named strategies with a comparison pipeline:

**Fixed-Size Chunking (`chunk_fixed`):**
- Pure token sliding window — exactly `chunk_size` tokens per chunk
- May break sentences in the middle
- Simple, fast baseline for comparison

**Recursive/Semantic Chunking (`chunk_recursive`):**
- Splits by sentences first, then greedily packs into chunks
- Never breaks a sentence in the middle
- Overlap is carried as trailing tokens from the previous chunk
- Falls back to fixed window only for extremely long sentences

Both are configurable via `config.yaml`:
```yaml
data:
  chunk_strategy: recursive  # or "fixed"
  chunk_size: 180
  chunk_overlap: 40
```

### 8.3 Chunking Evaluation Pipeline

A standalone script (`experiments/eval_chunking.py`) that compares three configurations on the same dataset:

| Config | Chunking | Re-rank |
|---|---|---|
| fixed | Fixed | No |
| recursive | Recursive | No |
| recursive+rerank | Recursive | Yes |

Metrics: `Hit@K` (does correct context appear in top-K?) and `Mean Similarity` (average cosine score).

**Why this matters:** The baseline offers no way to know if its chunking strategy is good. TrustRAG provides evidence-based comparison.

---

## 9. Evaluation & Experimentation Framework (Does Not Exist in Baseline)

**Baseline:** Zero evaluation capabilities. No metrics, no automated testing, no way to measure system performance.

**TrustRAG:** A comprehensive evaluation framework:

### 9.1 Retrieval Metrics
| Metric | What it measures |
|---|---|
| **Precision@K** | Of the top K retrieved chunks, how many were relevant? |
| **Recall@K** | Did at least one relevant chunk appear in top K? |

### 9.2 Generation Metrics
| Metric | What it measures |
|---|---|
| **Answer Relevance** | Semantic similarity between the generated answer and the ground-truth answer |
| **Faithfulness** | Is the answer grounded in the retrieved context? |
| **Exact Match** | Does the answer exactly match the reference? |
| **Token F1** | Token-level overlap between answer and reference |

### 9.3 Trust Metrics
| Metric | What it measures |
|---|---|
| **Hallucination Rate** | Percentage of answers flagged as hallucinated |
| **Query-Context Similarity** | Is the retrieved context even relevant to the query? |

### 9.4 Automated Experiment Runner

```bash
python experiments/run_experiments.py --config config.yaml
```

Sweeps across configurable axes:
```yaml
experiments:
  retrieval_methods: [bm25, dense, hybrid]
  vector_dbs: [chroma, faiss]
  response_modes: [generative, extractive, adaptive]
```

Produces:
- `summary_results.csv` — aggregated metrics per configuration
- `detailed_results.csv` — per-question results
- `accuracy_comparison.png`, `hallucination_rate.png`, `retrieval_performance.png`, `latency_comparison.png` — publication-ready plots
- `summary_table.png` — overview table

### 9.5 SQuAD Benchmark Integration

The project includes a SQuAD data converter and pre-processed datasets:
- `data/squad_small.csv` (300 QA pairs for fast validation)
- `data/squad_dev.csv` (10,570 QA pairs for full evaluation)

**Why this matters:** The baseline provides no evidence that it works well. TrustRAG can prove its performance with quantitative metrics on a standard benchmark.

---

## 10. Web Interface Improvements

### 10.1 Framework Choice

**Baseline:** Streamlit — simple but limited. No REST API, no separation of frontend/backend, runs as a single process.

**TrustRAG:** FastAPI backend + vanilla HTML/CSS/JS frontend:
- REST API (`/api/ask`, `/api/config`, `/api/reload`, `/api/health`)
- Clean separation of frontend and backend
- LRU-cached pipelines (up to 24 unique configurations)
- Hot-reload of documents without server restart

### 10.2 Transparency Dashboard

**Baseline:** Shows the answer and source documents. No diagnostic information.

**TrustRAG:** Every response includes a full transparency panel:

| Display Element | Information Shown |
|---|---|
| **Mode pill** | generative / extractive / llm_direct |
| **Answer Source** | RAG / LLM |
| **Confidence score** | 0.000 – 1.000 |
| **Retrieval Similarity** | How well the query matched retrieved chunks |
| **Answer Similarity** | How grounded the answer is in context |
| **Query-Context Similarity** | Is the context relevant to the query? (red if < 0.5) |
| **Hallucination flag** | Yes / No |
| **Retrieval Verdict** | Valid / Low Context Relevance / Possible Hallucination (color-coded) |
| **Evidence panel** | Ranked chunks with scores, sources, and full text |
| **Runtime diagnostics** | Embedding backend, vector DB used, LLM provider, fallbacks, errors |

### 10.3 Live Configuration Controls

The web UI exposes toggles for every major parameter:
- Chat Mode (Auto / RAG Only / LLM Only)
- Chunk Strategy (Fixed / Recursive)
- Retrieval Method (Hybrid / Dense / BM25)
- Vector DB (Chroma / FAISS / Memory)
- Response Mode (Adaptive / Generative / Extractive)
- Re-ranking (on/off)
- LLM Provider, Model, Top K, Trust Threshold

This allows live A/B comparison during a presentation — switch from Fixed to Recursive chunking and see the impact immediately.

---

## 11. Robustness & Defensive Design

### 11.1 Error Handling

**Baseline:** Uses bare `try/except` blocks that silently swallow errors. Several exception handlers catch generic `Exception` and display it via `st.error(e)` or `st.warning(e)`.

**TrustRAG:** Structured error handling with specific exception types, fallback chains, and diagnostic logging. Every component reports what was requested, what actually happened, and whether a fallback was used.

### 11.2 Diagnostics System

Every component in TrustRAG exposes a `diagnostics()` method that returns a dict of runtime information. These are aggregated and displayed in both the CLI and web interface:

```python
{
    "embedding_model": "codefuse-ai/F2LLM-v2-160M",
    "embedding_backend": "sentence_transformers",
    "embedding_fallback_used": False,
    "vector_db_requested": "faiss",
    "vector_db_actual": "faiss",
    "vector_db_fallback_used": False,
    "llm_provider_requested": "ollama",
    "llm_provider_actual": "ollama",
    "llm_model": "llama3.2:latest",
    "llm_fallback_used": False,
    "query_context_sim": 0.7234,
    "retrieval_verdict": "valid",
    "chunk_strategy": "recursive",
    "rerank_enabled": False,
}
```

The baseline has no equivalent — you cannot tell what embedding model was used, whether fallbacks occurred, or what actually happened inside the pipeline.

---

## 12. Configuration & Reproducibility

**Baseline:** Parameters are hardcoded or set via Streamlit widgets at runtime. No configuration file. Results are not reproducible across sessions.

**TrustRAG:** Centralized `config.yaml` with every parameter documented:

```yaml
data:
  chunk_strategy: recursive
  chunk_size: 180
  chunk_overlap: 40

retrieval:
  method: hybrid
  vector_db: faiss
  top_k: 3
  rerank: false
  rerank_mmr: false

trust:
  response_mode: adaptive
  alpha: 0.55
  beta: 0.45
  threshold: 0.65
  query_context_threshold: 0.50
  hallucination_threshold: 0.38
```

Every experiment run records the exact configuration used. Results can be reproduced by sharing the config file.

---

## 13. Detailed Analysis of All Novelties

### Category A — Trust & Safety (Novelties 1–5)

These five novelties address the most critical weakness of the baseline: **it has no way to know when it is wrong.** The baseline generates an answer and presents it as fact, regardless of whether the retrieved context was relevant or the LLM hallucinated.

---

#### Novelty 1: Trust-Aware Adaptive Response Layer (Confidence Scoring)

**Problem in baseline:** The baseline calls `ConversationalRetrievalChain.invoke()` and returns whatever the LLM says. There is zero indication of how reliable the answer is. A user cannot distinguish between a well-grounded answer and a wild guess — both look identical in the UI.

**Why it was added:** In real-world RAG systems, retrieval quality varies enormously across queries. Some queries perfectly match indexed documents; others have only tangential matches. The system needs a numeric signal to quantify "how much should I trust this answer?"

**How TrustRAG solves it:** Every answer is assigned a confidence score:
```
confidence = alpha * retrieval_similarity + beta * answer_similarity
```
- `retrieval_similarity` measures how well the query matched the retrieved chunks (from the retriever's own scoring)
- `answer_similarity` measures how grounded the LLM's answer is in the context (cosine between answer and context embeddings)
- `alpha = 0.55` and `beta = 0.45` weight retrieval quality slightly higher than groundedness

This score is displayed in the UI and drives downstream decisions (adaptive mode, LLM fallback). A confidence of 0.85 means strong evidence and well-grounded answer; 0.30 means poor evidence and the system should not be trusted blindly.

---

#### Novelty 2: Adaptive Mode (Generative ↔ Extractive Switching)

**Problem in baseline:** The baseline always uses generative mode — the LLM always writes a new answer from scratch. When the context is weak or ambiguous, the LLM fills in gaps with fabricated information, producing fluent but incorrect answers. This is the "confident hallucination" problem — the answer reads well but is factually wrong.

**Why it was added:** Sometimes the safest answer is a verbatim sentence from the evidence, not an LLM-generated paraphrase. When the system is uncertain, returning exact text from the source document is more trustworthy than letting the LLM improvise.

**How TrustRAG solves it:** Three response modes are available:
- **Generative:** Always use the LLM (like the baseline)
- **Extractive:** Always return the best-matching sentence from retrieved evidence
- **Adaptive (default):** If `confidence > threshold` → use the LLM-generated answer (fluent, natural). If `confidence <= threshold` → fall back to extractive (verbatim evidence, guaranteed factual)

The adaptive mode gives you the best of both worlds: fluent LLM answers when confidence is high, safe verbatim extraction when it is low.

---

#### Novelty 3: Auto Chat Mode (RAG ↔ LLM Fallback)

**Problem in baseline:** The baseline always forces the LLM to answer from retrieved documents. If the user asks a general knowledge question (e.g., "What is the speed of light?") that has no match in the indexed documents, the system retrieves irrelevant chunks and forces the LLM to answer from them — producing nonsensical or misleading answers.

**Why it was added:** Not every question belongs to the document corpus. The system needs to recognise when retrieval has failed and should fall back to the LLM's general knowledge instead of forcing an answer from irrelevant context.

**How TrustRAG solves it:** Three chat modes:
- **RAG Only:** Always answer from retrieved documents (strict, no fallback)
- **LLM Only:** Bypass retrieval entirely, use general LLM knowledge
- **Auto (default):** Use RAG when retrieval confidence exceeds `llm_fallback_threshold`; when it doesn't, route the question directly to the LLM without forcing it through poor context

The auto mode means the system gracefully handles both in-domain and out-of-domain questions.

---

#### Novelty 4: Hallucination Detection (Cosine + Rule-Based + LLM Judge)

**Problem in baseline:** The baseline has absolutely no mechanism to detect when the LLM fabricates information. If the LLM invents a date, a name, or a statistic that does not appear anywhere in the retrieved context, the baseline presents it to the user as a verified fact.

**Why it was added:** Hallucination is the number one failure mode of RAG systems in production. Research shows that LLMs frequently introduce entities, numbers, and claims that are not supported by the provided context. Without detection, users lose trust in the entire system after a single bad answer.

**How TrustRAG solves it:** A `HallucinationDetector` class applies three independent signals:

1. **Cosine similarity (answer ↔ context):** If the generated answer is semantically distant from the retrieved context (below `hallucination_threshold = 0.38`), the answer is likely not grounded.

2. **Rule-based entity check:** Extracts capitalized entities (proper nouns, names, places) from both the answer and context. If the answer introduces 3+ new entities that do not appear in the context, it is flagged — the LLM is inventing names.

3. **Optional LLM-as-Judge:** A second LLM evaluates whether the answer is SUPPORTED or UNSUPPORTED by the context. This catches subtle hallucinations that cosine similarity misses.

The hallucination flag is shown prominently in the UI as Yes/No.

---

#### Novelty 5: Query-Context Relevance Check with 3-Way Verdict

**Problem in baseline:** The baseline checks nothing about the quality of retrieved documents. Even when retrieval returns completely irrelevant chunks (e.g., the query is about "capital of France" but retrieval returns chunks about "French cuisine" because they share the word "French"), the system proceeds to generate an answer. The answer may even be grounded in the retrieved context (high answer-context similarity) — but it is grounded in the *wrong* context for the *actual question*.

**Why it was added:** Hallucination detection based only on answer-context similarity has a blind spot: it cannot catch the case where the context itself is irrelevant to the query. The answer may faithfully reflect the context, but if that context is unrelated to the question, the answer is still wrong. A second similarity check — between the query and the context — is needed to close this gap.

**How TrustRAG solves it:** Before evaluating the answer, TrustRAG computes:
```
query_context_sim = cosine(query_embedding, context_embedding)
```

Then applies a 3-way verdict:

| Condition | Verdict | Displayed As |
|---|---|---|
| `query_context_sim < 0.50` | Low Context Relevance | Red badge in UI |
| `answer_sim < 0.50` (but context was relevant) | Possible Hallucination | Orange badge in UI |
| Both above threshold | Valid | Green badge in UI |

This directly addresses the failure mode described above and gives the user clear visual feedback about *why* an answer might be wrong.

---

### Category B — Retrieval Quality (Novelties 6–11)

The baseline uses a single retrieval method (dense similarity via Chroma). These novelties add multiple retrieval strategies, stores, and post-retrieval processing to improve the quality and diversity of retrieved evidence.

---

#### Novelty 6: BM25 Sparse Retrieval

**Problem in baseline:** The baseline uses only dense (embedding-based) retrieval. Dense retrieval is excellent at finding semantically similar text (e.g., "automobile" matches "car"), but it can miss exact keyword matches — especially for rare proper nouns, technical terms, or specific identifiers that the embedding model hasn't seen during training.

**Why it was added:** BM25 is a classical information retrieval algorithm that matches on exact token overlap. It catches cases where the query contains a specific term (e.g., a person's name or a code number) that appears verbatim in the document but the embedding model doesn't assign high similarity to.

**How TrustRAG solves it:** A complete BM25 retriever is implemented from scratch with the standard TF-IDF formula:
```
score = IDF(term) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * docLen / avgDocLen))
```
Parameters `k1` and `b` are configurable. The implementation uses no external libraries — the algorithm is fully visible and explainable.

---

#### Novelty 7: Hybrid Retrieval (BM25 + Dense)

**Problem in baseline:** Using only one retrieval method means you always accept its weaknesses. Dense misses exact matches; BM25 misses semantic matches. Choosing one over the other is always a compromise.

**Why it was added:** Hybrid retrieval combines the strengths of both methods. Research consistently shows that hybrid approaches outperform either method alone on diverse query types.

**How TrustRAG solves it:** The `HybridRetriever` runs both BM25 and Dense retrieval, normalizes their scores to [0, 1] using min-max normalization, then combines them:
```
score = (1 - dense_weight) * bm25_norm + dense_weight * dense_norm
```
`dense_weight = 0.6` by default (slightly favoring semantic matching). The pool size is `4 * top_k` to ensure sufficient candidates from both methods before merging.

---

#### Novelty 8: FAISS Vector Store

**Problem in baseline:** The baseline supports only ChromaDB. ChromaDB is full-featured but can suffer from disk I/O errors, requires persistent storage, and has higher overhead for small datasets.

**Why it was added:** FAISS (Facebook AI Similarity Search) is optimised for fast, CPU-efficient similarity search. It handles the cosine similarity computation natively with SIMD instructions and is more robust on systems with disk access issues.

**How TrustRAG solves it:** FAISS is integrated as an alternative vector store using `IndexFlatIP` (inner product search on L2-normalized vectors = cosine similarity). Selection is via `config.yaml`:
```yaml
retrieval:
  vector_db: faiss  # or chroma, or memory
```

---

#### Novelty 9: In-Memory Vector Store with Automatic Fallback Chain

**Problem in baseline:** If ChromaDB fails to initialize (disk permissions, corrupt index, missing dependency), the baseline crashes with an exception and the user gets no answer.

**Why it was added:** A production system should never crash because a single dependency failed. The system should degrade gracefully — using a simpler backend if the preferred one is unavailable.

**How TrustRAG solves it:** A 3-level fallback chain:
1. Try the requested backend (e.g., ChromaDB persistent)
2. If that fails → try Chroma ephemeral (in-memory Chroma)
3. If that fails → fall back to a pure numpy in-memory store

Every fallback is logged in diagnostics (`vector_db_requested`, `vector_db_actual`, `vector_db_fallback_used`). The system always returns an answer. The user can see in the UI which backend was actually used.

---

#### Novelty 10: Local Cosine Re-ranking (No API Needed)

**Problem in baseline:** The baseline's re-ranking option uses Cohere's commercial API (`CohereRerank`), which requires an API key and costs money per request. Without the API key, there is no re-ranking at all.

**Why it was added:** Re-ranking is a critical step that significantly improves retrieval quality. The initial retrieval (BM25, dense) operates over the entire corpus for speed, trading off precision for recall. A second-stage re-ranker can afford more computation per candidate because it only processes the top-K results. This should not require a paid external service.

**How TrustRAG solves it:** A local re-ranking function that encodes the query and all candidate chunks using the same embedding model, computes cosine similarity between the query and each chunk, sorts by score, and returns the top-N. Zero API cost, fully offline, same embedding model already loaded in memory.

---

#### Novelty 11: Maximal Marginal Relevance (MMR) for Diversity

**Problem in baseline:** When chunks are created with overlapping windows, the retriever often returns near-duplicate chunks that all cover the same passage. This wastes the top-K slots — instead of getting 3 diverse pieces of evidence, you get 3 slightly different views of the same paragraph.

**Why it was added:** MMR solves the redundancy problem by balancing relevance (how similar a chunk is to the query) with diversity (how different it is from chunks already selected). This ensures the top-K results cover different aspects of the answer.

**How TrustRAG solves it:** The MMR formula:
```
MMR(c) = lambda * sim(query, c) - (1 - lambda) * max_selected sim(c, s)
```
- `lambda = 1.0` → pure relevance (identical to simple re-ranking)
- `lambda = 0.0` → pure diversity
- `lambda = 0.5` (default) → balanced

The algorithm greedily selects chunks one at a time, penalizing candidates that are too similar to already-selected ones.

---

### Category C — Chunking & Document Processing (Novelty 12)

---

#### Novelty 12: Two Named Chunking Strategies with Comparison Pipeline

**Problem in baseline:** The baseline uses a single chunking method (`RecursiveCharacterTextSplitter` with hardcoded `chunk_size=1600, chunk_overlap=200`) and provides no way to evaluate whether this choice is optimal. The chunk size was chosen arbitrarily with no evidence.

**Why it was added:** Chunking strategy dramatically affects retrieval quality. Fixed-size chunking is simple but may break sentences mid-word, destroying semantic coherence. Recursive/sentence-aware chunking preserves meaning but produces variable-length chunks. Without comparing both, you cannot know which works better for your data.

**How TrustRAG solves it:**

**Two explicit strategies:**
- `chunk_fixed()` — pure token sliding window. Exactly `chunk_size` tokens per chunk. Fast, predictable, but may break mid-sentence.
- `chunk_recursive()` — splits by sentences first, greedily packs into chunks, never breaks a sentence. Falls back to fixed window only for sentences longer than `chunk_size`.

**A comparison pipeline** (`experiments/eval_chunking.py`) that evaluates both strategies on the same dataset using Hit@K and Mean Similarity, printing qualitative examples. This provides evidence for which strategy to use, rather than guessing.

Both use the same `chunk_size = 180` tokens to isolate the variable: differences come from the strategy, not the size.

---

### Category D — Evaluation & Experimentation (Novelties 13–15)

The baseline provides zero evaluation capabilities. You cannot measure whether the system is working well, compare configurations, or demonstrate improvement. These novelties add a complete scientific evaluation framework.

---

#### Novelty 13: Full Evaluation Framework (Precision, Recall, F1, EM, Faithfulness)

**Problem in baseline:** There is no way to quantitatively measure the baseline's performance. You cannot answer: "What percentage of answers are correct?", "How often does retrieval find the right document?", or "Are the answers faithful to the evidence?"

**Why it was added:** Any system that claims to be reliable must be able to prove it with numbers. An evaluation framework lets you measure performance, identify weaknesses, and demonstrate improvement over time.

**How TrustRAG solves it:** Six metrics implemented from scratch:
- **Precision@K:** Of the top K retrieved chunks, how many were relevant to the ground-truth context?
- **Recall@K:** Did at least one relevant chunk appear in the top K?
- **Exact Match:** Does the generated answer exactly match the reference answer?
- **Token F1:** Token-level precision and recall between the generated and reference answers
- **Answer Relevance:** Semantic similarity between the generated answer and the ground-truth answer
- **Faithfulness:** Semantic similarity between the generated answer and the retrieved context (is the answer grounded?)

---

#### Novelty 14: SQuAD Benchmark Integration

**Problem in baseline:** The baseline has no standard dataset to evaluate against. It works on arbitrary uploaded documents, but there is no ground-truth to measure correctness.

**Why it was added:** SQuAD (Stanford Question Answering Dataset) is the standard benchmark for reading comprehension and question answering. Using it provides: (a) a large, well-studied dataset with known ground-truth answers, (b) comparability with published research, and (c) reproducible evaluation that anyone can verify.

**How TrustRAG solves it:** A converter script (`utils/convert_squad.py`) transforms the raw SQuAD JSON into CSV format with `question`, `context`, `ground_truth` columns. Two pre-processed datasets are included:
- `squad_small.csv` — 300 QA pairs for fast validation runs
- `squad_dev.csv` — 10,570 QA pairs for full evaluation

---

#### Novelty 15: Automated Experiment Runner with Plot Generation

**Problem in baseline:** Even if you wanted to compare configurations manually (e.g., different chunk sizes, different models), you would need to modify code, re-run, collect results, and plot them by hand. This is slow, error-prone, and not reproducible.

**Why it was added:** Systematic experimentation requires sweeping across multiple configurations automatically, collecting metrics for each, and producing comparable visualizations.

**How TrustRAG solves it:** The experiment runner (`experiments/run_experiments.py`) sweeps across configurable axes:
```yaml
experiments:
  retrieval_methods: [bm25, dense, hybrid]
  vector_dbs: [chroma, faiss]
  response_modes: [generative, extractive, adaptive]
```
One command evaluates all combinations, producing CSV results and publication-ready plots (accuracy, hallucination rate, retrieval performance, latency, summary table).

---

### Category E — Offline & Robustness (Novelties 16–18)

---

#### Novelty 16: Fully Offline Operation with Local Models

**Problem in baseline:** Every single query in the baseline requires an active internet connection and a valid API key. OpenAI charges per token; Google rate-limits to 60 requests/minute; HuggingFace requires an inference API key. If the internet goes down or the API key expires, the system is completely unusable.

**Why it was added:** For a student project on a laptop, depending on paid cloud APIs is impractical. For privacy-sensitive use cases, sending document contents to external APIs is unacceptable. For reproducibility, API outputs can change over time as models are updated.

**How TrustRAG solves it:**
- **LLM:** Ollama runs locally, serving models like llama3.2 from disk
- **Embeddings:** `sentence-transformers` models cached in the local HuggingFace cache. `allow_download: false` ensures zero network calls after initial caching
- **Vector stores:** FAISS and memory operate entirely locally
- **Re-ranking:** Local cosine computation, no Cohere API

The system sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` automatically. `keep_alive: -1` in Ollama prevents model weight eviction between queries. Zero API cost, zero internet dependency.

---

#### Novelty 17: Graceful Fallback Chain for Every Component

**Problem in baseline:** The baseline uses bare `try/except` blocks that either crash or silently swallow errors. If ChromaDB fails, the entire pipeline fails. If the API key is wrong, the user gets a generic error. There is no degradation strategy.

**Why it was added:** In a real system, components fail for many reasons — disk permissions, missing libraries, network timeouts, corrupted caches. The system should degrade gracefully rather than crash, always providing the best possible answer with whatever resources are available.

**How TrustRAG solves it:** Every major component has a fallback chain:

| Component | Primary | Fallback |
|---|---|---|
| Embeddings | sentence-transformers | Deterministic hashing encoder |
| Vector store | ChromaDB persistent → Chroma ephemeral | In-memory numpy |
| LLM | Ollama → OpenAI | Extractive sentence selection (no LLM needed) |

Each fallback is logged. The system never crashes — it always returns an answer, and the diagnostics panel shows exactly which fallbacks were used.

---

#### Novelty 18: Runtime Diagnostics System

**Problem in baseline:** When something goes wrong in the baseline (slow answers, wrong results, API errors), there is no way to diagnose what happened. You cannot tell which embedding model was used, whether a fallback occurred, or what the retriever actually returned.

**Why it was added:** Observability is essential for debugging and for demonstrating system behavior in a presentation. You need to see inside the pipeline to understand and explain what happened.

**How TrustRAG solves it:** Every component exposes a `diagnostics()` method. The aggregated diagnostics are displayed in both the CLI and the web UI Runtime panel:
- Embedding model name, backend, fallback status
- Vector DB requested vs actual, fallback status, errors
- LLM provider requested vs actual, model name, fallback status
- Chunk strategy, re-rank enabled, query-context similarity, retrieval verdict

---

### Category F — Architecture & Engineering (Novelties 19–24)

---

#### Novelty 19: Modular Architecture (10+ Focused Modules)

**Problem in baseline:** The entire baseline is a single 973-line Python file. Document loading, chunking, embedding, retrieval, compression, re-ranking, memory, chain creation, prompt engineering, Streamlit UI, file management, and error handling are all in one file. Understanding any single feature requires reading the entire file.

**Why it was added:** Modular architecture enables: (a) each module to be understood independently, (b) components to be swapped without affecting others, (c) independent testing, and (d) clear explanation in a viva — "this file does X, this file does Y."

**How TrustRAG solves it:** Clean separation into focused modules — `models/` for ML components, `retrieval/` for search, `evaluation/` for metrics, `utils/` for shared utilities, `experiments/` for evaluation scripts, `web/` for the frontend. Each file is under 200 lines and does one thing.

---

#### Novelty 20: FastAPI REST API with LRU-Cached Pipelines

**Problem in baseline:** Streamlit re-runs the entire script on every interaction. There is no REST API — the frontend and backend are a single process. Building a mobile app, integration, or separate frontend on top is impossible.

**Why it was added:** A REST API separates concerns: the backend can serve any frontend (web, mobile, CLI, another service). LRU caching prevents expensive pipeline rebuilds on every request.

**How TrustRAG solves it:** FastAPI provides typed endpoints (`/api/ask`, `/api/config`, `/api/reload`, `/api/health`). Up to 24 unique pipeline configurations are cached in memory via `@lru_cache`. Different UI settings produce different cache keys, so switching between configurations is instant after the first load.

---

#### Novelty 21: Live Configuration Toggles in Web UI

**Problem in baseline:** The baseline's Streamlit sidebar allows some parameter selection, but changing settings requires reloading the vectorstore from scratch — a slow, manual process.

**Why it was added:** During a viva or presentation, you want to demonstrate the impact of different settings live. "Watch what happens when I switch from Fixed to Recursive chunking" or "See the difference when I enable re-ranking" — this requires instant, seamless toggling.

**How TrustRAG solves it:** The web UI exposes dropdowns and checkboxes for Chunk Strategy, Re-ranking, Retrieval Method, Vector DB, Response Mode, Chat Mode, LLM Provider, Top K, and Trust Threshold. Each change creates a new cache key, and the pipeline is built on demand. The user sees the impact immediately.

---

#### Novelty 22: Hot-Reload Documents Without Server Restart

**Problem in baseline:** Adding or removing documents in the baseline requires re-creating the entire vectorstore from the Streamlit UI — uploading files again, providing a name, and waiting for embedding.

**Why it was added:** In development and demonstration, you frequently update documents. Restarting the server every time is disruptive.

**How TrustRAG solves it:** A "Reload Documents" button in the web UI calls `/api/reload`, which clears the LRU pipeline cache. The next query automatically re-loads documents from disk, re-chunks, re-embeds, and re-indexes — all without restarting the server process.

---

#### Novelty 23: Configurable via YAML (Reproducible Experiments)

**Problem in baseline:** All parameters in the baseline are set via Streamlit widgets at runtime. There is no configuration file. Once you close the browser, your settings are lost. You cannot reproduce a previous experiment or share your configuration with someone else.

**Why it was added:** Reproducibility is a fundamental requirement of scientific work. You must be able to re-run an experiment with identical settings and get the same results. This requires a persistent, shareable configuration format.

**How TrustRAG solves it:** A single `config.yaml` file contains every parameter — chunk strategy, chunk size, retrieval method, vector DB, LLM provider, trust thresholds, experiment settings. Sharing this file with someone else allows them to reproduce your exact experiment. The experiment runner records which config was used for each run.

---

#### Novelty 24: No LangChain Dependency (All Algorithms Visible)

**Problem in baseline:** The baseline delegates all core logic to LangChain: `ConversationalRetrievalChain`, `RecursiveCharacterTextSplitter`, `ContextualCompressionRetriever`, `EmbeddingsRedundantFilter`, `LongContextReorder`, `CohereRerank`. In a viva, if asked "How does your retrieval work?", you would have to say "LangChain handles it" — you cannot explain the algorithm because it is hidden inside the framework.

**Why it was added:** For a student project, understanding and being able to explain every algorithm is more valuable than using a framework. Building from scratch demonstrates deep understanding of: BM25 scoring, cosine similarity, hybrid score normalization, confidence computation, hallucination detection, extractive sentence selection, and MMR.

**How TrustRAG solves it:** Every algorithm is implemented directly in Python with numpy. The BM25 IDF formula is in `bm25.py`. The hybrid normalization is in `hybrid.py`. The confidence formula is in `trust.py`. The MMR algorithm is in `reranker.py`. Every line is explainable.

---

## 14. Conclusion

The baseline `RAG_chatabot_with_Langchain` is a functional proof-of-concept that demonstrates the basic RAG pattern: load documents, chunk, embed, retrieve, generate. It works but operates as a black box — you cannot know if the retrieved context was relevant, if the answer was hallucinated, or if the system should have answered differently.

TrustRAG transforms this into a **trust-aware, transparent, and evaluable system**. The adaptive response layer with confidence scoring is the core innovation — it makes the system self-aware of its own uncertainty. The hallucination detector, query-context relevance check, multi-strategy retrieval, local re-ranking, and full evaluation framework are all improvements that address real failure modes of basic RAG systems.

Most importantly, every algorithm in TrustRAG is implemented from scratch (no LangChain), making every line of code explainable. The system runs fully offline on consumer hardware, costs nothing per query, and can be evaluated against standard benchmarks with quantitative metrics.
