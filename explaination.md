# TrustRAG Project Explanation (Architecture + Workflows)

This document explains the complete architecture of this repository, how the full pipeline works end-to-end, why each component exists, and how the modules relate to each other.

> **What this project is:** a modular, trust-aware Retrieval-Augmented Generation (RAG) system that can run offline, evaluate itself on a QA dataset (SQuAD-style CSV), and expose both a CLI and a FastAPI web UI.

---

## 1) Project Map (Repo Layout + Entry Points)

### 1.1 Root files

- `main.py` — CLI entrypoint and pipeline builder
- `web_app.py` — FastAPI web server
- `config.yaml` — primary configuration (all knobs)
- `requirements.txt` — Python dependencies
- `README.md` — setup and usage guide
- `COMPARISON.md` — narrative comparison of baselines vs TrustRAG
- `TESTING_GUIDE.md` — how to run tests
- `explaination.md` — this architecture document

### 1.2 Main folders

- `data/` — datasets and documents used for evaluation and retrieval
  - `dev-v1.1.json` — original SQuAD JSON (source)
  - `squad_dev.csv`, `squad_small.csv` — QA CSVs (question, context, ground_truth)
  - `squad_dev_contexts.txt`, `squad_small_contexts.txt` — context-only docs for retrieval

- `models/` — LLM, embeddings, trust, hallucination detection
- `retrieval/` — BM25, dense, hybrid, HyDE, re-rankers, vector stores
- `evaluation/` — metrics and evaluator for QA benchmarking
- `experiments/` — experiment runner + chunking comparison
- `utils/` — config, schema, document loading, dataset conversion
- `web/` — static UI (HTML/CSS/JS)
- `tests/` — smoke test

### 1.3 Entry points (how you run it)

- CLI (one-off question):

```powershell
python main.py --question "What is TrustRAG?"
```

- Web app:

```powershell
uvicorn web_app:app --host 127.0.0.1 --port 8000
```

- Experiments (batch evaluation):

```powershell
python experiments/run_experiments.py --config config.yaml
```

### 1.4 Environment behavior (important defaults)

- Hugging Face cache is forced to `.hf_cache/` inside the repo in:
  - `main.py`
  - `web_app.py`
  - `utils/config.py`

- Embedding downloads are disabled by default unless:
  - `embedding.allow_download: true` in config, or
  - `TRUSTRAG_ALLOW_MODEL_DOWNLOAD=1` environment variable is set

- OpenAI usage requires `OPENAI_API_KEY` in the environment.

---

## 2) High-level Architecture (Layered View)

### 1.1 Modules by responsibility

- **Configuration & schema**
  - `config.yaml` — single source of truth for all toggles/parameters
  - `utils/config.py` — `load_config()` and `deep_update()` for deterministic config composition
  - `utils/schema.py` — shared dataclasses (`Document`, `RetrievedDocument`, `RagAnswer`)

- **Document ingestion & chunking**
  - `utils/document_loader.py`
    - `load_documents()` — loads `.txt`, `.md`, `.pdf`
    - `chunk_documents()` — routes to `fixed` or `recursive`
    - `contextualize_chunks()` — optional index-time enrichment (LLM summary prefix)

- **Embeddings & vector math**
  - `models/embeddings.py` — `EmbeddingModel` with `sentence-transformers` backend and deterministic hashing fallback

- **Retrieval**
  - `retrieval/bm25.py` — sparse BM25 retrieval
  - `retrieval/dense.py` — dense retrieval over a vector store
  - `retrieval/hybrid.py` — hybrid fusion of sparse + dense (min-max normalized)
  - `retrieval/vectorstores.py` — Chroma / FAISS / in-memory stores with diagnostics + fallbacks
  - `retrieval/factory.py` — factory that instantiates a retriever based on config
  - `retrieval/hyde.py` — HyDE (Hypothetical Document Embeddings) + Reverse HyDE (Doc2Query) enrichment

- **Post-retrieval re-ranking**
  - `retrieval/reranker.py` — re-ranking methods:
    - cosine rerank (bi-encoder)
    - MMR (diversity-aware)
    - cross-encoder rerank (token-level relevance)

- **Generation & trust layer**
  - `models/llm.py` — `LLMGenerator` (Ollama/OpenAI/local-HF) + raw prompts + correction prompts
  - `models/hallucination.py` — `HallucinationDetector` (cosine + entity rule + optional LLM judge + optional NLI)
  - `models/trust.py` — `TrustAwareResponder` (adaptive response + LLM fallback + self-correction loop)

- **Evaluation & experiments**
  - `evaluation/metrics.py` — Precision@K/Recall@K, relevance, faithfulness, EM, token F1
  - `evaluation/evaluator.py` — runs the full QA loop and writes per-question records
  - `experiments/run_experiments.py` — runs sweeps and writes plots/CSVs to `results/`
  - `experiments/eval_chunking.py` — focused chunking + rerank comparison script

- **Interfaces**
  - `main.py` — CLI entrypoint + pipeline builder
  - `web_app.py` — FastAPI server + cached pipelines
  - `web/static/*` — vanilla HTML/CSS/JS frontend

---

## 3) Data Inputs and Formats

### 3.1 Retrieval documents

- `data/*.txt` and `data/*.md` are read as plain text.
- `.pdf` files are supported if `pypdf` is installed.
- `utils/document_loader.load_documents()` splits each file into sections separated by blank lines.
- Each section becomes a `Document(text, metadata)` with fields like:
  - `source` (file path)
  - `section` (section index)
  - optional `page` (for PDF)

### 3.2 QA dataset format (for evaluation)

The evaluator expects a CSV with these columns:

```
question, context, ground_truth
```

- `question` — the user query
- `context` — the gold evidence passage
- `ground_truth` — the reference answer

`utils/convert_squad.py` converts SQuAD JSON to this CSV and can also write a contexts-only text file for retrieval.

### 3.3 Chunk metadata

Chunking adds metadata that is useful for debugging and analysis:

- `chunk_strategy`: `fixed` or `recursive`
- `chunk_id`
- `token_count`
- optional `chunk_start_token`, `chunk_overlap_tokens`
- optional `contextual_summary` if contextual chunking is enabled

---

## 4) System Data Flow (End-to-End)

### 4.1 The core pipeline (what happens for one question)

At runtime, the pipeline is built once (or cached), then each query follows the same pattern:

1. **Load documents** → `utils/document_loader.load_documents()`
2. **Chunk documents** → `utils/document_loader.chunk_documents()`
3. *(Optional)* **Index-time enrichment**
   - **Contextual chunking:** `utils/document_loader.contextualize_chunks()`
   - **Reverse HyDE (Doc2Query):** `retrieval/hyde.generate_doc2query()`
4. **Embed chunks** → `models/embeddings.EmbeddingModel.encode([...])`
5. **Build retriever** → `retrieval/factory.build_retriever()`
6. *(Optional)* **HyDE query embedding** → `retrieval/hyde.resolve_hyde_embedding()`
7. **Retrieve evidence** → `retriever.search(question, top_k, ...)`
8. *(Optional)* **Re-rank evidence** → `main.apply_reranking()` → `retrieval/reranker.*`
9. **Answer + trust** → `models/trust.TrustAwareResponder.answer()`
   - may be **generative**, **extractive**, or **LLM-direct** depending on config and confidence
   - may run **NLI faithfulness check** and **self-correction loop** if enabled
10. **Return result**: `utils/schema.RagAnswer` + `RetrievedDocument[]` + diagnostics

### 4.2 Mermaid workflow (query path)

```mermaid
flowchart TD
  Q[User Question] --> HYDE{HyDE enabled?}
  HYDE -- yes --> H1[HyDE embedding via LLMGenerator.generate_with_raw_prompt]
  HYDE -- no --> R0[Use question text as query]

  H1 --> RET[Retriever.search]
  R0 --> RET

  RET --> RR{Rerank enabled?}
  RR -- no --> TRUST[TrustAwareResponder.answer]
  RR -- yes --> RK[apply_reranking: cosine/MMR/cross-encoder]
  RK --> TRUST

  TRUST --> OUT[RagAnswer + Evidence + Diagnostics]
```

---

## 5) Why Each Component Exists (Design Rationale)

### 5.1 Chunking: `fixed` vs `recursive`
Chunking is critical because retrieval operates on chunks, not whole documents.

- **Fixed chunking** (`chunk_fixed`) is a simple baseline: sliding token window with overlap.
  - **Why use it:** predictable, fast, easy to compare.
  - **Trade-off:** can break sentences and reduce semantic coherence.

- **Recursive chunking** (`chunk_recursive`) is sentence-aware packing.
  - **Why use it:** keeps chunks semantically coherent; improves dense retrieval quality.
  - **Trade-off:** slightly more processing; chunks vary in composition.

### 5.2 Contextual chunking (index-time enrichment)
`contextualize_chunks()` optionally prepends a 1-sentence LLM summary of a source document to each chunk.

- **Why use it:** dense embeddings benefit from “topic hints”; this shifts chunk vectors toward query-relevant regions.
- **Why index-time:** summary is computed once per source file, not per query.

### 5.3 Retrieval: BM25 vs Dense vs Hybrid
- **BM25** (sparse): strong for exact keywords, names, IDs.
- **Dense**: strong for paraphrases and semantic matches.
- **Hybrid**: combines both using min-max normalization + a configurable weight.

Hybrid details:

- `HybridRetriever` normalizes sparse and dense scores independently to [0, 1].
- Final score is `(1 - dense_weight) * sparse + dense_weight * dense`.

**Why hybrid exists in this project:** it reduces failure modes where either pure sparse or pure dense retrieval misses the relevant evidence.

### 5.4 Vector store backends (Chroma / FAISS / memory)
Vector search is an engineering dependency; this project supports multiple backends and fallbacks.

- **Chroma**: convenient features + optional persistence.
- **FAISS**: fast CPU similarity search.
- **Memory**: always works, great for tests and fallback.

**Why diagnostics matter:** each store reports `vector_db_requested`, `vector_db_actual`, and whether a fallback occurred.

### 5.5 HyDE + Reverse HyDE (Doc2Query)
`retrieval/hyde.py` implements two complementary ideas:

- **HyDE (query-time):** generate a hypothetical answer passage and embed that instead of the question.
  - **Why:** questions and answer passages occupy different regions in embedding space; HyDE makes the query “passage-shaped”.
  - **Modes:** `standard`, `multi_perspective`, `auto` (routes by query complexity).

- **Reverse HyDE / Doc2Query (index-time):** generate synthetic questions for each chunk and append them to chunk text before embedding.
  - **Why:** improves question↔question matching with **zero query-time cost**.

### 5.6 Re-ranking (cosine / MMR / cross-encoder)
Retrieval gives a *candidate set*. Re-ranking improves the ordering/selection of evidence.

- **Cosine rerank:** fast second-stage rescoring using the same embedder.
- **MMR:** improves diversity when chunks overlap heavily.
- **Cross-encoder rerank:** most accurate; jointly encodes (query, doc) with token-level attention.

### 5.7 Trust-aware answering (core novelty)
`models/trust.py` makes answering conditional on trust signals.

The trust layer computes:

- `retrieval_similarity`: best retrieved score
- `answer_similarity`: groundedness signal from hallucination detector
- `query_context_sim`: ensures the retrieved context is actually about the question

Confidence is:

```
confidence = alpha * clip01(retrieval_similarity) + beta * clip01(answer_similarity)
```

The trust layer also uses:

- `threshold` to switch between generative/extractive in `adaptive` mode
- `llm_fallback_threshold` to allow an LLM-direct answer if evidence is weak

Then it selects:

- **response_mode**: `generative` | `extractive` | `adaptive` (auto-switch)
- **chat_mode**: `rag_only` | `llm_only` | `auto` (LLM-direct fallback when confidence is low)

### 5.8 Hallucination detection + NLI + self-correction
`models/hallucination.py` can combine:

- cosine(answer, context)
- entity-introduction rule
- optional LLM judge
- **optional NLI contradiction check** (cross-encoder NLI)

If hallucination is detected and `enable_self_correction` is enabled, the trust layer can call:

- `LLMGenerator.generate_correction()`

to revise the answer using only the evidence.

---

## 6) Workflows (CLI, Web App, Experiments)

### 6.1 CLI workflow (`main.py`)

1. `load_config(config.yaml)`
2. `build_pipeline(config)`
   - load docs → chunk → (optional) contextual chunking → (optional) reverse hyde
   - build embedder, retriever, responder
3. *(Optional)* HyDE query embedding
4. `retriever.search(question, top_k, hyde_embedding=...)`
5. `apply_reranking()`
6. `TrustAwareResponder.answer()`
7. Print answer + diagnostics + top evidence

Run:

```powershell
python main.py --question "How does TrustRAG decide between generative and extractive?"
```

Notes:

- `--config` defaults to `config.yaml` (see `parse_args()` in `main.py`).
- The CLI prints diagnostics from both the retriever and the LLM/embedding stack.

### 6.2 Web workflow (`web_app.py` + `web/static/*`)

- FastAPI exposes:
  - `GET /` → serves `web/static/index.html`
  - `POST /api/ask` → main inference endpoint
  - `POST /api/reload` → clears cached pipelines

Key design:

- `_get_pipeline()` is `@lru_cache(maxsize=24)` keyed by UI settings.
- UI toggles are merged into config using `deep_update()`.
- The cache key includes model name, retrieval method, vector DB, rerank mode,
  HyDE toggles, NLI and self-correction flags, and threshold values.

Run:

```powershell
uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Open: `http://127.0.0.1:8000`

### 6.3 Web API contract (request/response)

`POST /api/ask` accepts:

- `question` (string, required)
- `embedding_allow_download` (bool)
- `chat_mode` (`rag_only` | `llm_only` | `auto`)
- `retrieval_method` (`bm25` | `dense` | `hybrid`)
- `vector_db` (`chroma` | `faiss` | `memory`)
- `response_mode` (`generative` | `extractive` | `adaptive`)
- `provider` (`ollama` | `local` | `openai`)
- `ollama_model` (string)
- `top_k` (int)
- `threshold` (float)
- `chunk_strategy` (`fixed` | `recursive`)
- `rerank` (bool)
- `rerank_method` (`cosine` | `mmr` | `cross_encoder`)
- `hyde` (bool)
- `hyde_mode` (`standard` | `multi_perspective` | `reverse` | `auto`)
- `enable_nli` (bool)
- `enable_self_correction` (bool)

Response includes:

- `answer`, `mode`, `confidence`, `hallucination_flag`
- `retrieval_similarity`, `answer_similarity`, `query_context_sim`
- `retrieval_verdict`, `answer_source`, `is_grounded`
- `diagnostics` (embedding, vector store, LLM provider, etc.)
- `settings` (resolved config values)
- `evidence[]` (ranked chunks with `text`, `score`, `source`, `metadata`)

### 6.4 Experiments workflow (`experiments/run_experiments.py`)

1. Load config
2. Load docs and chunk once
3. For each combination of retrieval method / vector DB / response mode:
   - build retriever
   - run `evaluation/evaluator.evaluate_qa()`
   - compute metrics
4. Save:
   - `results/detailed_results.csv`
   - `results/summary_results.csv`
   - plots (accuracy/hallucination/latency/etc.)

Important notes:

- The experiment runner uses `chunk_documents()` only; it does not call
  `contextualize_chunks()` or `generate_doc2query()`.
- `evaluate_qa()` calls `retriever.search(question, top_k)` without HyDE embeddings.
  If you want HyDE in experiments, you must wire it in explicitly.

Run:

```powershell
python experiments/run_experiments.py --config config.yaml
```

### 6.5 Chunking comparison workflow (`experiments/eval_chunking.py`)

Compares:
- fixed
- recursive
- recursive + rerank

Outputs `results/chunking_comparison.csv`.

---

## 7) File-wise Workflow (Who Calls Who)

This section is meant to help you explain **module relations** clearly in a viva.

### 7.1 Orchestration files

- `main.py`
  - calls: `utils/config.load_config` → `utils/document_loader.*` → `models/llm.LLMGenerator` → `retrieval.hyde.*` (optional) → `models/embeddings.EmbeddingModel` → `retrieval/factory.build_retriever` → `models/trust.TrustAwareResponder` → `retrieval/reranker.*` (optional)

- `web_app.py`
  - calls: `utils/config.load_config/deep_update` → `main.build_pipeline` (cached) → same pipeline path as CLI
  - serves UI assets from `web/static/*`

### 7.2 Core data types

- `utils/schema.py`
  - `Document`: produced by loader + chunking, consumed by retrieval/vector stores
  - `RetrievedDocument`: produced by retrievers + rerankers, consumed by trust layer
  - `RagAnswer`: produced by trust layer, returned to CLI/web/evaluator

### 7.3 Retrieval chain

- `retrieval/factory.py`
  - builds `BM25Retriever` + `DenseRetriever` (+ `HybridRetriever`)

- `retrieval/bm25.py`
  - consumes `Document[]`
  - produces `RetrievedDocument[]`

- `retrieval/dense.py`
  - consumes `Document[]` + `EmbeddingModel`
  - calls `retrieval/vectorstores.build_vector_store`
  - provides `search()` and `search_by_vector()` (for HyDE)

- `retrieval/hybrid.py`
  - calls both BM25 and dense, fuses scores
  - accepts `hyde_embedding` to route dense retrieval through `search_by_vector`

- `retrieval/vectorstores.py`
  - stores vectors + docs
  - returns nearest neighbors as `RetrievedDocument[]`
  - reports diagnostics about fallback backends

- `retrieval/reranker.py`
  - takes a list of `RetrievedDocument` and reorders/filters

- `retrieval/hyde.py`
  - consumes `LLMGenerator.generate_with_raw_prompt()` + `EmbeddingModel.encode()`
  - returns a query embedding to drive dense retrieval
  - can enrich chunks with Doc2Query at index time

### 7.4 Trust / generation chain

- `models/llm.py`
  - used by: `retrieval/hyde.py`, `utils/document_loader.contextualize_chunks`, `models/trust.py`
  - key methods: `generate()`, `generate_direct()`, `generate_with_raw_prompt()`, `generate_correction()`

- `models/hallucination.py`
  - used by: `models/trust.py`
  - outputs hallucination flags + similarity diagnostics; optional NLI model

- `models/trust.py`
  - central decision logic:
    - choose RAG vs LLM-direct (`chat_mode`)
    - choose generative vs extractive (`response_mode`)
    - compute confidence + verdict
    - optional self-correction loop

---

## 8) Diagnostics and Fallbacks (Reliability Details)

This project is designed to keep working even when dependencies are missing.
Each module emits diagnostics so you can see which path was taken.

### 8.1 Embedding diagnostics

From `EmbeddingModel.diagnostics()`:

- `embedding_model` — configured model name
- `embedding_backend` — `sentence_transformers` or `hashing_fallback`
- `embedding_fallback_used` — true if hashing fallback used
- `embedding_load_error` — error message when loading failed

### 8.2 Vector store diagnostics

From `vector_store_diagnostics()`:

- `vector_db_requested` — the backend requested in config
- `vector_db_actual` — the backend actually used
- `vector_db_fallback_used` — true when falling back to in-memory
- `vector_db_load_error` — exception string if backend failed to load

### 8.3 LLM diagnostics

From `LLMGenerator.diagnostics()`:

- `llm_provider_requested` — `ollama` | `openai` | `local`
- `llm_provider_actual` — actual provider used or fallback path
- `llm_model` — model name
- `llm_fallback_used` — true when extractive fallback is used
- `llm_error` — error message if provider failed

### 8.4 Trust verdict diagnostics

`TrustAwareResponder` returns:

- `query_context_sim` — cosine similarity between query and retrieved context
- `retrieval_verdict` — `low_context_relevance` | `possible_hallucination` | `valid`
- `hallucination_flag` — final hallucination indicator

### 8.5 Fallback paths (what happens when something fails)

- Embedding model fails to load → deterministic hashing embeddings.
- Chroma/FAISS fails to initialize → memory vector store.
- Cross-encoder rerank fails to load → return top-N from original retrieval scores.
- LLM provider fails → extractive sentence answer (or a safe fallback message).

---

## 9) Configuration Cheat Sheet (Most Important Knobs)

### 9.1 Data and chunking

- `data.documents_path` — path to retrieval corpus (`.txt/.md/.pdf`)
- `data.dataset_path` — QA CSV for evaluation
- `data.chunk_strategy` — `fixed` | `recursive`
- `data.chunk_size` — target token count per chunk
- `data.chunk_overlap` — overlap tokens between chunks
- `data.contextual_chunking` — index-time LLM summary prefix

### 9.2 Embeddings

- `embedding.model_name` — SentenceTransformers model name
- `embedding.allow_download` — allow model download (otherwise offline)
- `embedding.fallback_dim` — hashing fallback vector size

### 9.3 Retrieval

- `retrieval.method` — `bm25` | `dense` | `hybrid`
- `retrieval.vector_db` — `chroma` | `faiss` | `memory`
- `retrieval.vector_db_path` — Chroma persistence path
- `retrieval.top_k` — number of chunks retrieved
- `retrieval.hybrid_dense_weight` — weight for dense score in hybrid

### 9.4 HyDE and Doc2Query

- `retrieval.hyde` — enable HyDE
- `retrieval.hyde_mode` — `standard` | `multi_perspective` | `reverse` | `auto`
- `retrieval.hyde_num_perspectives` — number of perspectives for multi-mode
- `retrieval.reverse_hyde` — enable Doc2Query at index time
- `retrieval.reverse_hyde_num_queries` — synthetic questions per chunk

### 9.5 Re-ranking

- `retrieval.rerank` — enable re-ranking
- `retrieval.rerank_top_n` — number of chunks kept after re-ranking
- `retrieval.rerank_method` — `cosine` | `mmr` | `cross_encoder`
- `retrieval.rerank_mmr_lambda` — MMR relevance/diversity trade-off
- `retrieval.cross_encoder_model` — model name for cross-encoder reranking

### 9.6 Generation

- `generation.provider` — `ollama` | `local` | `openai`
- `generation.ollama_model` / `generation.ollama_host`
- `generation.local_model_name` — HF model for local pipeline
- `generation.openai_model`
- `generation.max_new_tokens`, `generation.temperature`, `generation.request_timeout_sec`

### 9.7 Trust layer

- `trust.chat_mode` — `rag_only` | `llm_only` | `auto`
- `trust.response_mode` — `generative` | `extractive` | `adaptive`
- `trust.alpha`, `trust.beta` — confidence weighting
- `trust.threshold`, `trust.llm_fallback_threshold`
- `trust.hallucination_threshold`
- `trust.query_context_threshold`
- `trust.enable_llm_judge`
- `trust.enable_nli`, `trust.nli_model`
- `trust.enable_self_correction`, `trust.max_corrections`

### 9.8 Experiments

- `experiments.output_dir` — where CSVs and plots are written
- `experiments.eval_limit` — limit number of QA rows
- `experiments.retrieval_methods`, `experiments.vector_dbs`, `experiments.response_modes`

---

## 10) Outputs (What gets produced where)

- `results/summary_results.csv` — aggregated experiment metrics
- `results/detailed_results.csv` — per-question results (useful for error analysis)
- `results/*.png` — plots generated by `experiments/run_experiments.py`

- `results/chunking_comparison.csv` — produced by `experiments/eval_chunking.py`

---

## 11) Testing and Validation

- `tests/smoke_test.py` builds a minimal pipeline and ensures an answer is produced.
- The test forces:
  - `vector_db = memory` (no external DB needed)
  - `generation.provider = local` (no remote LLM required)

Run:

```powershell
python -m pytest -q
```

If you use a virtual environment, run pytest through that interpreter.

---

## 12) Quick “Explain in Viva” Script (Short Version)

1. “We load documents and chunk them (fixed/recursive).”
2. “We embed chunks using SentenceTransformers with a hashing fallback.”
3. “We retrieve evidence using BM25/dense/hybrid; hybrid fuses sparse + dense.”
4. “We optionally enhance retrieval using HyDE and/or Doc2Query.”
5. “We optionally re-rank using cosine/MMR/cross-encoder.”
6. “We compute trust signals (retrieval similarity, answer-context similarity, query-context similarity), then adaptively choose generative/extractive or LLM-direct.”
7. “We detect hallucination using cosine+rules+optional NLI and can self-correct hallucinated generative answers.”
8. “We prove improvement via experiments producing summary/detailed CSVs and plots.”
