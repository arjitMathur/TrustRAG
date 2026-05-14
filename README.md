# TrustRAG: A Trust-Aware RAG System with Adaptive Response and Evaluation Study

TrustRAG is a modular research-oriented Retrieval-Augmented Generation project. It compares sparse, dense, and hybrid retrieval; ChromaDB and FAISS vector stores; response modes; and hallucination detection with a trust-aware adaptive response layer.

## Core Idea

The adaptive layer computes:

```text
confidence = alpha * retrieval_similarity + beta * answer_similarity
```

If confidence is above the configured threshold, TrustRAG returns a generative answer. Otherwise it returns an extractive answer directly from retrieved evidence.

## Project Structure

```text
project/
  data/                 sample documents and QA data
  retrieval/            BM25, dense, hybrid retrieval and vector stores
  models/               embeddings, LLM wrapper, hallucination detector, trust layer
  evaluation/           retrieval, generation, hallucination metrics
  experiments/          experiment runner and graph generation
  utils/                config and document loading helpers
  results/              generated CSV tables and plots
  main.py               single-question RAG entrypoint
  config.yaml           experiment and pipeline configuration
```

## Setup

```bash
cd project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The code is defensive: if optional packages such as `sentence-transformers`, `chromadb`, `faiss`, or `transformers` are unavailable, it falls back to deterministic in-memory components for smoke testing. Install the requirements for full experiments.

TrustRAG can download the configured sentence-transformer model on the first run:

```yaml
embedding:
  allow_download: true
```

After the model is cached locally by Hugging Face, later runs can load it from disk. If you need a strictly offline run after caching, change `allow_download` to `false`.

To use uncached local LLM models, enable downloads explicitly:

```bash
set TRUSTRAG_ALLOW_MODEL_DOWNLOAD=1
```

## Run a Query

```bash
python main.py --question "How does TrustRAG decide between generative and extractive answers?"
```

## Run the Web App

```bash
conda activate trustrag
cd D:\NLP\project
uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

The web app supports three chat modes:

- `Auto Select`: use RAG when retrieved evidence is strong, otherwise ask the LLM directly.
- `RAG Only`: always answer from retrieved documents using the trust-aware RAG layer.
- `LLM Only`: ask the selected LLM directly without using retrieved context.

Use the `Download embedding model if missing` checkbox to control whether the configured sentence-transformer is allowed to download. When unchecked, TrustRAG only uses cached local embedding models and otherwise falls back to local hashing embeddings.

If you add, remove, or edit files under the configured `data.documents_path` while the web app is running, click `Reload Documents`. This clears the cached pipeline, and the next question reloads files, chunks text, rebuilds embeddings, and rebuilds the retriever/vector index.

## Run Experiments

```bash
python experiments/run_experiments.py --config config.yaml
```

Outputs are written to `results/`:

- `summary_results.csv`
- `detailed_results.csv`
- `accuracy_comparison.png`
- `hallucination_rate.png`
- `retrieval_performance.png`
- `latency_comparison.png`

## Data Format

QA files use CSV columns:

```text
question,context,ground_truth
```

You can replace `data/sample_docs.txt` and `data/sample_qa.csv` with SQuAD-derived rows, Natural Questions rows, or a custom dataset. For SQuAD, convert each item to one row where `question` is the question, `context` is the source paragraph, and `ground_truth` is the reference answer.

```bash
python utils/convert_squad.py --input path\to\dev-v1.1.json --output data\squad_qa.csv --limit 1000
```

For the included small SQuAD validation setup, `config.yaml` points to:

```yaml
data:
  documents_path: data/squad_small_contexts.txt
  dataset_path: data/squad_small.csv
```

## Configurable Components

Edit `config.yaml` to switch:

- `retrieval.method`: `bm25`, `dense`, `hybrid`
- `retrieval.vector_db`: `chroma`, `faiss`, `memory`
- `trust.chat_mode`: `rag_only`, `llm_only`, `auto`
- `trust.response_mode`: `generative`, `extractive`, `adaptive`
- `trust.alpha`, `trust.beta`, `trust.threshold`
- `generation.provider`: `ollama`, `local`, or `openai`

For Ollama generation, keep Ollama running and set the model name in `config.yaml`:

```yaml
generation:
  provider: ollama
  ollama_model: llama3.2
  ollama_host: http://127.0.0.1:11434
```

Use any model shown by:

```bash
ollama list
```

For OpenAI generation, set `OPENAI_API_KEY` and change `generation.provider` to `openai`.

## Metrics

Retrieval:

- Precision@k
- Recall@k
- nDCG
- latency

Generation:

- semantic answer relevance
- faithfulness
- exact match
- token F1

Hallucination:

- hallucination flag
- hallucination rate

## Notes for Research Use

The included sample data is intentionally tiny so the pipeline can be verified quickly. For a real study, use a larger QA benchmark such as SQuAD and report mean metrics over all configurations. The fallback embedding model is deterministic but not a substitute for sentence-transformer embeddings in final reported experiments.
