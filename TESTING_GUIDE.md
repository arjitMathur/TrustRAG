# TrustRAG Terminal Testing Guide

Use this file when you want to run SQuAD validation from PowerShell.

## 1. Activate Environment

```powershell
cd D:\NLP\project
conda activate trustrag
```

## 2. Current Default Setup

`config.yaml` currently uses:

```yaml
data:
  documents_path: data/squad_small_contexts.txt
  dataset_path: data/squad_small.csv
  chunk_unit: tokens
  chunk_size: 180
  chunk_overlap: 40

retrieval:
  method: hybrid
  vector_db: chroma
  vector_db_path: .chroma_squad_v2
  top_k: 3
```

Meaning:

- SQuAD contexts are indexed into ChromaDB.
- Chunking is token-based, sentence-aware, with 180-token chunks and 40-token overlap.
- Hybrid retrieval combines BM25 and dense vector retrieval.
- The default experiment evaluates 30 rows for a fast validation run.
- On this machine, Chroma persistent storage may report `disk I/O error`. If that happens, TrustRAG automatically uses `chroma_ephemeral` and prints that in Runtime diagnostics.

## 3. Run One Sample Query

```powershell
python main.py --question "Which NFL team represented the AFC at Super Bowl 50?"
```

Check the `Runtime diagnostics` section. Important fields:

```text
embedding_backend
embedding_fallback_used
vector_db_requested
vector_db_actual
vector_db_fallback_used
llm_provider_actual
llm_fallback_used
```

## 4. Run Fast SQuAD Validation

```powershell
python experiments\run_experiments.py --config config.yaml
```

Outputs:

```text
results/summary_results.csv
results/detailed_results.csv
results/summary_table.png
results/squad_answer_metrics.png
results/retrieval_performance.png
results/hallucination_rate.png
results/latency_comparison.png
```

Core metrics:

```text
exact_match
f1
faithfulness
precision_at_k
recall_at_k
ndcg
hallucination_rate
```

## Dynamic Data Updates In Web App

The web app caches built pipelines for speed. If you change files while the server is running:

```text
add/edit/delete files under data.documents_path
```

then click:

```text
Reload Documents
```

This clears cached pipelines. The next question will:

```text
reload documents
chunk text
create embeddings
rebuild Chroma/FAISS/memory index
answer using the updated files
```

If you change `config.yaml` paths or chunking settings, restarting the server is still the cleanest option.

## 5. Run Full SQuAD Dev Dataset

Full files already exist:

```text
data/squad_dev.csv
data/squad_dev_contexts.txt
```

To run the full dev set, edit `config.yaml`:

```yaml
data:
  documents_path: data/squad_dev_contexts.txt
  dataset_path: data/squad_dev.csv

experiments:
  eval_limit:
```

Leave `eval_limit` blank or remove the line.

Then run:

```powershell
python experiments\run_experiments.py --config config.yaml
```

Warning: full SQuAD dev has 10,570 QA rows. If Ollama is used for generation, this can be slow.

## 6. Compare Retrieval Methods

For a comparison run, edit:

```yaml
experiments:
  eval_limit: 300
  retrieval_methods: [bm25, dense, hybrid]
  vector_dbs: [chroma, faiss]
  response_modes: [adaptive]
```

Then run:

```powershell
python experiments\run_experiments.py --config config.yaml
```

Notes:

- BM25 does not use a vector database, so its vector DB appears as `none`.
- ChromaDB stores vectors in the folder set by `retrieval.vector_db_path`.
- FAISS is CPU-only in the current environment.

## 7. Compare Response Modes

Edit:

```yaml
experiments:
  eval_limit: 300
  retrieval_methods: [hybrid]
  vector_dbs: [chroma]
  response_modes: [generative, extractive, adaptive]
```

Then run:

```powershell
python experiments\run_experiments.py --config config.yaml
```

## 8. If ChromaDB Fails

If diagnostics show:

```text
vector_db_requested: chroma
vector_db_actual: memory
vector_db_fallback_used: True
```

Then ChromaDB failed and memory fallback was used.

If diagnostics show:

```text
vector_db_actual: chroma_ephemeral
```

Then persistent ChromaDB failed, but Chroma's ephemeral backend worked. This is still Chroma-based vector search, but it is not saved on disk.

Try:

```powershell
Stop all uvicorn/python processes using the project.
```

Then change to a fresh Chroma folder:

```yaml
retrieval:
  vector_db_path: .chroma_squad_v3
```

Run again.

## 9. Rebuild SQuAD Files

Small subset:

```powershell
python utils\convert_squad.py --input data\dev-v1.1.json --output data\squad_small.csv --contexts-output data\squad_small_contexts.txt --limit 300
```

Full dev set:

```powershell
python utils\convert_squad.py --input data\dev-v1.1.json --output data\squad_dev.csv --contexts-output data\squad_dev_contexts.txt
```
