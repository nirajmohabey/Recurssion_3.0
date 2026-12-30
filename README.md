# Document search and question answering

## 1. Executive summary

Index a text collection in FAISS, retrieve passages, and answer questions with Flan-T5-small by default. The evaluation compares answers with and without retrieved passages.

## 2. Problem

Teams need a **reproducible baseline** for: (1) semantic search over a document store, (2) extractive-style grounding via retrieved chunks, and (3) short **generative** answers conditioned on those chunks—without tying the implementation to notebooks, mock UIs, or hard-coded paths. This project encodes paths and hyperparameters in **YAML**, keeps artifacts under `outputs/`, and separates **data loading**, **embedding**, **retrieval**, **generation**, and **API** concerns.

## 3. System architecture

| Layer | Role |
|--------|------|
| `configs/` | `default.yaml` + loader that resolves all paths relative to the project root |
| `pipeline/` | Corpus I/O (`data_loader.py`), cleaning/chunking (`preprocess.py`). Passages longer than the encoder reads are split at word borders, FAISS build/persist (`indexing.py`), stack wiring (`stack.py`) |
| `embeddings/` | `SentenceTransformer` batch encoding, L2-normalized vectors, optional disk cache under `outputs/cache/emb/` |
| `retrieval/` | `FaissVectorStore` (`IndexFlatIP`), `RetrievalService` (timed query → top-k hits) |
| `generation/` | `Summarizer` (seq2seq), `RAGPipeline` (instrumented retrieve → prompt → generate) |
| `evaluation/` | ROUGE-L, recall@k / MRR, answer analysis, JSON report writer |
| `api/` | FastAPI app (`main.py`), request telemetry (`telemetry.py`) |
| `tests/` | Pytest coverage for loader, embeddings, retrieval, generation, metrics, analysis |
| `data/` | Sample CSV corpus and eval JSON (with optional `relevant_chunk_ids` for retrieval metrics) |
| `outputs/` | FAISS index, corpus metadata JSON, embedding cache, `evaluation.json` |

Startup checks the ordered chunk IDs and text, preprocessing options, encoder identity and FAISS file checksum before reusing an index. Old metadata and damaged or mismatched pairs are rebuilt from the current corpus. The default encoder uses a pinned model revision. Update the revision when changing the model. If you manage mutable local model files, change the model path when replacing weights.

## 4. Retrieval-augmented generation

1. **Embed** the query with the same encoder used for the corpus.  
2. **Search** FAISS for top-k normalized vectors (higher inner product = closer in cosine terms).  
3. **Prompt** the generator to copy a relevant sentence from the supplied excerpts. If the model returns only the opening words of a single complete sentence, the pipeline can supply the rest from that visible excerpt. The API and evaluation report flag this as `completed_from_excerpt`.
4. Return the **answer**, **retrieved chunks** (with **per-chunk explainability**), **similarity scores**, **phase timings**, and aggregate **explainability** metadata.

The `/rag` response lists only excerpts actually included in the prompt. Use `/search` for the complete retrieval list. Evaluation uses `retrieved_chunk_ids` for ranking metrics and `citations` for prompt attribution. With no usable context, generation uses a fallback prompt with no citations. If that prompt is also too long the pipeline abstains.

## 5. Evaluation

`evaluation/runner.py` loads `data/eval_sample.json`: 30 questions, each labeled with the passages that answer it, over a bundled corpus of 40 passages about search and language models. Several passages cover neighboring topics, so a search can return the wrong one. With the default encoder, 62% of the labeled passages rank first and 87% are in the top 5 (MRR 0.74, measured December 2026). If the language model fails, the run stops instead of scoring the failure. Each item should include:

- `query`, `reference_answer`  
- Optional `relevant_chunk_ids`: list of `chunk_id` strings that are **relevant** for that query (for **recall@k** and **MRR**).

The runner:

- Generates **no-context** and **RAG** answers.  
- Computes **ROUGE-L F1** vs the reference for both.  
- Aggregates **mean inner-product score** over retrieved hits.  
- Reports recall at 1, 3, 5 and the configured search depth up to that depth. A depth that returns the whole corpus is left out, because its recall is always 100%. Each query’s recall is the fraction of distinct relevant IDs retrieved. MRR uses the first relevant rank.
- Writes **`answer_analysis`**: per-item paths (`no_context` / `rag`) with lengths, compression ratios, query–answer token Jaccard, and **context utilization** (token overlap proxy); plus **aggregate** means and explicit **definitions**.

Results: **`outputs/evaluation.json`** (path overridable in config).

```bash
python -m evaluation.runner
```

### Evaluation strategy

- **ROUGE-L** is used as a **cheap, reproducible** lexical overlap signal between a reference string and the model output. It correlates weakly with factual correctness and does **not** measure faithfulness to retrieved passages.  
- **recall@k** and **MRR** require **manual** `relevant_chunk_ids` aligned to your corpus. They measure **retrieval ranking quality under your labels**, not end-user satisfaction.  
- **Context utilization** (token overlap between retrieved text and the answer) is a **heuristic**: a high score does not prove the model reasoned correctly; a low score may still be valid if the answer paraphrases heavily.  
- Offline JSON eval sets are **small and static**; they are useful for regression checks, not for production quality gates without expansion and human review.

## 6. API

**Run** (from repository root):

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Host and port default from `configs/default.yaml` but uvicorn CLI overrides the port if specified.

Each worker serves one configured corpus. Set `RAG_CORPUS_TOKEN` to a private random bearer token of at least 32 characters before startup. A separate `RAG_CITATIONS_TOKEN` can grant access to answers, IDs and scores without exposing raw passages. Issue either token only to people authorized for that corpus. Use separate deployments and distinct tokens for different corpora. Unconfigured credentials grant no access. Keep the server on loopback or behind a trusted TLS proxy.

Search and RAG omit passage text by default. Only full-access callers can set `"include_text": true`. Summarization remains available for submitted text. Requests are limited to 32 KiB. Queries allow 1,024 characters, 2,048 bytes and up to 256 model tokens. Summaries allow 8,192 characters, 16 KiB and 512 model tokens including the template. Each worker admits one inference at a time, up to 12 per client address and 60 total per minute. A 30-second deadline signals cancellation. The slot stays occupied until native work returns.

Example requests after the server is listening (single-line `curl`):

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics
curl -s -X POST http://127.0.0.1:8000/summarize -H "Content-Type: application/json" -d '{"text":"The Eiffel Tower opened in 1889 in Paris."}'
curl -s -X POST http://127.0.0.1:8000/search -H "Authorization: Bearer $RAG_CORPUS_TOKEN" -H "Content-Type: application/json" -d '{"query":"FAISS vectors","top_k":3}'
curl -s -X POST http://127.0.0.1:8000/rag -H "Authorization: Bearer $RAG_CORPUS_TOKEN" -H "Content-Type: application/json" -d '{"query":"What does this system expose over HTTP?","top_k":4}'
```

PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics
Invoke-RestMethod http://127.0.0.1:8000/summarize -Method Post -ContentType "application/json" -Body '{"text":"Short text about Paris."}'
```

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness |
| GET | `/metrics` | Uptime, RAG request count, **average** embedding / retrieval / generation / total latency (ms), **approx. QPS** since process start, last RAG timings |
| POST | `/summarize` | Body: `{"text": "..."}` → `{"summary": "..."}` |
| POST | `/search` | Body: `{"query": "...", "top_k": 5}` → ranked chunks |
| POST | `/rag` | Body: `{"query": "...", "top_k": 5}` → see below |

**`/rag` response** (shape):

- `answer` — model output (or a **safe fallback** string if decoding is empty).  
- `retrieved_chunks` — list of `{ chunk_id, text, similarity_score, rank, selection_reason }`.  
- `similarity_scores` — same scores in rank order (convenience for plotting).  
- `top_similarity_score` — max score among retrieved chunks (0 if none).  
- `explainability` — `why_these_chunks`, `top_similarity_score`, `retrieval_method`, `caveat` (similarity ≠ correctness).  
- `processing_time_ms`, `embedding_time_ms`, `retrieval_time_ms`, `generation_time_ms` — wall-time breakdown for the request.

**Validation:** Whitespace-only `query` or `text` returns **422** with a clear validation message.

## 7. Performance

- **Batch embedding** via `SentenceTransformer.encode` with configurable `batch_size` / `encode_batch_size`.  
- The disk cache stores corpus vectors by text, encoder identity and normalization mode. Query vectors stay in memory.
- **FAISS `IndexFlatIP`** on normalized vectors: exact search; complexity scales linearly with corpus size.  
- **`/metrics`** exposes **rolling averages** of RAG phase latencies and **approximate QPS** (`rag_requests / uptime`) for a single process; multi-worker deployments should aggregate externally.

## 8. System design decisions

| Decision | Rationale | Tradeoff |
|----------|-----------|----------|
| **`all-MiniLM-L6-v2`** | Strong speed/size vs quality for English semantic search; widely used baseline; 384-d vectors keep memory predictable. | Worse than larger encoders on nuanced or multilingual queries; domain shift hurts without fine-tuning. |
| **FAISS `IndexFlatIP` + L2-normalized vectors** | Simple, deterministic, **exact** top-k; inner product equals cosine similarity on unit vectors; easy to persist and reload. | **O(n)** per query vs ANN (IVF/HNSW); RAM grows linearly with corpus; not ideal for very large indexes. |
| **Flan-T5–small** | Instruction-tuned seq2seq; runs on CPU for demos; clear “prompt → answer” contract. | Short context window; small models **hallucinate** more than frontier LLMs; not a chat model. |
| **RAG over prompt stuffing** | Minimal moving parts: no reranker, no hybrid sparse+dense in v1—easier to reason about failures. | Retrieval errors propagate; no cross-encoder rerank; keyword misses possible. |
| **Telemetry in-process** | Zero extra infrastructure; good for portfolio clarity and debugging. | Not a replacement for **OpenTelemetry**, log aggregation, or dashboards in real production. |

## 9. Limitations

- **Hallucination risk:** The generator can **ignore or misinterpret** retrieved text; similarity scores and ROUGE do **not** certify factual correctness.  
- **Retrieval dependency:** Wrong or empty retrieval **caps** answer quality; there is no fallback web search or structured KB.  
- **Dataset / eval limitations:** Sample corpus and eval JSON are **tiny**; metrics are **point estimates**, not confidence intervals; `relevant_chunk_ids` are **subjective** labels.  
- **Exact flat index** — latency and memory scale linearly with corpus size; no approximate ANN tuning yet.  
- **No** auth, rate limiting, or multi-tenant isolation on the API.  
- **No** streaming responses or async generation in the API layer.  
- **English-centric** defaults; multilingual behavior not evaluated.  
- Long records continue in additional chunks. Generation fits ranked excerpts into 3,000 context characters and the generator token budget, reserving room for the question.
- **Single-process metrics** (`/metrics`) are **not** consistent across multiple Uvicorn workers without external aggregation.

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Point `configs/default.yaml` → `data.input_path` at your CSV/JSON/TXT corpus (must include a `text` field / column).

## Tests

```bash
pytest
```

First run downloads `sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-small`.

## Repository layout (rename)

The canonical project name is **Content_Intelligence_RAG_Platform**. If your checkout folder still uses a legacy name, rename the directory locally to match your org’s convention; all paths inside the app are resolved from the config loader’s project root, not from the folder name.
