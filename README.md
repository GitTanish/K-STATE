<div align="center">

# 🧠 K-STATE: Async Corrective RAG Engine

### A high-concurrency, asynchronous RAG backend tailored for AI/ML technical literature and engineering infrastructure.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Async_Orchestration-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-0467DF?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

</div>

---

K-STATE is built on LangGraph and FastAPI to implement the Corrective RAG (CRAG) philosophy: it retrieves local evidence, evaluates quality, and dynamically corrects using web search only when retrieval fails.

## Key Architectural Features

* **Decoupled Domain Gatekeeping**: Uses a 3-tier taxonomy (`AI_THEORY`, `AI_INFRASTRUCTURE`, `OUT_OF_SCOPE`) to reject non-technical queries at the gate before consuming expensive LLM/compute resources.
* **Corrective RAG Pipeline**: Evaluates the relevance of retrieved chunks. If the retrieval is ambiguous, it autonomously rewrites the query and executes a targeted DuckDuckGo web search. If retrieval is incorrect, it refuses unhinged fallback generation and fails closed.
* **Fully Asynchronous Runtime**: Every stage—from vector lookups to third-party API invocations—is non-blocking. High-concurrency throughput is maintained via `asyncio`.
* **Resilient Model Routing**: Features a thread-safe `ModelRouter` with:
  - **Key Rotation**: Automatic failover across multi-provider API keys.
  - **Exponential Backoff**: 1s→8s with a double sweep over the provider/key matrix before giving up.
  - **LRU Client Caching**: Efficient memory management for inference clients.
  - **Token Accounting**: Provider usage metadata is captured per call; per-request deltas surface in API responses as `tokens_used`.
* **Efficiency-First Web Correction**: Dual-backend DuckDuckGo search (auto → html), trafilatura full-page extraction capped per page, TTL result cache, and recency windows applied only to temporal-classified queries.
* **Thread Persistence**: SQLite checkpointer (`AsyncSqliteSaver`) makes `thread_id` real — conversation state survives process restarts and is the foundation for multi-worker scale-out.
* **True Token Streaming**: `/query/stream` emits incremental synthesis tokens from the FINAL stage via SSE, not just node transitions.

---

## Architectural Workflow

The diagram below maps out exactly how requests flow from the initial gatekeeper down to unified generation or failure states:

```
                   START
                     │
             [check_domain_scope]
                     │
              route_by_domain()
                     ├──► (OUT_OF_SCOPE) ──► [fail] ──► END (Clean refusal)
                     │
         (AI_THEORY / AI_INFRASTRUCTURE)
                     │
                     ▼
                 [retrieve] (Hybrid local indexing & temporal checks)
                     │
         route_by_retrieval_quality()
                     ├──► (fail) ────────────────────► [fail] ──► END (Horizon refusal)
                     ├──► (refine) ───────┐            ▲
                     │                    ▼            │
               (eval_each_doc)        [refine]         │
                     │                    ▲            │
         route_by_evaluation_verdict()    │            │
                     ├──► (CORRECT) ──────┤            │
                     │                    │            │
             (AMBIGUOUS / INCORRECT)      │            │
                     │                    │            │
                     ▼                    │            │
              [rewrite_query]             │            │
                     │                    │            │
               [web_search]               │            │
                     │                    │            │
                     └────────────────────┘            │
                                          │            │
                                          ▼            │
                                      [generate] ──────┴──► END (Unified resolution)
```

### Flow Execution Breakdown

1. **The Domain Firewall (`check_domain_scope` $\rightarrow$ `route_by_domain`)**  
   The incoming question is immediately evaluated on a conceptual level. If the query falls out of scope, the graph short-circuits instantly to `fail` returning `verdict = "UNSUPPORTED"`.
2. **Local Hybrid Ingestion (`retrieve`)**  
   Valid AI queries trigger parallelized dense (`FAISS`) and sparse (`BM25`) local lookups. Complex questions are flagged here for the agentic decomposition loop downstream.
3. **Evidence Assessment Matrix (`eval_each_doc` $\rightarrow$ `route_by_evaluation_verdict`)**  
   Retrieved chunks are scored as a collective batch.
   - **High Density (`CORRECT`):** Bypasses the web entirely, filtering out noise in `refine` before generating.
   - **Partial Density (`AMBIGUOUS`):** Identifies gaps in local documentation, rewrites the query, and fires a targeted DuckDuckGo web search.
   - **Zero Density (`INCORRECT`):** Triggers `rewrite_query` $\rightarrow$ `web_search` as a primary fallback mechanism to recover answers from live web context.
4. **Unified Output Processing (`generate` / `fail`)**  
   Every structural end-state funnels through a specific formatting node before hitting `END`, passing `thread_id` session identifiers across all API endpoints for state persistence.

---

## Core Components

### 1. Hybrid Retrieval (FAISS + BM25 + RRF)
dense retrieval finds semantic meaning; BM25 finds exact keyword matches. Results are merged using **Reciprocal Rank Fusion (RRF)**:
$$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
This preserves relative rankings without needing manual weight tuning.

### 2. Multi-Turn Agentic Search Loop
For complex questions, K-State evaluates the context, identifies gaps, rewrites queries to search for missing information, and refines the accumulated context over multiple turns:
```
Turn 1: Eval Context -> "PARTIAL" (confidence: 0.22) -> Decompose -> Parallel Sub-Fetches -> Self-Edit Context
Turn 2: Eval Context -> "COMPLETE" (confidence: 0.85) -> Stop Early
```
This is concurrency-bounded using an `asyncio.Semaphore` (`max_concurrent_subqueries`).

### 3. Sentence-Level Refinement
Retrieval outputs are decomposed into individual sentences (minimum 25 characters), filtered by the LLM for relevance, and recomposed to eliminate clutter.

---

## Quick Start

### 1. Requirements
- Python 3.10+
- Optional: Redis Server (for caching)

### 2. Configuration
Copy the `.env.example` to `.env` and configure your keys:
```bash
CRAG_SECRET_TOKEN=your-secure-internal-token

# Groq keys - additional keys auto-discovered via numbered suffixes
GROQ_API_KEY=gsk_...
GROQ_API_KEY2=gsk_...
GROQ_API_KEY3=gsk_...

# Optional: OpenCode Zen gateway (free-tier models, e.g. x-preview-f-free)
OPENCODE_API_KEY=...

# Optional base URLs for proxy providers
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1
MORPH_API_BASE_URL=https://api.morphllm.com/v1

# Optional per-stage model overrides (provider:model format)
STAGE_INTENT_MODEL=groq:qwen/qwen3.6-27b
STAGE_QUERY_REWRITE_MODEL=groq:qwen/qwen3.6-27b
STAGE_DOC_GRADING_MODEL=groq:qwen/qwen3.6-27b
STAGE_REFINEMENT_MODEL=groq:qwen/qwen3.6-27b
STAGE_FINAL_MODEL=groq:qwen/qwen3.6-27b
```
All stages default to `groq:qwen/qwen3.6-27b` with reasoning hidden (`reasoning_format="hidden"`). Qwen models get reasoning stripped; `gpt-oss` models automatically receive `reasoning_effort="low"`.

### 3. Running the Engine
- **Start the Production Server**:
  ```bash
  python main.py --mode server --host 0.0.0.0 --port 8000
  ```
- **Run CLI Diagnostics**:
  ```bash
  python main.py --mode cli --question "What's Learned Approximate Inference?"
  ```

---

## Production Hardening

* **Fail-Closed Security**: If the `CRAG_SECRET_TOKEN` environment variable is missing, the server refuses to bind to the network and shuts down immediately to prevent public exposures.
* **Zero-Leakage Errors**: Global exception handlers mask internal stack traces, returning only a generic `InternalServerError` response payload to clients while logging detailed traces securely on the server.
* **Precision Latency**: Uses `time.perf_counter()` for high-precision, monotonic latency telemetry in API responses.
* **Token Accounting**: Router-level usage deltas give accurate per-request `tokens_used` from provider metadata.
* **Worker Isolation**: Currently optimized for a single-worker uvicorn setup to prevent race conditions in in-memory caches. Thread state itself persists to SQLite (swap to Postgres for scale-out).

---

## API Documentation

All endpoints require authentication via the `X-API-KEY` header matching your configured `CRAG_SECRET_TOKEN`.

### `POST /query`
Submit a question:
```bash
curl -X POST http://localhost:8000/query \
  -H "X-API-KEY: your-secure-internal-token" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is SGD?", "use_cache": true}'
```

```json
{
  "question": "What is SGD?",
  "answer": "Stochastic Gradient Descent (SGD) is an optimization method...",
  "verdict": "CORRECT",
  "reason": "",
  "agentic_turns": 0,
  "cached": false,
  "latency_ms": 3120.4,
  "tokens_used": 150
}
```

### `POST /query/stream`
Stream response as Server-Sent Events (SSE). Event types:
- `start` / `end` — stream lifecycle
- `stage` — node transition (`{"node": "retrieve"}`)
- `verdict` — evidence verdict (`CORRECT`/`AMBIGUOUS`/`INCORRECT`/`UNSUPPORTED`)
- `token` — incremental synthesis tokens from the FINAL stage (`{"content": "..."}`)
- `result` — fully assembled answer
- `error` — masked failure signal

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "X-API-KEY: your-secure-internal-token" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is SGD?"}'
```

```
data: {"type": "start"}
data: {"type": "stage", "node": "check_domain_scope"}
data: {"type": "stage", "node": "retrieve"}
...
data: {"type": "token", "content": "Stochastic"}
data: {"type": "token", "content": " Gradient"}
data: {"type": "result", "answer": "Stochastic Gradient Descent..."}
data: {"type": "end"}
```

---

## Configuration

Settings are declared in [config.py](config.py):
* `upper_th`: Score threshold for local document confidence (default `0.7`).
* `lower_th`: Threshold below which a fallback search is triggered (default `0.1`).
* `doc_grade_top_n`: Chunks entering the batched grading prompt after RRF fusion (default `12`).
* `max_agentic_turns`: Maximum depth of agentic query decomposition (default `3`).
* `max_agentic_docs`: Deduped ceiling on documents accumulated across agentic turns (default `30`).
* `max_refined_chars`: Hard character ceiling on refined context handed to the FINAL stage (default `16000`).
* `web_max_results` / `web_fetch_top_pages` / `web_page_chars`: Web search budget — result count, pages fetched full-text, and per-page character cap (`5` / `3` / `1500`).
* `web_cache_ttl_s`: TTL for the in-memory search result cache (default `3600`).
* `checkpoint_db_path`: SQLite file for thread persistence (default `./kstate_checkpoints.sqlite`).

---

## Testing Suite

K-State includes a comprehensive unit testing suite using `@pytest.mark.anyio`.

To run the test suite:
```bash
# Unit test suite (router, retrieval, graph, api)
pytest -v tests/test_model_router_unit.py tests/test_retrieval_unit.py tests/test_graph_unit.py tests/test_api_unit.py

# End-to-end CRAG flow integration suite
pytest -v tests/test_crag_flow.py

# Golden-set evaluation suite (30 questions, live LLM calls)
python -u tests/golden_set.py --delay 5 --verbose
```

The suite validates:
- **CRAG Routing Recovery**: Verifies `INCORRECT` local vector retrieval triggers web search fallback.
- **Pydantic Enum Validation**: Ensures `UNSUPPORTED` verdicts serialize cleanly (HTTP 200) without Pydantic 422 errors.
- **Thread Concurrency & Isolation**: Verifies `thread_id` session isolation across parallel API calls.
- **Router Resilience**: Key rotation on rate limits, exponential-backoff sweeps, structured-output parse-failure handling.
- **Token Accounting**: Provider usage metadata captured via `include_raw`; per-request deltas.
- **Failures & Fallbacks**: Asserts that API failures default safely to fail-closed states without stack trace leakage.
- **Web Search**: Dual-backend fallback and temporal recency-window routing.
- **RRF & Deduplication**: Validates RRF ranking math and filters duplicate chunks.

---

## Project Structure

```
K-STATE/
├── api.py               # FastAPI server routes, exception handlers & SSE token streaming
├── caching.py           # Redis caching infrastructure
├── config.py            # App configuration settings
├── graph.py             # StateGraph definitions, web search infra & routing logic
├── main.py              # Application runner CLI and bootstrap entrypoint
├── model_router.py      # Multi-provider stage routing engine + token accounting
├── models.py            # Pydantic schemas and typed state mappings
├── policy.py            # Stage → model policy map (env-overridable)
├── retrieval.py         # Retriever, RRF Fusion, and Agentic Search loop
├── requirements.txt     # Project dependencies
├── evaluation/          # Retrieval benchmarks + golden datasets + diagnostics
├── metrics/             # Golden-set run results and archives
└── tests/               # pytest suite + golden_set evaluation harness
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.