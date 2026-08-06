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
* **Corrective RAG Pipeline**: Evaluates the relevance of retrieved chunks. If the retrieval is ambiguous, it autonomously rewrites the query and executes a targeted web search. If retrieval is incorrect, it refuses unhinged fallback generation and fails closed.
* **Fully Asynchronous Runtime**: Every stage—from vector lookups to third-party API invocations—is non-blocking. High-concurrency throughput is maintained via `asyncio` and `uvloop`.
* **Resilient Model Routing**: Features a thread-safe `ModelRouter` with:
  - **Key Rotation**: Automatic failover across multi-provider API keys.
  - **LRU Client Caching**: Efficient memory management for inference clients.
  - **Adaptive Failover**: Graceful degradation if a provider hits rate limits.
* **Efficiency**: Batched operations for document grading and sentence filtering dramatically reduce token consumption and latency.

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
   Valid AI queries trigger parallelized dense (`FAISS`) and sparse (`BM25`) local lookups. This layer also intercepts temporal questions (e.g., searching for unreleased models like GPT-7) and paths them straight to `fail`.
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
GROQ_API_KEY=gsk_...
MORPH_API_KEY=sk_...

# Optional base URLs for proxy providers
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1
MORPH_API_BASE_URL=https://api.morphllm.com/v1
```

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
* **Worker Isolation**: Currently optimized for a single-worker uvicorn setup to prevent race conditions in in-memory caches and graph checkpointers. Multi-worker scaling is a planned v2 improvement that will migrate checkpointers and cache layers to centralized Redis/Postgres instances.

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
Stream response as Server-Sent Events (SSE) transitions:
```bash
curl -X POST http://localhost:8000/query/stream \
  -H "X-API-KEY: your-secure-internal-token" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is SGD?"}'
```

---

## Configuration

Settings are declared in [config.py](config.py):
* `upper_th`: Score threshold for local document confidence (default `0.7`).
* `lower_th`: Threshold below which a fallback search is triggered (default `0.3`).
* `max_agentic_turns`: Maximum depth of agentic query decomposition (default `3`).
* `max_concurrent_subqueries`: Semaphore limit for parallel subquery fetches (default `3`).

---

## Testing Suite

K-State includes a comprehensive unit testing suite using `@pytest.mark.anyio`.

To run the test suite:
```bash
# Unit test suite
pytest -v tests/test_model_router_unit.py tests/test_retrieval_unit.py tests/test_graph_unit.py tests/test_api_unit.py

# End-to-end CRAG flow integration suite
pytest -v tests/test_crag_flow.py
```

The suite validates:
- **CRAG Routing Recovery**: Verifies `INCORRECT` local vector retrieval triggers web search fallback.
- **Pydantic Enum Validation**: Ensures `UNSUPPORTED` verdicts serialize cleanly (HTTP 200) without Pydantic 422 errors.
- **Thread Concurrency & Isolation**: Verifies `thread_id` session isolation across parallel API calls.
- **Router Concurrency**: Verifies stage locks prevent overlapping runs on identical domains.
- **Failures & Fallbacks**: Asserts that API failures default safely to fail-closed states without stack trace leakage.
- **Semaphore Limits**: Verifies the concurrent fetch scheduler limits parallel tasks.
- **RRF & Deduplication**: Validates RRF ranking math and filters duplicate chunks.

---

## Project Structure

```
K-STATE/
├── api.py            # FastAPI server routes, exception handlers & SSE streaming
├── caching.py        # Redis caching infrastructure
├── config.py         # App configuration settings
├── graph.py          # StateGraph definitions and routing logic
├── main.py           # Application runner CLI and bootstrap entrypoint
├── model_router.py   # Multi-provider stage routing engine
├── models.py         # Pydantic schemas and typed state mappings
├── retrieval.py      # Retriever, RRF Fusion, and Agentic Search loop
├── requirements.txt  # Project dependencies
└── tests/            # pytest suite
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.