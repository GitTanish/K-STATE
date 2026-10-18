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

* **Decoupled Domain Gatekeeping**: A Jev typed classifier scores `P(OUT_OF_SCOPE)` and refuses above a threshold (`0.278` by default). It judges the **subject matter** of the question, not the audience. Fails **closed** on classifier error — an unreachable classifier must never fabricate a scope decision.
* **Corrective RAG Pipeline**: Evaluates the relevance of retrieved chunks. If the retrieval is ambiguous, it autonomously rewrites the query and executes a targeted DuckDuckGo web search. If retrieval is incorrect, local evidence is **discarded entirely** and the answer comes from web results only under a separate prompt — it does not mix judged-wrong local text into the answer.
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
           (IN_SCOPE: AI/ML subject matter)
                     │
                     ▼
                 [retrieve] (Hybrid local indexing & query-type classification)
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
                                   [answerability_gate] │  (off by default)
                                          │            │
                                          ▼            │
                                      [generate] ──────┴──► END (Unified resolution)
```

### Flow Execution Breakdown

1. **The Domain Firewall (`check_domain_scope` → `route_by_domain`)**  
   The incoming question is scored for out-of-scope probability by a Jev typed classifier before any retrieval or generation spend. Above `KSTATE_SCOPE_OOS_THRESHOLD` (default `0.278`) the graph short-circuits to `fail` with `verdict = "UNSUPPORTED"`. Set `KSTATE_DOMAIN_SCOPE=prompt` to A/B the older 4o-mini prompt classifier against it. On a 57-positive / 14-negative curated set this threshold gives **0% false refusal and 0% false accept** with ~4.6× headroom (`EVALUATION.md` §8.18, §8.22).
2. **Local Hybrid Ingestion (`retrieve`)**  
   Valid AI queries trigger parallelized dense (`FAISS`) and sparse (`BM25`) local lookups. Complex questions are flagged here for the agentic decomposition loop downstream.
3. **Evidence Assessment Matrix (`eval_each_doc` → `route_by_evaluation_verdict`)**  
   Retrieved chunks are scored per-chunk and blended (`0.65·max + 0.35·top-3`), with a certainty floor on the `CORRECT` verdict.
   - **High Density (`CORRECT`):** Bypasses the web entirely, filtering out noise in `refine` before generating.
   - **Partial Density (`AMBIGUOUS`):** Identifies gaps in local documentation, rewrites the query, and fires a targeted DuckDuckGo web search.
   - **Zero Density (`INCORRECT`):** Triggers `rewrite_query` → `web_search`, discarding local evidence and answering from web context only.
   **Routing authority.** A Jev noul router was measured as an alternative and **denied** — it agrees with `eval_each_doc` on 93-98% of cases, but on the disagreements the frozen KB path wins or ties (web answers scored 0.000 vs KB's 0.667 on the worst case). See `EVALUATION.md` §8.34.
4. **Provenance Gate (`refine` → source check)**
   A question naming a source (Bishop / Goodfellow / Géron) must not receive an answer presented as grounded in that book unless the evidence actually comes from it — **on any retrieval path**. Covers web-only (`INCORRECT`), merged local+web (`AMBIGUOUS`), and local-only (`CORRECT`) with the wrong book. Deterministic, no LLM call. Measured: **12/12** acceptance checks, **0/33** general-ML probes over-blocked, **95** existing tests pass. See `EVALUATION.md` §8.35.
5. **Answerability Pre-Check (`answerability_gate`)** — **off by default**
   General answerability and unfaithful generation remain explicitly open. The Jev 5-way choice conflated topical relevance with sufficiency; it was reframed as a noul router and then denied. See `EVALUATION.md` §8.31–§8.34.
5. **Unified Output Processing (`generate` / `fail`)**  
   Every structural end-state funnels through a specific formatting node before hitting `END`, passing `thread_id` session identifiers across all API endpoints for state persistence.

---

## Core Components

All figures below are measured from the shipped index and `chunks.pkl`, not
asserted. See `AUDIT_REPORT.md` for the full verification and `EVALUATION.md` for
the experiments behind each default.

### 1. Hybrid Retrieval (FAISS + BM25 + RRF)

Dense retrieval finds semantic meaning; BM25 finds exact keyword matches. Results are merged using **Reciprocal Rank Fusion (RRF)**:
$$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

Fusion weights **were** tuned, against a published 4:1 dense:sparse prior that turns out to be **wrong for this corpus** — the measured optimum is 0.5/0.5, and the arms are close enough that 0.3 is a defensible secondary choice. The measured differences are small and n is limited, so this is reported as "0.5 is the optimum" and not as "4:1 is catastrophic" (`EVALUATION.md` §8.20).

Verified properties of the shipped index:

| Property | Value |
|---|---|
| Index type | `IndexFlatL2` — **exact**, brute-force, no approximation |
| Vectors / dimension | 6,721 / 384 (`BAAI/bge-small-en-v1.5`, CPU, L2-normalized) |
| Vector norm | 1.000000 (unit) |
| Chunks / BM25 documents | 6,721 / 6,721 — fully aligned, no orphans |
| Empty or duplicate chunks | 0 / 0 |

Two correctness details that are easy to get wrong and are load-bearing here:

- **Zero-score BM25 hits earn no RRF credit.** `BM25Okapi` returns 0.0 for every
  non-matching chunk, so an unfiltered sparse list is padded with index-ordered
  chunks (book front matter, title pages). Those still collected `1/(60+rank+1)`
  and could outrank a legitimate dense-only hit. The filter lives both in
  `_sparse_ranked` and again at the point of credit in `_rrf_fusion`, so no
  caller can reintroduce the padding. Measured blast radius on the 50-question
  benchmark: **0 cases** — it is a robustness fix for low-overlap queries, not an
  eval-drift fix.
- **Fusion is not the current bottleneck, and neither is the embedding model.** Two
  independent lines of evidence point past both:
  - Decomposing the RRF margin for gold anchors that lose the graded window found
    **0 of 4** had a dense rank inside the window (mean dense rank 28.7). The
    residual misses are dense-leg misses, so reweighting the legs or changing
    `rrf_k` cannot recover them (`EVALUATION.md` §8.14).
  - What actually dominates is **multi-anchor co-occurrence**: of the questions with
    two or more required anchors, **86% fail to have all their anchors retrieved
    together**. Chunk geometry, overlap, fusion weighting, and parent-child expansion
    were each measured and none moved it (§8.16–§8.17, §8.20).

  Owner decision: the embedder stays `BAAI/bge-small-en-v1.5`. Swapping it is not on
  the roadmap.

### 2. Multi-Turn Agentic Search Loop
For complex questions K-State evaluates the context, identifies gaps, rewrites queries to search for missing information, and refines the accumulated context over multiple turns:
```
Turn 1: Eval Context -> "PARTIAL" (confidence: 0.22) -> Decompose -> Parallel Sub-Fetches -> Self-Edit Context
Turn 2: Eval Context -> "COMPLETE" (confidence: 0.85) -> Stop Early
```
This is concurrency-bounded using an `asyncio.Semaphore` (`max_concurrent_subqueries`).

### 3. Sentence-Level Refinement — **disabled by default**
When enabled (`KSTATE_REFINE=1`), retrieval output is decomposed into sentences
(minimum 25 characters), filtered by the LLM for relevance, and recomposed.

It ships **off** because it was measured to be both the most expensive and the
most lossy hop: it compressed context to a median of **6%** of its original length
and dropped **20.2%** of required facts *before* generation, so the answerer was
being scored on material it never received. Turning it off removes an LLM call and
the loss, making the pipeline cheaper **and** better at matched context size. On
failure or rate limit it degrades to truncated raw sentences rather than forwarding
an unbounded blob (`EVALUATION.md` §8.7, §8.9).

### 4. Web Fallback — provenance-separated by CRAG verdict
When local evidence grades below threshold the graph queries the web. The two
low-confidence verdicts are handled differently on purpose:

- **`AMBIGUOUS`** — local evidence is partial, not wrong. Local and web documents
  are merged and the textbook prompt is used.
- **`INCORRECT`** — local evidence was judged irrelevant, so it is **discarded
  entirely**, along with the `agentic_context` fallback. The answer comes from web
  results only, under a separate prompt. With no web results the stage returns
  empty and the API answers from a fixed no-context string without spending a call.

Two behaviours worth knowing:

- `web_page_chars` is applied by **relevance**, not by page head. Head truncation
  was measured to be the wrong policy — the first 1,500 chars of real result pages
  are often site chrome or a generic intro, cut mid-word, while the on-topic text
  further down was discarded. Blocks are scored by query-term overlap, kept in
  page order, and cut at a sentence boundary.
- The search engine's snippet is query-targeted and is **kept**; it was previously
  overwritten by the page excerpt, discarding the most relevant text in the result.

The web prompt carries an explicit prompt-injection guard, because page text is
attacker-influenced input rather than instruction. It is selected by *verdict*, not
by `final_prompt_style` — see `graph.py` for why registering it as a style would be
a provenance bug.

**Caveat:** the web path is **not** book-grounded. Questions that ask what a named
author wrote will not be answered by open web results, so high topical recall there
does not imply answerability (`EVALUATION.md` §8.6, §8.15).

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
STAGE_INTENT_MODEL=aicredits:openai/gpt-4o-mini
STAGE_QUERY_REWRITE_MODEL=aicredits:openai/gpt-4o-mini
STAGE_DOC_GRADING_MODEL=aicredits:openai/gpt-4o-mini
STAGE_REFINEMENT_MODEL=aicredits:openai/gpt-4o-mini
STAGE_FINAL_MODEL=aicredits:openai/gpt-4o-mini
```
All stages default to **`aicredits:openai/gpt-4o-mini`**. The earlier
`groq:qwen/qwen3.6-27b` / `qwen3.8-27b` defaults were replaced on 2026-09-27: the
whole evaluation had silently been running on one model, so per-stage overrides
could not be distinguished from the default, and the Groq key was expired.

Behaviour flags:
```bash
KSTATE_REFINE=1                    # sentence refinement (off: drops 20.2% of facts)
KSTATE_DOMAIN_SCOPE=jev            # jev | prompt  (domain classifier)
KSTATE_SCOPE_OOS_THRESHOLD=0.278   # refit on BOTH classes; do not reuse a one-class value
KSTATE_JEV_GATE=1                  # answerability pre-check (off: measured 40.9% false refusal)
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

Run the whole suite with no flags:
```bash
pytest -q          # 295 passed, 1 skipped
```

`test_mistral_api.py` skips when `MISTRAL_API_KEY` is absent or rejected. It
asserts on a 200 and fails only on 5xx, because "is this credential usable" is
an environment property, not a code property.

Focused runs while iterating:
```bash
pytest -v tests/test_model_router_unit.py tests/test_retrieval_unit.py tests/test_graph_unit.py
```

---

## Evaluation

**[EVALUATION.md](EVALUATION.md) is the canonical entry point** for the
retrieval/safety harness: current results, frozen provenance, reproduction
commands with INR costs, the measurement rules the numbers depend on, ranked open
items, and known traps.

Headline state (frozen baseline): 50-case golden set (44 answerable / 6
unanswerable), 123 facts, 140 adjudicated anchors, 0 pending.

| Measure | Value |
|---|---|
| Full-fact coverage | **0.5682** |
| Macro coverage | **0.7652** |
| CRAG answerable-only | **0.6932** |
| Contradiction rate | **0.0000** |
| Judge agreement | 0.9545 |

Safety is settled and retrieval is **not** the bottleneck: 86% of multi-anchor
questions fail to have all required anchors retrieved together, and answer
correctness has been insensitive to every retrieval arm measured (0.70–0.75). The
one open question that matters is whether retrieval metrics predict answer quality
**at all** here. **Measured, and the answer is no** (`PROBLEM_LOG.md` D1b): across the
same 44 cases, `Recall@12` correlates with answer fact-coverage at **r=0.23, p=0.13 —
not significant**; MRR at **r=−0.01**. All four retrieval metrics predict the *retrieval*
label strongly (r=0.34–0.62), so the metrics work; they simply do not reach answers.
Paired bootstrap CIs straddle zero at n=44, so read this as *no detectable
relationship*, not *proven absent*.

Do not read the old "6/6 unanswerable probes refused with no false refusals" line as
a current safety claim: it came from the *answerability gate*, which at its wired
placement refused **40.9% of answerable cases** and is therefore **off by default**
(`EVALUATION.md` §8.21).

End-to-end CRAG flow integration suite:
```bash
pytest -v tests/test_crag_flow.py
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
- **Stage Cache Identity**: Content-addressed keys miss on any semantic input change; corrupt entries degrade to recompute.

CI runs the offline unit modules on every push (no keys required); live-API suites stay local by design.

---

## Evaluation & Benchmarks

K-State is measured with a layered harness under [`evaluation/`](evaluation/) — every architectural claim below is reproducible from the commands shown.

### Golden Set (`tests/golden_set.py`)
30 questions across five tiers (retriever / evaluator / router / agentic / edge), in two classes:
- **Must-answer** questions carry `answer_phrases` (with `|` alternatives) and pass on answered-state + phrase match — scored mechanically, no judge subjectivity.
- **Anti-hallucination** questions have no local answer and pass/fail purely on verdict semantics — refusal is the correct behavior.

Every failure is typed (`router` / `filter` / `generation` / `coverage`) so triage points at a component, not a vibe. Results land in `metrics/golden_results.jsonl` + `metrics/golden_summary.json`.

### Measured Results

| Layer | Metric | Result |
|---|---|---|
| Retrieval (22 scorable questions) | R@1 / R@5 / R@10 | .864 / 1.00 / 1.00 |
| | MRR / NDCG@5 | .924 / .727 |
| Evaluator v2 (injected failure cases, 26) | Routing accuracy | 46.2% (12/26) — qwen3.8-27b low-reasoning (2026-09-18) |
| | False-CORRECT rate | 0% (was 20% legacy) |
| Claim-level evaluator (26, same cases) | Routing accuracy | 30.8% qwen3.8 / 65.4% gpt-oss (low-reasoning, 2026-09-18) |
| | False-CORRECT rate | 0% (both models) |
| Jev (26, same cases) | Routing accuracy | 34.6% holistic / 61.5% claim→P1 unanimity (TypeSafe direct, 2026-09-18) |
| | False-CORRECT rate | 0% (all Jev arms; false-INCORRECT also 0%) |
| Claim pipeline + Jev (43 books_v2, real retrieval) | GPT-OSS quote-verified SUPPORTED | 17/43 (39.5%) — D-042 cutover bar (≥40/43) **not met** |
| | Jev P1 CORRECT | 34/43 (79%) — Jev is *permissive*, not a conservative tripwire, on real retrieval |
| Golden set (full pipeline) | Pass rate | 28–29 / 30 |
| Stage cache | Cold → warm-resume wall time | ~103 min → ~15 min |

The evaluator row is the 26-case injected-failure benchmark (`evaluation/suite/evaluator_benchmark_v2.py`) rerun
2026-09-18 with the current production model `groq:qwen/qwen3.8-27b` low-reasoning after the prior
`qwen3.6-27b` was decommissioned on Groq. It replaces the legacy 100%/75% figures that were measured on an
earlier (8-case) harness + model and are no longer reproducible. Full captured run:
`evaluation/results/evaluator_benchmark_v2_output.txt`. Read honestly: the dropout of routed CORRECT→AMBIGUOUS
(7 false-AMBIGUOUS) reflects qwen3.8's lower score distribution under the 0.7 blend threshold, not a retrieval
change — FALSE-CORRECT stays 0% (no hallucination risk). Recalibrating verdict thresholds should be done
evidence-first, not by eyeballing percentages.

The claim-level row is the redesign experiment: `evaluation/suite/claim_evaluator.py` replaces the continuous
score→threshold judgment with narrow per-required-fact LLM verification plus deterministic aggregation (no
confidence thresholds; every verdict returns its rule + per-claim evidence quote). On the same 26 cases it is
65.4% for gpt-oss-120b and 30.8% for qwen3.8-27b, 0% FALSE-CORRECT for both. The deterministic rules pin the
INCORRECT/AMBIGUOUS boundary identically across models; the CORRECT boundary still depends on the verifier
returning a verbatim-quoted support claim (gpt-oss does, qwen does not). Production is **not** rewired. Full
analysis: `evaluation/results/claim_evaluator_vs_legacy_2026-09-18.md`.

The Jev row is the D-043 experiment: Jev 1.13 (TypeSafe "System One" typed noul/choice/score
decisions, 0 free-text output) graded the same 26 cases via `evaluation/suite/jev_adapter.py`
(TypeSafe direct `/v1/systemone`, `jev-latest`). Holistic 34.6% (9/26);
claim→aggregation P1 unanimity 61.5% (16/26) — the ACCURATE frame for Jev is
"safely conservative", not accuracy: **0% false-CORRECT and 0% false-INCORRECT
in every arm**, 61.5% of cases confidently UNSUPPORTED (never fabricates
CORRECT), 0 API/parsing failures in 108 calls, zero verdict flips across 4
repeatable across 4 repeats, and identical verdicts on OpenRouter vs TypeSafe gateways. Its literal
"is this claim verbatim-entailed" semantics do not reproduce the AMBIGUOUS band
and its accuracy does not beat `claim_gptoss` (65.4%). Production is **not**
rewired. CAVEAT refined by D-044: the "safely conservative" property is
**regime-specific** — it holds on the 26 synthetic single-claim cases, but on real
multi-claim retrieval Jev becomes permissive (34/43 CORRECT); it should therefore be
read as a well-calibrated noul signal, not a guaranteed tripwire.
Full metrics: `evaluation/results/jev_metrics_report_2026-09-18.md`; decision
memo: `evaluation/results/jev_decision_memo_2026-09-18.md`.

The last measured row is the D-044 real-retrieval gate (`evaluation/suite/books_claim_benchmark.py`):
both arms run the 43 answerable books_v2 records on **real** top-10 hybrid-RRF chunks (not gold
evidence), with `required_facts` as claims and `gold_chunk_ids` as the tripwire anchor. The
quote-containment claim pipeline certifies only **17/43** — its verbatim-quote guard is
systematically unsatisfiable across multi_hop (0/6) and cross_document (0/5) and downgrades 30
claims on paraphrase — so **the D-042 cutover bar (≥40/43) is NOT met** and the pipeline must not
become production DOC_GRADING. Jev P1 certifies **34/43**: on real retrieval Jev is *permissive*
(not the conservative tripwire its 26-case run suggested), yet its per-claim nouls stay
well-separated (supported mean 0.825 vs contradicted 0.065) with zero CONTRADICTED anywhere, and
its rare refusals concentrate on gold-absent evidence. Neither arm fabricated; "CORRECT while gold
absent" (GPT-OSS 2, Jev 6) traces to retrieval rank misses, not hallucination. Retrieval remains the
binding constraint (gold in top-10 only 32/43; cross_document 1/5). Full tables:
`evaluation/results/books_v2_gptoss_jev_benchmark_2026-09-18.md`; decision memo
`books_v2_gptoss_jev_memo_2026-09-18.md`; raw JSON
`books_claim_benchmark_gptoss_jev_2026-09-18.json`. Owner-gated follow-ups: paraphrase-tolerant
guard on the 11 multi_hop/cross_document cases, and a Jev noul<0.3 escalation gate.

### Ablation Matrix — does correction earn its latency?
Naive-RAG baseline vs full CRAG, single-variable (same retriever, same synthesis prompt, same scorer), on the 22 must-answer questions:

```
python -u evaluation/suite/ablation.py --top-n 8 --delay 5   # run
python -u evaluation/suite/ablation.py --summary-only         # replay summary from metrics/
```

| Arm | Pass rate | Avg latency |
|---|---|---|
| Naive RAG (top-8 stuff) | 86% | ~18 s/question |
| Full CRAG | 91% | ~142 s/question |

CRAG's wins concentrate exactly where theory predicts: corpus gaps recovered via corrective web merge (e.g. concepts verified absent from the books) and multi-aspect comparisons via agentic decomposition — plus fail-closed refusal on out-of-corpus questions, which phrase scoring alone never sees.

### Retriever-leg ablation — dense vs BM25 vs RRF

The pipeline ablation above varies *architecture*; this one varies *retrieval legs* in isolation (zero LLM calls, calibrated ground truth, `evaluation/suite/retriever_ablation.py`):

| metric | dense only | sparse (BM25) | RRF fused |
|---|---:|---:|---:|
| **MRR@10** | .917 | **.955** | .924 |
| recall@1 | .864 | .909 | .864 |
| recall@3 | .955 | 1.00 | 1.00 |
| recall@10 | 1.00 | 1.00 | 1.00 |
| precision@5 | .809 | .809 | .818 |
| strong-evidence hit | **.818** | .682 | .773 |

Programmatic hypothesis checks run on every invocation: `H1` BM25 holds within 2pts on exact-term queries **PASS** · `H2` dense beats BM25 on concept paraphrases **FAIL** (tie, n=2) · `H3` fusion never loses recall **PASS** · `H4` fusion stays above the worst leg **PASS**.

*How to read this:* on clean textbook prose with terminology-dense questions, BM25 is the MRR king and RRF costs ~3 points of average rank precision — fusion is **insurance, not a free win**. It rescues the cases where BM25 zero-hits (verified live: BM25 rank-0 / dense rank-7 → fused rank-1) at a measured premium, and dense leads verbatim-evidence recovery. Per-archetype slicing also exposes where fusion *dilutes* (procedural queries: .900 per leg → .767 fused, n=5). Neither leg is disposable — and the numbers, not the marketing, say so.

### Retriever-leg leaderboard, re-run on the current corpus (2026-10-17)

Same ablation on the current index and dataset, under **both** predicates, so the wide and the strict families are measured per arm instead of one standing in for the other (`evaluation/suite/retrieval_leaderboard.py`, artifact `evaluation/results/retrieval_leaderboard_2026-10-17.json`, zero LLM calls, k=10, SPLADE leg off). **Not comparable row-by-row with the table above** (different question population and dataset revision):

| metric | dense only | sparse (BM25) | RRF fused | shipped pipeline |
|---|---:|---:|---:|---:|
| **right-book ("did the right book surface", n=44)** | | | | |
| recall@1 | .886 | .864 | **.909** | .909 |
| recall@3 | .977 | **1.000** | **1.000** | **1.000** |
| MRR@10 | .934 | .932 | **.951** | .951 |
| **exact-chunk ("did the gold chunk surface", n=35)** | | | | |
| recall@1 | .345 | .388 | .345 | .345 |
| recall@3 | .540 | .526 | .540 | .540 |
| recall@8 | .698 | .707 | **.821** | **.821** |
| MRR@10 | .548 | **.581** | .570 | .570 |
| precision@1 (top-1 is gold) | .429 | .486 | .429 | .429 |
| hit@5 (any gold in top-5) | .714 | .743 | .743 | .743 |

- Denominators, printed as always: right-book **n = 44** answerable; exact-chunk **n = 35** — 8 answerable carry no `gold_chunk_ids` and g055's gold id no longer maps into the current index; excluded visibly, not silently.
- Predicates: right-book = question-level first doc whose source stem contains `expected_book` (identical rule to `retrieval_metrics_v2.py:72`; reproduces its RRF rows, .909/.951 vs .907/.953 on the n=43 revision). Exact-chunk = fact-level, mean per-question fraction of gold chunks retrieved.
- The shipped retrieval leg is `hybrid_search` verbatim (`graph.py:804`); the query-type classification stage does not alter the returned docs, so the shipped column is not an independent measurement of RRF.
- Reading it honestly: the two families differ by design, not by accident — right-book is the ceiling ("the right textbook surfaced"), exact-chunk is the operating constraint that `eval_each_doc` filters against inside the k=8–10 window (RRF recall@8 = .821; any-gold-in-top-5 = .743). BM25 again leads first-hit precision; RRF buys deep recall — same shape as the books_v1 run above.
- Retrieval-leg metrics do not predict answer quality at the measured resolution (`EVALUATION.md` 8.14-8.20, 8.34); they qualify retrieval, and the pipeline's precision filter is the `eval_each_doc` stage.

### Corpus-Grounded Golden Dataset (books_v2)

`evaluation/datasets/books_v2.json` is a 50-case evaluation dataset whose gold evidence is established *directly from the source PDFs* — never from retriever or LLM output:

- Every answerable case anchors to a verbatim prose span (60–250 chars) located by direct page reading of the relevant textbook (`book1` Bishop, `book2` Goodfellow, `book3` Géron), with the computed paper index recorded.
- Every unanswerable case's probe phrase is verified absent from the whole corpus, plus a related-but-insufficient passage is recorded so the negative label is testable.
- The generator re-verifies **every** case against the raw PDFs before the dataset is written; a guarded validator (`evaluation/validate_dataset_v2.py`) re-checks structure, span presence, and probe-absence offline. Current dataset is **44 answerable and 6 unanswerable**; anchor mining is complete with 0 pending anchors.
- Cases span six categories — direct retrieval, conceptual synthesis, cross-document, retrieval discrimination, multi-hop, and unanswerable — controlling for the exact failure modes CRAG is designed to route.

Anchor-level retrieval over the 110 answerable facts (140 anchors), hybrid RRF, graded window of 12:

| Outcome | Count |
|---|---|
| All anchors in top-12 | **82 / 110** |
| Partial | 4 |
| **Absent entirely** | **24** |

Of those 24 absences, **11 are ranking** failures (anchor recovered deeper in the
candidate pool) and **14 are recall** failures — the retriever never saw them at any
depth. The distinction matters because only the second class is fixable by better
ranking.

Multi-anchor questions are the real failure mode: **86%** of questions requiring two
or more anchors do not get all of them retrieved together, and 12 of the 14 multi-hop
anchor failures are **cross-section** misses (each anchor individually present, but
never co-present in one window). This is why single-anchor metrics overstate the
system: an anchor metric that ignores co-occurrence reports these as successes.

Offline retrieval scoring over the 43 answerable cases (hybrid RRF, k=10, zero LLM calls — `evaluation/suite/retrieval_metrics_v2.py`):

| Metric | Value |
|---|---|
| Recall@1 (same-book weak) | 90.7% (39/43) |
| Recall@3 (same-book weak) | 100% (43/43) |
| MRR@10 (same-book weak) | 0.953 |
| Strong-hit (verbatim anchor in top-k) | 74.4% (32/43) |
| **Chunk-grounded Recall@1** | **36.6% (15/41)** |
| **Chunk-grounded Recall@3** | **61.0% (25/41)** |
| **Chunk-grounded Recall@5** | **70.7% (29/41)** |
| **Chunk-grounded Recall@10** | **78.0% (32/41)** |
| **Chunk-grounded MRR@10** | **0.504** |

Retrieval engineering metrics at k=12 (hybrid RRF, 44 answerable cases, chunk-grounded — `evaluation/suite/retrieval_metrics_k12.py`):

| Metric | Value |
|---|---|
| Recall@12 | 0.7292 |
| Precision@12 | 0.0833 |
| MRR | 0.5002 |
| Evidence-group coverage | 0.7519 |

Precision@12 is low by design: 72.2% of non-relevant slots are same-book-wrong-page chunks (the retriever finds the right book 91.7% of the time but lacks page-level precision). The CRAG pipeline's `eval_each_doc` grading stage is the precision filter — retrieval optimizes for recall and evidence-group coverage, both strong. See `EVALUATION.md` §8.25 for the full diagnosis.

Reading it honestly: the same-book rows answer "did the right book surface" — they do **not** claim the exact evidence chunk was retrieved. Gold-hash lookup `chunk-grounded` rows (dataset stores gold chunk IDs/positions via `evaluation/suite/enrich_chunk_ids_v2.py`) answer the question CRAG actually routes on: *did the retriever return the chunk carrying the gold evidence*. Anchor mining is complete and frozen; **superseded for ranking decisions by the anchor table above**, which covers all 110 answerable facts rather than a 41-case subset. No case is silently dropped: unmatched cases remain listed with a recorded reason.

The evaluation is **frozen** at this configuration per the 2026-09-18 owner directive. Findings + freeze declaration: `evaluation/datasets/analysis_v2.md` §I and `evaluation/results/retrieval_investigation_2026-09-18.md`. Dominant failure mode is exact-chunk ranking (gold section recovered in top-10 for 7/9 matched cases), not topical retrieval failure; the one confirmed cross-document gap is g059 (Géron book3 never surfaces).

**Documents to read alongside this one:** [`EVALUATION.md`](EVALUATION.md) is the canonical experiment log, and [`PROBLEM_LOG.md`](PROBLEM_LOG.md) records production defects, my own harness errors, refuted hypotheses, and open items — including the ones this README deliberately does not present as solved.

### Routing authority: the noul router was measured and denied

`eval_each_doc` remains the routing signal. A Jev noul router was tested as a
replacement across three independent doc graders and **denied**:

| Doc grader | Provider | Agreement with noul |
|---|---|---|
| `gpt-oss-20b` | NVIDIA NIM | 97.7% |
| Jev per-chunk choice | Typesafe | 93.2% |

The 2-3 disagreements were then run through the web path and **judged as actual
answers**, not gate proxies:

| Case | KB coverage | Web coverage | Winner |
|---|---|---|---|
| g062 | **0.667** | 0.000 | KB |
| g069 | **0.500** | ABSTAIN (irrelevant results) | KB |
| g083 | 1.000 | 1.000 | tied |

**The router has no demonstrated value** — the frozen path wins 2 and ties 1. The
g062 case is the instructive one: the gate scored its web evidence at noul 0.930
(sufficient), but the answer generated from that evidence scored **0/3 facts**.
A gate proxy is not an answer. See `EVALUATION.md` §8.34.

### Runner UI
The interactive query runner is served at `/ui` once the production server is up — same origin as the API, so no CORS surface. It sends authenticated POST requests through the same `/query/stream` endpoint and renders verdicts, stage transitions, and token streaming in real time. The three pipeline sliders (`upper_th`, `lower_th`, `max_turns`) are sent per request and override the server config for that call only; `max_turns` can tighten the agentic ceiling but never raise it above `config.max_agentic_turns`.

**A failed request never yields an answer.** If the backend is unreachable, the key is wrong, or the stream breaks, the console reports the real error and stops — it does not substitute text. The offline simulator is reachable *only* by unchecking "Real API Mode" (or the `Step (SIM)` button), and everything it renders is badged `SIMULATED` and prefixed as canned demo output, so simulated prose can never be mistaken for a grounded answer.

### Calibration & Diagnostics
- `evaluation/suite/retrieval_metrics.py` — evidence-recovery benchmarking that gates ingestion-backend changes (pypdf → pymupdf_md was adopted on these numbers).
- `evaluation/suite/evaluator_quality.py` — injected-case grading of the evaluator itself.
- `evaluation/suite/calibration.py` — isotonic regression (PAVA) over grader scores with ECE/Brier before/after; maps are grader-specific by construction.
- `evaluation/diagnostics/` — offline retrieval probes (`retrieval_diag.py`, `phrase_probe.py`); zero LLM calls, always safe to run.

### Stage Cache: cheap iteration
Identical stage calls are content-addressed to disk (`metrics/stage_cache/`): prompt edits, model swaps, or schema changes miss automatically — no TTL logic exists because staleness is structurally impossible. Failures are never cached; hits book zero tokens. Disable for true-latency measurement:

```bash
KSTATE_STAGE_CACHE=0 python -u tests/golden_set.py --delay 5
```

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