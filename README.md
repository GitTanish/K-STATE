<div align="center">

# K-STATE

**An async Corrective RAG engine for AI/ML textbooks.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Async_Orchestration-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-0467DF?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

</div>

---

We built K-STATE to answer questions from Bishop, Goodfellow and Géron.

Then we tried to answer a harder question: **does retrieval quality predict answer quality?**

We measured it across 44 cases. It does not. `Recall@12` correlates with answer fact-coverage at **r=0.23, p=0.13** — not significant; MRR at **r=−0.01**. The retrieval metrics work (they predict the retrieval label at r=0.34–0.62); they just don't reach the answers.

So we stopped tuning retrieval and started designing around what the measurements actually said.

The engine retrieves local evidence, judges it, and corrects with web search only when retrieval fails. It fails closed. It refuses rather than guesses. And every number in this README is measured — where we don't know something, we say so. The full record, including the experiments that failed, lives in `EVALUATION.md`.

## How It Works

- **Domain gate first.** A Jev typed classifier (TypeSafe's Jev structured-decision classifier: typed choice/score/`noul` outputs, no free text) scores `P(OUT_OF_SCOPE)` and refuses above the threshold (`0.278` default) *before any retrieval or generation spend*. It judges the subject matter, not the audience. On classifier error it fails **closed** — an unreachable classifier must never fabricate a scope decision. On a 57-positive / 14-negative curated set: **0% false refusal, 0% false accept**, ~4.6× headroom (`EVALUATION.md` §8.18, §8.22).
- **Corrective RAG.** Retrieved chunks are graded. `AMBIGUOUS` merges local + web evidence. `INCORRECT` **discards local evidence entirely** and answers from web results only, under a separate prompt — judged-wrong local text never leaks into the answer.
- **Fully async.** Every stage is non-blocking — vector lookups, API calls, streaming. Throughput is `asyncio` all the way down.
- **Resilient routing.** Multi-provider key rotation, exponential backoff (1s→8s, double sweep over the provider/key matrix), LRU client caching, per-request token accounting from provider metadata.
- **Cheap web correction.** Dual-backend DuckDuckGo (auto → html), trafilatura extraction capped per page, TTL result cache, recency windows only for temporal queries.
- **Real thread persistence.** SQLite checkpointer — `thread_id` survives restarts. Swap to Postgres when you scale out.
- **True token streaming.** `/query/stream` emits incremental synthesis tokens from the FINAL stage, not just node transitions.

## The Graph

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

**The domain firewall.** The question is scored before any spend. Above `KSTATE_SCOPE_OOS_THRESHOLD` (default `0.278`) the graph short-circuits to a clean refusal. Set `KSTATE_DOMAIN_SCOPE=prompt` to A/B the older 4o-mini prompt classifier.

**Local hybrid ingestion.** Parallel dense (FAISS) and sparse (BM25) lookups. Complex questions are flagged here for the agentic decomposition loop.

**Evidence assessment.** Chunks are scored per-doc and blended (`0.65·max + 0.35·top-3`) with a certainty floor on `CORRECT`:
- `CORRECT` (high density) — bypass the web, filter noise in `refine`.
- `AMBIGUOUS` (partial) — rewrite, search the web, merge.
- `INCORRECT` (zero density) — rewrite, search the web, discard local.

We tested replacing this with a Jev `noul` router (`noul` = Jev's continuous numeric score on a statement). It agrees with `eval_each_doc` on 93–98% of cases, but on the disagreements the frozen KB path wins or ties (web answers scored 0.000 vs KB's 0.667 on the worst case). **Denied** (`EVALUATION.md` §8.12).

**The provenance gate.** A question naming a source (Bishop / Goodfellow / Géron) must not get an answer presented as grounded in that book unless the evidence actually comes from it — on any retrieval path: web-only, merged, or local-with-wrong-book. Deterministic, no LLM call. Measured: **12/12** acceptance checks, **0/33** general-ML probes over-blocked (`evaluation/results/provenance_gate_coverage_2026-10-07.json`; verifier `evaluation/suite/verify_provenance_gate.py`).

**The answerability pre-check — off by default.** General answerability and unfaithful generation remain open. The Jev 5-way choice conflated topical relevance with sufficiency; reframed as a noul router and denied. As wired, it refused **40.9% of answerable cases**, so it ships off (`EVALUATION.md` §8.12, §8.21). A candidate replacement (pre-generation screen + post-generation fact check) is under evaluation but **not wired** — see the gate status in Evaluation below.

**Unified output.** Every end-state funnels through its formatting node. `thread_id` flows across all endpoints.

## Core Components

All figures below are measured from the shipped index and `chunks.pkl`, not asserted. The experiments behind each default: `EVALUATION.md`.

### 1. Hybrid Retrieval (FAISS + BM25 + RRF)

Dense finds meaning. BM25 finds exact terms. RRF merges them:

$$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

We tuned the fusion weights against the published 4:1 dense:sparse prior. **It's wrong for this corpus.** The measured optimum is 0.5/0.5; 0.3 is a defensible secondary. The differences are small and n is limited — so we report "0.5 is the optimum," not "4:1 is catastrophic" (`EVALUATION.md` §8.20).

| Property | Value |
|---|---|
| Index type | `IndexFlatL2` — **exact**, brute-force, no approximation |
| Vectors / dimension | 6,721 / 384 (`BAAI/bge-small-en-v1.5`, CPU, L2-normalized) |
| Vector norm | 1.000000 (unit) |
| Chunks / BM25 documents | 6,721 / 6,721 — fully aligned, no orphans |
| Empty or duplicate chunks | 0 / 0 |

Two load-bearing correctness details:

- **Zero-score BM25 hits earn no RRF credit.** `BM25Okapi` returns 0.0 for every non-matching chunk, so an unfiltered sparse list pads itself with index-ordered front matter that still collected `1/(60+rank+1)` — and could outrank a legitimate dense-only hit. The filter lives in `_sparse_ranked` *and* at the point of credit in `_rrf_fusion`, so no caller can reintroduce the padding. Measured blast radius on the 50-question benchmark: **0 cases**. It's a robustness fix for low-overlap queries, not an eval-drift fix.
- **Fusion isn't the bottleneck. Neither is the embedder.** Two independent lines of evidence: (a) of the gold anchors that lose the graded window, **0 of 4** had a dense rank inside it (mean dense rank 28.7) — the residual misses are dense-leg misses, so reweighting or changing `rrf_k` cannot recover them (§8.14); (b) what dominates is **multi-anchor co-occurrence**: **86%** of questions with two or more required anchors never retrieve all of them together (chunk geometry, overlap, fusion weighting and parent-child expansion were each measured — none moved it, §8.16–§8.17, §8.20). Owner decision: the embedder stays. Swapping it is not on the roadmap.

### 2. Multi-Turn Agentic Search Loop

For complex questions the graph evaluates context, identifies gaps, rewrites queries, and refines over multiple turns:

```
Turn 1: Eval Context -> "PARTIAL" (confidence: 0.22) -> Decompose -> Parallel Sub-Fetches -> Self-Edit Context
Turn 2: Eval Context -> "COMPLETE" (confidence: 0.85) -> Stop Early
```

Bounded by `asyncio.Semaphore` (`max_concurrent_subqueries`).

### 3. Sentence-Level Refinement — **disabled by default**

When enabled (`KSTATE_REFINE=1`), retrieval output is decomposed into sentences, LLM-filtered, recomposed. It ships **off** because we measured it to be the most expensive and most lossy hop in the graph: it compressed context to a median of **6%** of original length and dropped **20.2% of required facts before generation** — the answerer was being scored on material it never received. Turning it off removed an LLM call and the loss: cheaper *and* better at matched context size. (In the k=20 harness arm, no-refine + enumerate gained +0.2046 full-fact coverage over the frozen k=10 reference at ~23% lower cost; the shipped production delta was +0.1137, 0.4545 → 0.5682 — see `EVALUATION.md` §8.9–§8.10.) On failure it degrades to truncated raw sentences, never an unbounded blob (`EVALUATION.md` §8.7, §8.9).

### 4. Web Fallback — provenance-separated by verdict

- **`AMBIGUOUS`** — local evidence is partial, not wrong. Merge local + web, textbook prompt.
- **`INCORRECT`** — local evidence was judged irrelevant. Discard it entirely, along with the `agentic_context` fallback. Web-only, separate prompt. No web results → empty stage, fixed no-context string, zero extra calls.

Two behaviours worth knowing:

- `web_page_chars` is applied by **relevance**, not by page head. Head truncation was the wrong policy: the first 1,500 chars of real pages are often site chrome or a generic intro, cut mid-word, while the on-topic text further down was discarded. Blocks are scored by query-term overlap, kept in page order, cut at sentence boundaries.
- The search engine's snippet is query-targeted and is **kept** — it used to be overwritten by the page excerpt, discarding the most relevant text in the result.

The web prompt carries an explicit injection guard, because page text is attacker-influenced input, not instruction. It's selected by *verdict*, not `final_prompt_style` — registering it as a style would be a provenance bug (see `graph.py`).

**Caveat:** the web path is **not** book-grounded. "What did Bishop write" questions won't be answered by open web results, so high topical recall there does not imply answerability (`EVALUATION.md` §8.6, §8.15).

---

## Quick Start

### 1. Requirements
- Python 3.10+
- Optional: Redis (caching)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configuration

Copy `.env.example` to `.env`:

```bash
CRAG_SECRET_TOKEN=your-secure-internal-token

# Default provider (AICredits gateway, used by aicredits:* stages)
OPENAI_API_KEY=sk-...

# Groq keys (optional alternative - additional keys auto-discovered)
# GROQ_API_KEY=gsk_...
# GROQ_API_KEY2=gsk_...
# GROQ_API_KEY3=gsk_...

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

All stages default to **`aicredits:openai/gpt-4o-mini`**. The old `groq:qwen/qwen3.6-27b` / `qwen3.8-27b` defaults were replaced on 2026-09-27: the whole evaluation had silently been running on one model, so per-stage overrides couldn't be distinguished from the default — and the Groq key was expired.

Behaviour flags:

```bash
KSTATE_REFINE=1                    # sentence refinement (off: drops 20.2% of facts)
KSTATE_DOMAIN_SCOPE=jev            # jev | prompt  (domain classifier)
KSTATE_SCOPE_OOS_THRESHOLD=0.278   # refit on BOTH classes; do not reuse a one-class value
KSTATE_JEV_GATE=1                  # answerability pre-check (off: measured 40.9% false refusal)
```

### Corpus — Bring Your Own PDFs

The measured corpus (6,721 chunks) is **not shipped**: the source PDFs are copyrighted texts and the built indexes (`chunks.pkl`, `bm25_index.pkl`, `faiss_index/`) are gitignored. To run locally:

1. Place your own PDFs in `books/` (any `.pdf` files; `books/sample.txt` is just a placeholder).
2. If you have indexes from another corpus, delete `chunks.pkl`, `bm25_index.pkl`, and `faiss_index/` first — stale indexes are loaded as-is.
3. Start the server (below). On first boot `load_chunks()` ingests `books/` with the configured backend (`config.ingest_backend`, default `pymupdf_md`) and persists `chunks.pkl`; `load_vector_store()` then builds and saves the FAISS + BM25 indexes (`retrieval.py`).

Chunk counts and every measured number in this README refer to the original (unshipped) corpus — expect different figures on your own books.

### 3. Running It

```bash
# production server
python main.py --mode server --host 0.0.0.0 --port 8000

# CLI diagnostics
python main.py --mode cli --question "What's Learned Approximate Inference?"
```

---

## Production Hardening

- **Fail-closed security.** No `CRAG_SECRET_TOKEN` → the server refuses to bind. It shuts down rather than expose itself.
- **Zero-leakage errors.** Global exception handlers mask stack traces; clients get a generic `InternalServerError`, detailed traces stay server-side.
- **Precision latency.** `time.perf_counter()` — monotonic, high-precision telemetry.
- **Token accounting.** Router-level deltas give accurate per-request `tokens_used` from provider metadata.
- **Worker isolation.** Optimized for single-worker uvicorn to prevent in-memory cache races. Thread state persists to SQLite (swap to Postgres for scale-out).

---

## API

All endpoints require `X-API-KEY` matching your `CRAG_SECRET_TOKEN`.

### `POST /query`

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

SSE. Event types:

- `start` / `end` — lifecycle
- `stage` — node transition (`{"node": "retrieve"}`)
- `verdict` — evidence verdict (`CORRECT`/`AMBIGUOUS`/`INCORRECT`/`UNSUPPORTED`)
- `token` — incremental synthesis tokens from the FINAL stage (`{"content": "..."}`)
- `result` — assembled answer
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

Declared in [config.py](config.py):

- `upper_th` — local document confidence threshold (default `0.7`)
- `lower_th` — fallback search trigger (default `0.1`)
- `doc_grade_top_n` — chunks entering the batched grading prompt after RRF (default `12`)
- `max_agentic_turns` — agentic decomposition depth (default `3`)
- `max_agentic_docs` — deduped document ceiling across turns (default `30`)
- `max_refined_chars` — hard ceiling on FINAL-stage context (default `16000`)
- `web_max_results` / `web_fetch_top_pages` / `web_page_chars` — web budget (`5` / `3` / `1500`)
- `web_cache_ttl_s` — search result cache TTL (default `3600`)
- `checkpoint_db_path` — SQLite thread persistence (default `./kstate_checkpoints.sqlite`)

---

## Testing

```bash
pytest -q          # 339 passed, 2 skipped (skips: dataset-authority gates needing the private anchor copy)
```

Run from the repository root so dataset and index paths resolve. Provider calls are mocked in the unit suite; live credential checks are manual scripts, not part of `pytest`.

Focused runs while iterating:

```bash
pytest -v tests/test_model_router_unit.py tests/test_retrieval_unit.py tests/test_graph_unit.py
```

---

## Evaluation

**`EVALUATION.md` is the canonical entry point** — current results, frozen provenance, reproduction commands with INR costs, the measurement rules the numbers depend on, ranked open items, known traps.

Headline state (frozen baseline): 50-case golden set (44 answerable / 6 unanswerable), 123 facts, 140 adjudicated anchors, 0 pending.

| Measure | Value |
|---|---|
| Full-fact coverage | **0.5682** |
| Macro coverage | **0.7652** |
| CRAG answerable-only | **0.6932** |
| Contradiction rate | **0.0000** |
| Judge agreement | 0.9545 |

Safety is settled. Retrieval is **not** the bottleneck: 86% of multi-anchor questions never retrieve all anchors together, and answer correctness has been insensitive to every retrieval arm measured (0.70–0.75). The one question that matters is whether retrieval metrics predict answer quality **at all** here.

We measured it. **The answer is no** (`evaluation/results/d1b_correlation.json`, n=44): across the same 44 cases, `Recall@12` correlates with answer fact-coverage at **r=0.23, p=0.13 — not significant**; MRR at **r=−0.01**. All four retrieval metrics predict the *retrieval* label strongly (r=0.34–0.62) — the metrics work; they simply don't reach answers. Paired bootstrap CIs straddle zero at n=44. Read this as *no detectable relationship*, not *proven absent*.

Do not read the old "6/6 unanswerable probes refused" line as a current safety claim: it came from the *answerability gate*, which refused **40.9% of answerable cases** at its wired placement. It's off by default (`EVALUATION.md` §8.21). **Gate status:** the domain scope gate is the production firewall and works (57/14 probes, 0% false refusal / 0% false accept — see above). The candidate replacement — a pre-generation screen plus a post-generation fact check — is **not wired**: the six-fact post-generation audit is complete, but its strict and span variants failed their controls, so no production change followed. The active blocker is labelling the 54 held-out contexts: only **6/54 labels are saved** and no `heldout_labels.json` export exists yet. Once exported, it will be validated **54/54** and finalised — no regenerated sheets, no new held-out cases.

End-to-end CRAG flow suite:

```bash
pytest -v tests/test_crag_flow.py
```

The suite validates routing recovery (`INCORRECT` → web fallback), `UNSUPPORTED` enum serialization (no Pydantic 422s), `thread_id` isolation under concurrency, key rotation + backoff sweeps + structured-output parse failures, token accounting via `include_raw`, fail-closed API failure handling without trace leakage, dual-backend web search with temporal routing, RRF math + dedup, and stage-cache identity (content-addressed keys miss on semantic change; corrupt entries recompute).

CI runs the offline unit modules on every push (no keys required). Live-API suites stay local by design.

---

## Benchmarks

The layered harness under [`evaluation/`](evaluation/) — every architectural claim below is reproducible from the commands shown. Summary JSONs live in `evaluation/results/`; raw per-call logs stay local.

### Golden Set (`tests/golden_set.py`)

30 questions, five tiers (retriever / evaluator / router / agentic / edge), two classes:

- **Must-answer** — carry `answer_phrases` (with `|` alternatives), scored mechanically on answered-state + phrase match. No judge subjectivity.
- **Anti-hallucination** — no local answer exists; refusal is the correct behavior.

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
| Stage cache | Cold → warm-resume wall time | ~103 min → ~15 min (warm resume, ~63% of stages cache-hit — not a cold run) |

The evaluator row is the 26-case injected-failure benchmark (`evaluation/suite/evaluator_benchmark_v2.py`) rerun 2026-09-18 with the then-production model `groq:qwen/qwen3.8-27b` low-reasoning after `qwen3.6-27b` was decommissioned on Groq. It replaces legacy 100%/75% figures measured on an earlier (8-case) harness + model — no longer reproducible. Read honestly: the CORRECT→AMBIGUOUS dropout (7 false-AMBIGUOUS) reflects qwen3.8's lower score distribution under the 0.7 blend threshold, not a retrieval change. FALSE-CORRECT stays 0% (no hallucination risk). Recalibrating verdict thresholds should be evidence-first, not eyeball-first.

The claim-level row is the redesign experiment: `evaluation/suite/claim_evaluator.py` replaces continuous score→threshold judgment with narrow per-fact LLM verification plus deterministic aggregation (no confidence thresholds; every verdict returns its rule + per-claim evidence quote). Same 26 cases: 65.4% for gpt-oss-120b, 30.8% for qwen3.8-27b, 0% FALSE-CORRECT for both. Deterministic rules pin the INCORRECT/AMBIGUOUS boundary identically across models; the CORRECT boundary still depends on the verifier returning a verbatim-quoted support claim (gpt-oss does, qwen does not). Production is **not** rewired.

The Jev row is the D-043 experiment: Jev 1.13 (TypeSafe "System One" typed noul/choice/score decisions, zero free-text output) graded the same 26 cases via `evaluation/suite/jev_adapter.py` (TypeSafe direct `/v1/systemone`, `jev-latest`). Holistic 34.6% (9/26); claim→aggregation P1 unanimity 61.5% (16/26). The accurate frame for Jev is "safely conservative," not accuracy: **0% false-CORRECT and 0% false-INCORRECT in every arm**, 61.5% confidently UNSUPPORTED (never fabricates CORRECT), 0 API/parsing failures in 108 calls, zero verdict flips across repeats, identical verdicts on OpenRouter vs TypeSafe gateways. Its verbatim-entailment semantics don't reproduce the AMBIGUOUS band, and its accuracy doesn't beat `claim_gptoss` (65.4%). Production is **not** rewired. **CAVEAT, refined by D-044:** "safely conservative" is **regime-specific** — it holds on the 26 synthetic single-claim cases, but on real multi-claim retrieval Jev turns permissive (34/43 CORRECT). Read it as a well-calibrated noul signal, not a guaranteed tripwire.

The last row is the D-044 real-retrieval gate (`evaluation/suite/books_claim_benchmark.py`): both arms run the 43 answerable books_v2 records on **real** top-10 hybrid-RRF chunks (not gold evidence), with `required_facts` as claims and `gold_chunk_ids` as tripwire. The quote-containment claim pipeline certifies only **17/43** — its verbatim-quote guard is systematically unsatisfiable across multi_hop (0/6) and cross_document (0/5) and downgrades 30 claims on paraphrase — so **the D-042 cutover bar (≥40/43) is NOT met**, and the pipeline must not become production DOC_GRADING. Jev P1 certifies **34/43**: permissive on real retrieval (not the conservative tripwire the 26-case run suggested), but its per-claim nouls stay well-separated (supported mean 0.825 vs contradicted 0.065), zero CONTRADICTED anywhere, refusals concentrated on gold-absent evidence. Neither arm fabricated; "CORRECT while gold absent" (GPT-OSS 2, Jev 6) traces to retrieval rank misses, not hallucination. Retrieval remains the binding constraint (gold in top-10 only 32/43; cross_document 1/5). Owner-gated follow-ups: paraphrase-tolerant guard on the 11 multi_hop/cross_document cases, and a Jev noul<0.3 escalation gate.

### Ablation — Does Correction Earn Its Latency?

Naive-RAG vs full CRAG, single-variable (same retriever, same synthesis prompt, same scorer), 22 must-answer questions:

```bash
python -u evaluation/suite/ablation.py --top-n 8 --delay 5   # run
python -u evaluation/suite/ablation.py --summary-only         # replay from metrics/
```

| Arm | Pass rate | Avg latency |
|---|---|---|
| Naive RAG (top-8 stuff) | 86% | ~18 s/question |
| Full CRAG | 91% | ~142 s/question |

CRAG's wins land exactly where theory predicts: corpus gaps recovered via corrective web merge, multi-aspect comparisons via agentic decomposition — plus fail-closed refusal on out-of-corpus questions, which phrase scoring alone never sees.

### Retriever-Leg Ablation — Dense vs BM25 vs RRF

The pipeline ablation varies *architecture*. This one varies *retrieval legs* in isolation (zero LLM calls, calibrated ground truth, `evaluation/suite/retriever_ablation.py`):

| metric | dense only | sparse (BM25) | RRF fused |
|---|---:|---:|---:|
| **MRR@10** | .917 | **.955** | .924 |
| recall@1 | .864 | .909 | .864 |
| recall@3 | .955 | 1.00 | 1.00 |
| recall@10 | 1.00 | 1.00 | 1.00 |
| precision@5 | .809 | .809 | .818 |
| strong-evidence hit | **.818** | .682 | .773 |

Hypothesis checks run on every invocation: `H1` BM25 within 2pts on exact-term queries **PASS** · `H2` dense beats BM25 on concept paraphrases **FAIL** (tie, n=2) · `H3` fusion never loses recall **PASS** · `H4` fusion stays above the worst leg **PASS**.

*How to read this:* on clean textbook prose with terminology-dense questions, BM25 is the MRR king and RRF costs ~3 points of average rank precision — fusion is **insurance, not a free win**. It rescues the cases where BM25 zero-hits (verified live: BM25 rank-0 / dense rank-7 → fused rank-1) at a measured premium, and dense leads verbatim-evidence recovery. Per-archetype slicing shows where fusion *dilutes* (procedural queries: .900 per leg → .767 fused, n=5). Neither leg is disposable — and the numbers, not the marketing, say so.

### Retriever-Leg Leaderboard on the Current Corpus (2026-10-18)

Same ablation on the current index and dataset, under **both** predicates, so the wide and the strict families are each measured per arm (`evaluation/suite/retrieval_leaderboard.py`, zero LLM calls, k=10, SPLADE leg off). **Not comparable row-by-row with the table above** (different question population and dataset revision):

| metric | dense only | sparse (BM25) | RRF fused | shipped pipeline |
|---|---:|---:|---:|---:|
| **right-book ("did the right book surface", n=44)** | | | | |
| recall@1 | .886 | .864 | **.909** | .909 |
| recall@3 | .977 | **1.000** | **1.000** | **1.000** |
| MRR@10 | .934 | .932 | **.951** | .951 |
| **exact-chunk ("did the gold chunk surface", n=44)** | | | | |
| recall@1 | .309 | **.320** | .297 | .297 |
| recall@3 | .475 | .449 | **.475** | .475 |
| recall@8 | .600 | .608 | **.724** | **.724** |
| MRR@10 | .509 | .513 | **.522** | .522 |
| precision@1 (top-1 is gold) | **.409** | **.409** | .386 | .386 |
| hit@5 (any gold in top-5) | .636 | .659 | **.727** | **.727** |

- Denominators, printed as always: right-book **n = 44**; exact-chunk **n = 44** — 0 excluded. (The earlier 2026-10-18 run read n = 36 because 8 answerable CORRECT cases carried a blanked `gold_chunk_ids` block left by the 2026-10-15 projection; the same-day re-derivation restored the block and the leaderboard was re-run. n = 36 and n = 44 are **not comparable** — the superseded artifact (`retrieval_leaderboard_2026-10-18_n36_superseded.json`) is **local-only**; the shipped n=44 artifact is `evaluation/results/retrieval_leaderboard_2026-10-18.json`.)
- Predicates: right-book = first doc whose source stem contains `expected_book` (same rule as `retrieval_metrics_v2.py:72`; reproduces its RRF rows — .909/.951 here vs .907/.953 on the n=43 revision). Exact-chunk = fact-level, mean per-question fraction of gold chunks retrieved.
- The shipped leg is `hybrid_search` verbatim (`graph.py:804`); query-type classification doesn't alter returned docs, so the shipped column is not an independent measurement of RRF.
- Read honestly: the two families differ by design. Right-book is the ceiling; exact-chunk is the operating constraint `eval_each_doc` filters against inside the k=8–10 window (RRF recall@8 = .724; any-gold-in-top-5 = .727). Dense and BM25 tie on first-hit precision (.409 each); RRF buys deep recall — the same shape as the books_v1 run above.
- Retrieval-leg metrics do not predict answer quality at the measured resolution (`EVALUATION.md` §8.14–§8.20). They qualify retrieval. The precision filter is `eval_each_doc`.

### Corpus-Grounded Golden Dataset (books_v2)

`evaluation/datasets/books_v2.json` — 50 cases whose gold evidence comes *directly from the source PDFs*, never from retriever or LLM output:

- Every answerable case anchors a verbatim prose span (60–250 chars) located by direct page reading of `book1` (Bishop), `book2` (Goodfellow), `book3` (Géron), with the computed paper index recorded.
- Every unanswerable case's probe phrase is verified absent from the whole corpus — plus a related-but-insufficient passage, so the negative label is testable.
- The generator re-verifies **every** case against the raw PDFs before the dataset is written; a guarded validator (`evaluation/validate_dataset_v2.py`) re-checks structure, span presence, probe absence offline. Current dataset: **44 answerable, 6 unanswerable**; anchor mining complete, 0 pending.
- Six categories: direct retrieval, conceptual synthesis, cross-document, retrieval discrimination, multi-hop, unanswerable — controlling for the exact failure modes CRAG routes.

Anchor-level retrieval over the 110 answerable facts (140 anchors), hybrid RRF, graded window of 12:

| Outcome | Count |
|---|---|
| All anchors in top-12 | **82 / 110** |
| Partial | 4 |
| **Absent entirely** | **24** |

Of those 24 absences, a deep-dive on 11 target facts (21 anchors) found **14 anchors absent from the fused-60 pool entirely — recall failures** — and 4 more fused outside the top-12 window — **ranking failures**. Only the ranking class is fixable by better ranking, and even there fusion was not the bottleneck: no lost anchor had a dense rank ≤12 (`EVALUATION.md` §8.14).

Multi-anchor questions are the real failure mode: **86%** of questions needing two or more anchors never get all of them retrieved together, and 12 of the 14 multi-hop anchor failures are **cross-section** misses — each anchor individually present, never co-present in one window. This is why single-anchor metrics overstate the system: an anchor metric that ignores co-occurrence reports these as successes.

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

Retrieval engineering metrics at k=12 (hybrid RRF, 44 answerable, chunk-grounded — `evaluation/suite/retrieval_metrics_k12.py`):

| Metric | Value |
|---|---|
| Recall@12 | 0.7292 |
| Precision@12 | 0.0833 |
| MRR | 0.5002 |
| Evidence-group coverage | 0.7519 |

Precision@12 is low by design: 72.2% of non-relevant slots are same-book-wrong-page chunks (right book 91.7% of the time, page-level precision missing). `eval_each_doc` is the precision filter — retrieval optimizes recall and evidence-group coverage, both strong. Full diagnosis: `EVALUATION.md` §8.13.

Same-book rows answer "did the right book surface" — they do **not** claim the exact evidence chunk was retrieved. The gold-hash `chunk-grounded` rows (gold IDs/positions via `evaluation/suite/enrich_chunk_ids_v2.py`) answer the question CRAG actually routes on. Anchor mining is complete and frozen; **superseded for ranking decisions by the anchor table above**. No case is silently dropped — unmatched cases stay listed with a recorded reason.

Frozen at this configuration per the 2026-09-18 owner directive. Findings + freeze declaration: `evaluation/datasets/analysis_v2.md` §I. Dominant failure mode is exact-chunk ranking (gold section in top-10 for 7/9 matched cases), not topical failure. The one confirmed cross-document gap: g059 (Géron book3 never surfaces).

**Read alongside:** [`EVALUATION.md`](EVALUATION.md) — the canonical experiment log, condensed for the public build. Curated evidence artifacts live in `evaluation/results/` (five JSON files).

### Routing Authority: the Noul Router Was Measured and Denied

`eval_each_doc` remains the routing signal. A Jev noul router was tested as a replacement across three independent doc graders and denied:

| Doc grader | Provider | Agreement with noul |
|---|---|---|
| `gpt-oss-20b` | NVIDIA NIM | 97.7% |
| Jev per-chunk choice | Typesafe | 93.2% |

The 2–3 disagreements were run through the web path and judged as **actual answers**, not gate proxies:

| Case | KB coverage | Web coverage | Winner |
|---|---|---|---|
| g062 | **0.667** | 0.000 | KB |
| g069 | **0.500** | ABSTAIN (irrelevant results) | KB |
| g083 | 1.000 | 1.000 | tied |

**The router has no demonstrated value** — the frozen path wins 2, ties 1. g062 is the instructive one: the gate scored its web evidence at noul 0.930 (sufficient), but the answer from that evidence scored **0/3 facts**. A gate proxy is not an answer. See `EVALUATION.md` §8.21 for the gate measured at its wired placement.

### Runner UI

The interactive console is a local-only artifact and is **not included in the public build**: `GET /ui` returns `503` with `{"error": "ServiceUnavailable", "detail": "UI not included in public build"}` instead of serving a missing file. The API contract it consumed is documented in the API section above (`POST /query/stream` SSE; `upper_th` / `lower_th` / `max_turns` are per-request overrides, and `max_turns` can tighten but never raise the `config.max_agentic_turns` ceiling).

### Calibration & Diagnostics

- `evaluation/suite/retrieval_metrics.py` — evidence-recovery benchmarking that gates ingestion-backend changes (pypdf → pymupdf_md was adopted on these numbers).
- `evaluation/suite/evaluator_quality.py` — injected-case grading of the evaluator itself.
- `evaluation/suite/calibration.py` — isotonic regression (PAVA) with ECE/Brier before/after; maps are grader-specific by construction.

### Stage Cache

Identical stage calls are content-addressed to disk (`metrics/stage_cache/`): prompt edits, model swaps, schema changes miss automatically. No TTL logic exists because staleness is structurally impossible. Failures are never cached; hits book zero tokens. Disable for true-latency measurement:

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
├── evidence_gate.py     # Production abstention gate (fact derivation + rule ladder)
├── graph.py             # StateGraph definitions, web search infra & routing logic
├── main.py              # Application runner CLI and bootstrap entrypoint
├── model_router.py      # Multi-provider stage routing engine + token accounting
├── models.py            # Pydantic schemas and typed state mappings
├── policy.py            # Stage → model policy map (env-overridable)
├── retrieval.py         # Retriever, RRF Fusion, and Agentic Search loop
├── stage_cache.py       # Content-addressed disk cache for stage LLM calls
├── requirements.txt     # Project dependencies
├── evaluation/          # Retrieval benchmarks + golden datasets + diagnostics
├── metrics/             # Local run artifacts + stage cache (gitignored)
└── tests/               # pytest suite + golden_set evaluation harness
```

---

## License

MIT. See [LICENSE](LICENSE).
