# K-STATE Architecture Audit — 2026-10-03

Scope: `api.py`, `graph.py`, `retrieval.py`, `model_router.py`, `caching.py`, `stage_cache.py`, `config.py`, `policy.py`, `main.py`.
Cross-checked against `AUDIT_REPORT.md`, `WORKFLOW_MAP.md`, `DECISION.md`, `HANDOFF.md`, `README.md` so that only **missed** items are logged as new.

Evidence labels: **VERIFIED** = reproduced by running code; **CODE** = read directly from source, deterministic; **KNOWN** = already in an existing doc (listed for completeness, not new).

Scratch scripts used: [diag_generate.py](file:///C:/Users/Admin/.gemini/antigravity-ide/brain/d15ca7bc-862d-46ad-84b9-063b7f06286d/scratch/diag_generate.py), [verify_retriever.py](file:///C:/Users/Admin/.gemini/antigravity-ide/brain/d15ca7bc-862d-46ad-84b9-063b7f06286d/scratch/verify_retriever.py) (offline, no LLM calls).

---

## Summary

| # | Severity | Area | Finding | Evidence |
|---|---|---|---|---|
| 1 | **Critical** | Ops | Production LLM key expired: every LLM stage 401s | VERIFIED |
| 2 | **High** | Graph | Agentic decomposition contributes **zero** documents | VERIFIED |
| 3 | **High** | API/Cache | Failure/refusal answers are cached as real answers | CODE |
| 4 | **High** | API/Cache | Response cache key ignores `upper_th`/`lower_th`/`max_turns` | CODE |
| 5 | Medium | Retriever | Zero-score BM25 padding injected into RRF results | VERIFIED |
| 6 | Medium | Graph | `INCORRECT` and `AMBIGUOUS` behave identically | CODE |
| 7 | Medium | API | `tokens_used` cross-contaminated across concurrent requests | CODE |
| 8 | Medium | Router | Stream retry after partial output duplicates text | CODE |
| 9 | Medium | Router | Generate-stage tokens never counted (custom base URL) | CODE + lib source |
| 10 | Medium | Security | Web page fetch is an SSRF vector, no body size cap | CODE |
| 11 | Medium | Cache | Redis errors after boot crash the request instead of degrading | CODE |
| 12 | Medium | Cache | Sliding TTL + no KB/model version in key → stale answers forever | CODE |
| 13 | Medium | Ops | Checkpoint DB grows unbounded (108 MB) and is never read | CODE + disk |
| 14 | Medium | API | `/query` calls blocking Redis on the event loop | CODE |
| 15 | Low | Retriever | Marker page-split regex never matches → every page = 1 | CODE + lib source |
| 16 | Low | Graph | `generate` swallows exceptions without logging | VERIFIED |
| 17 | Low | Router | Exhausted retries discard the real provider error | CODE |
| 18 | Low | API | SSE emits empty `verdict` events on every node | CODE |
| 19 | Low | Graph | `refine` truncation drops web evidence first | CODE |
| 20 | Low | Retriever | No corpus-consistency check on load; silent backend fallback | CODE |
| 21 | Low | Retriever | Dead code: `AgenticSearchLoop`, `dense_search`, `sparse_search`, unused state fields | CODE |
| 22 | Low | Web | `_search_cache` is unbounded | CODE |
| 23 | Low | Security | Non-constant-time key compare; no question length cap; `0.0.0.0` default bind | CODE |
| 24 | Low | Tests | `execute_agentic_turn_node` has no test; dead `AgenticSearchLoop` has ~10 | CODE |

---

## 1. RESOLVED — expired production key (was VERIFIED, key since replaced)

> **Status 2026-10-03: the aicredits production key has been replaced. This
> finding is closed.** Retained for history. Note the evidence class: the 401 was
> verified by live call at the time, but an independent re-check on 2026-10-03
> could not reproduce it (`api.aicredits.in` failed DNS from that machine), and
> no repo log or artifact corroborates a same-day production-key 401 — the
> `expired_api_key` hits in DECISION/HANDOFF are historical Groq/eval incidents,
> not this. Severity was sound; the "VERIFIED" label was not reproducible on
> demand.

`Stage.*` default to `aicredits:openai/gpt-4o-mini` ([policy.py:26](file:///c:/Users/Admin/Downloads/K-STATE/policy.py#L26)) with a single key.

```
openai.AuthenticationError: Error code: 401 - {'error': {'code': 401, 'message': 'API Key Expired'}}
perms: [('aicredits:openai/gpt-4o-mini', 0)]
[node] answer: Generation error fallback channel triggered.
```

Live consequence: `check_domain_scope` fails first and routes every query to `fail` with "temporarily unable to determine…" ([graph.py:413-415](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L413-L415)). No provider failover exists (one model, one key). Combined with #3, if Redis is up these refusals are being cached.

> Still worth fixing structurally, independent of the key: **no provider
> failover on a single model + single key** remains a real availability risk, and
> the #3 refusal-caching interaction is unchanged by rotating the credential.

## 2. High — agentic decomposition is a no-op on evidence (VERIFIED)

[graph.py:461-465](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L461-L465):

```python
all_docs = (state.get("docs", []) + fresh)[: settings.max_agentic_docs]
```

`retrieve` puts `hybrid_candidates=60` docs in state; the cap is `max_agentic_docs=30`. Original docs are first, so **every fresh sub-query doc is sliced off**. Then `eval_each_doc` grades only the first `doc_grade_top_n=12` — all from the original query.

Measured with the real index and three sub-queries:

```
turn 1: state=60 fresh=58 after_cap=30 fresh_survived=0 fresh_reaching_grader=0
turn 2: state=30 fresh=50 after_cap=30 fresh_survived=0 fresh_reaching_grader=0
turn 3: state=30 fresh=59 after_cap=30 fresh_survived=0 fresh_reaching_grader=0
```

The complex path pays for decomposition + N hybrid searches and gets identical evidence to the factual path. D-012 (the cap) never noted this side effect. Any evaluation claim about "agentic multi-hop" benefit is unsupported by the code path.

## 3. High — fallback and refusal strings cached as answers (CODE)

[api.py:171-172](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L171-L172) and [api.py:283-296](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L283-L296) cache unconditionally. Cached content includes:

- `"Generation error fallback channel triggered."` with the pre-existing verdict (can be `CORRECT`) — [graph.py:646,649](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L646-L649). (The verdict-unchanged part is KNOWN, `WORKFLOW_MAP.md:67`; the caching consequence is not.)
- `classification_error` refusals from a transient provider outage.

Because of #12 (sliding TTL), a popular poisoned entry never expires.

## 4. High — cache key ignores per-request overrides (CODE) — *not novel, already logged*

> **Not a new finding.** `WORKFLOW_MAP.md` (~line 84) already records this
> verbatim, including the slider consequence: *"The response cache ignores the
> semantic inputs. Key is `request.question` alone (`api.py:122`), so a request
> with different `upper_th`/`lower_th`/`max_turns` sliders is served an answer
> computed with different thresholds."* This audit's header claims missed items
> are logged as new; that claim fails for this item. Kept because the severity
> and the fix location are sharper here.

[caching.py:60-64](file:///c:/Users/Admin/Downloads/K-STATE/caching.py#L60-L64) keys on `question` only — `_get_key(question, tier)` hashes nothing else. A request with `upper_th=0.95` is served the answer computed at `0.7`, and its own result overwrites the default entry. The UI sliders silently do nothing on a cache hit.

Both attributions are correct at different layers: `caching.py:60-64` is the key construction (root cause), `api.py:122` is the call site that can only pass the question.

## 5. Medium — BM25 zero-score padding in RRF (VERIFIED)

[retrieval.py:279-284](file:///c:/Users/Admin/Downloads/K-STATE/retrieval.py#L279-L284) takes the top-60 BM25 indices with no `score > 0` filter. When few chunks match, the remainder is index order (`0,1,2…` = book1 front matter), and RRF credits them by rank.

```
max BM25 score: 0.0  nonzero: 0
zero-score sparse 'hits' fused into results: 31/60
sample: [book1 | section: Information Science and Statistics | pp.2-3] | _Series Editors:_ M. Jordan
```

For normal queries (tested: Adam epsilon) the top-60 had no zero scores, so impact is limited to rare/OOV/typo queries — but those are exactly the queries the grader must then reject. Related: all 6,721/6,721 chunks embed a `[stem | section: … | pp.]` header in `page_content`, so BM25 and embeddings index the book stem and section title as body text (a design choice, but undocumented as a ranking bias).

## 6. Medium — `INCORRECT` ≡ `AMBIGUOUS` (CODE)

[route_by_evaluation_verdict](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L705-L718) sends both to `rewrite_query → web_search → refine`, and [refine](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L577) merges `good_docs + web_docs` for both. CRAG's INCORRECT action discards local evidence; here the verdict has no behavioural effect beyond labelling.

> **Correction to an earlier draft of this section.** It previously claimed
> `good_docs` "can still hold chunks scored 0.1–0.3 (rubric: TANGENTIAL)". That
> range is impossible. With `lower_th=0.1` (config.py:16) and
> `blended = 0.65·max_s + 0.35·mean(top3)` (graph.py:527), the smallest
> `blended` attainable for a given `max_s` is when the other two top-3 scores are
> 0, giving `blended ≥ (0.65 + 0.35/3)·max_s = 0.7667·max_s`. `INCORRECT`
> requires `blended ≤ lower_th = 0.1` (graph.py:538-544), therefore
> `max_s ≤ 0.1304`. And `good_docs` only admits `score > lower_th`
> (graph.py:518), so on `INCORRECT` the retained chunk must score in
> **(0.10, 0.1304]**. Any chunk at 0.15+ forces `blended > 0.1` → `AMBIGUOUS`.

**The headline is unaffected; the supporting detail was wrong.** The two
verdicts really are behaviourally identical, and `good_docs` really is non-empty
on `INCORRECT`. But the retained evidence is confined to the **IRRELEVANT** band
(rubric: `0.00-0.14 IRRELEVANT`), never `TANGENTIAL` (`0.15-0.44`). That makes
the leaked evidence *weaker* than originally stated, not stronger — it is
marginal near-threshold text, not on-topic-but-insufficient evidence.

Also: grader exception → `INCORRECT` ([graph.py:530-536](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L530-L536)), so an LLM outage silently converts a local query into a web query.

## 7. Medium — `tokens_used` contamination under concurrency (CODE)

[api.py:139-150](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L139-L150) diffs a **process-global** counter. Two overlapping requests each report the sum of both. KNOWN that it is a router delta (`WORKFLOW_MAP.md:69`); the concurrency error is not noted. Stage-cache hits also book 0 tokens (documented intent in `stage_cache.py`).

## 8. Medium — streaming retry duplicates partial output (CODE)

[model_router.py:391-421](file:///c:/Users/Admin/Downloads/K-STATE/model_router.py#L391-L421): the comment says a stream that already yielded cannot be retried, but nothing checks `emitted`. A mid-stream 429/503 restarts on the next permutation and `generate` concatenates partial + full answer. SSE clients see duplicated tokens too.

Also: `"Empty stream from provider"` is not classed as transient, so it raises immediately instead of rotating.

## 9. Medium — generate tokens never counted (CODE + lib source)

`langchain_openai` enables `stream_usage` only for the default OpenAI base URL ([base.py:1156](file:///c:/Users/Admin/Downloads/K-STATE/.venv/Lib/site-packages/langchain_openai/chat_models/base.py#L1156)). aicredits uses a custom URL, so streamed chunks carry no `usage_metadata` and the FINAL stage — the largest prompt — books 0 tokens. Fix: pass `stream_usage=True` in `_build_client` for OpenAI-compatible providers.

## 10. Medium — SSRF and unbounded fetch in web enrichment (CODE)

[_fetch_page_text](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L103-L133) GETs any `http*` URL from search results with `follow_redirects=True`, no private/loopback/link-local IP check, and `resp.text` reads the full body before the char cap. A poisoned result or redirect can hit `127.0.0.1:6379`, `169.254.169.254`, or stream a multi-GB file into memory. Prompt injection via web text is KNOWN (`WORKFLOW_MAP.md:86`); SSRF and body size are not.

## 11. Medium — Redis failure is not degraded (CODE)

`CacheManager.get/set` ([caching.py:66-96](file:///c:/Users/Admin/Downloads/K-STATE/caching.py#L66-L96)) have no exception handling. If Redis goes away after boot, `/query` returns 500 and `/query/stream` emits `error` — the cache, an optimisation, takes down the request. Conversely, if Redis is down at boot it never reconnects.

## 12. Medium — cache staleness (CODE)

- `get()` re-`setex`es with the full TTL on every hit → sliding expiry; hot entries live indefinitely.
- Key has no KB/index version, model, or prompt-style component → re-indexing or switching `KSTATE_FINAL_PROMPT` keeps serving old answers.
- `WARM`/`COLD` tiers are read on every miss (3 Redis round trips) but never written anywhere.

## 13. Medium — checkpoint DB unbounded and unused (CODE + disk)

Every request gets a fresh `thread_id` ([api.py:134](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L134)), and every node returns `{**state}` including full `docs` lists (60 Documents), so each step checkpoints the whole state. `kstate_checkpoints.sqlite` is **108 MB** (+4 MB WAL). Nothing in the API ever reads a checkpoint; there is no pruning.

## 14. Medium — blocking Redis on the event loop (CODE)

`/query` calls `cache_manager.get` synchronously ([api.py:122](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L122)), and `socket_timeout=5`. `/query/stream` correctly uses `asyncio.to_thread`. A slow Redis stalls every concurrent request for up to 5 s.

## 15. Low — Marker page split never matches (CODE + lib source)

[retrieval.py:193](file:///c:/Users/Admin/Downloads/K-STATE/retrieval.py#L193) splits on the literal `{PAGE_NUMBER}`. Installed marker emits `"{" + str(page_id) + "}" + page_separator` (`marker/renderers/markdown.py:80`), i.e. `{0}`, `{1}`… So the whole book becomes one page and every chunk gets `pp.1-1`. `page_id` is also 0-based while the code numbers from 1. Not production (`ingest_backend="pymupdf_md"`), but any marker bake-off page metrics would be invalid.

## 16. Low — `generate` swallows errors (CODE, was VERIFIED)

[graph.py:648](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L648) bare `except Exception` with no `logger.exception`.

> **Correction.** An earlier draft said "today's 401 is invisible in
> `server_err.log`". That overreaches: earlier provider calls on the same request
> *do* log. `check_domain_scope` (graph.py:412-414) catches with
> `logger.exception("Domain classification failed.")`, and the doc-grading path
> (graph.py:530-531) logs `logger.warning(..., exc_info=True)`. A dead key is
> visible at those points. **Only the FINAL-stage handler is silent**, so the
> precise claim is: a generation failure that leaves earlier stages healthy is
> unlogged. Downgraded from VERIFIED to CODE accordingly.

## 17. Low — exhausted retries lose the cause (CODE)

[model_router.py:423](file:///c:/Users/Admin/Downloads/K-STATE/model_router.py#L423) raises a generic `RuntimeError`; `ainvoke_stage` correctly re-raises `last_error`, the streaming path does not.

## 18. Low — empty `verdict` SSE events (CODE)

Nodes return `{**state}`, so `"verdict" in node_update` is true for every node and [api.py:238-240](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L238-L240) emits `{"type":"verdict","verdict":""}` for `check_domain_scope`, `retrieve`, etc. Clients must filter empties.

## 19. Low — `refine` truncation order (CODE)

`ctx = good_docs + web_docs` then `[:max_refined_chars]` ([graph.py:577-598](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L577-L598)). On `AMBIGUOUS`, the corrective web evidence is what gets cut first when local evidence is large.

## 20. Low — retriever load robustness (CODE)

[load_vector_store](file:///c:/Users/Admin/Downloads/K-STATE/retrieval.py#L238-L254): if `faiss_index/` exists but `chunks.pkl` is missing, chunks are rebuilt (possibly with a different backend) with no `len(chunks) == index.ntotal` check; BM25 can likewise be stale vs chunks. Currently consistent (VERIFIED: 6721 / 6721 / 6721). `builders.get(backend, build_chunks)` silently falls back to pypdf on a typo. `pickle.load` / `allow_dangerous_deserialization=True` trust any file at those paths.

## 21. Low — dead code and dead config (CODE)

- `agentic_search_loop` is constructed ([graph.py:213](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L213)) but never called by any node. Its `_async_fetch_subquery` would web-search every sub-query unconditionally.
- `dense_search` / `sparse_search` unused by the graph; `top_k=4` only applies to them, so "production `top_k=4`" (`AUDIT_REPORT.md` §4) does not describe the live path (60 retrieved → 12 graded).
- State fields never written by any node: `retrieval_route`, `query_confidence`, `total_tokens`, `prompt_tokens`, `completion_tokens`.
- `route_by_retrieval_quality` `fail` branch unreachable — KNOWN (`WORKFLOW_MAP.md:700`).
- `evidence_gate.py` is deliberately unwired (its docstring says so) — informational.

## 22. Low — `_search_cache` unbounded (CODE)

[graph.py:53](file:///c:/Users/Admin/Downloads/K-STATE/graph.py#L53): entries are only evicted when the same key is read after expiry. Long-running server memory grows with distinct queries.

## 23. Low — security hygiene (CODE)

- `api_key != SECRET_TOKEN` ([api.py:43](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L43)) — use `secrets.compare_digest`.
- `QueryRequest.question` has no max length → unbounded LLM cost per request.
- `main.py` defaults `--host 0.0.0.0` with `allow_origins=["*"]`.
- `asyncio.create_task` result not retained ([api.py:294](file:///c:/Users/Admin/Downloads/K-STATE/api.py#L294)) — task can be GC'd before completion.

## 24. Low — test gaps (CODE)

No test exercises `execute_agentic_turn_node` (which is why #2 survived), while the dead `AgenticSearchLoop` has ~10 tests in `tests/test_retrieval_unit.py`. No test covers cache-key/override interaction or caching of fallback answers.

---

## Retriever: verified clean

- Corpus invariant: 6,721 chunks = 6,721 FAISS vectors = 6,721 BM25 docs.
- `hybrid_search` returns `hybrid_candidates` (60) in ~0.4 s including query embedding.
- For an ordinary query, the BM25 top-60 has no zero-score entries (min 12.35).
- RRF dedup by `get_doc_hash` is consistent between FAISS docstore and `chunks.pkl` documents.

## Suggested fix order

1. Rotate the aicredits key (or add a second provider in `STAGE_*_MODEL`).
2. Do not cache responses whose answer is a fallback/refusal or whose verdict is `UNSUPPORTED`; add overrides + a KB/model version to the cache key.
3. Fix #2: cap `state["docs"]` to the graded window before appending, or interleave fresh docs, and add a unit test for `execute_agentic_turn_node`.
4. Filter `score > 0` in BM25 candidates.
5. Enforce `emitted` in `astream_text`, enable `stream_usage`, log in `generate`.

All fixes need sign-off; none have been applied.

## Test suite

`pytest -q`: **256 passed, 2 skipped** in 77.5 s (HF offline). Green, which is itself a finding: none of #2–#14 is caught by the suite.
