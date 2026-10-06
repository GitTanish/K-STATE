# Problem log — what broke, why, and how we know it is fixed

Operational companion to `EVALUATION.md` (measurements and experiments) and
`AUDIT_REPORT.md` (knowledge-base integrity). Neither of those is the right home
for a defect-and-repair record, so this file is.

Every entry states the symptom, the root cause, the fix, and **the evidence that
the fix works**. That last column is the point: most of the defects here were
invisible to the test suite, and several were invisible to the quality metrics
too. "Fixed" without a verification is a claim, not a repair.

Last updated 2026-10-04. Suite at time of writing: **284 passed**.

---

## How to read the status column

| Status | Meaning |
|---|---|
| **FIXED** | Changed in code, and there is a check that would fail if it regressed |
| **REFUTED** | Hypothesis tested and rejected. No defect; a recorded negative |
| **OPEN** | Known, not done, with a stated reason |
| **DEFERRED** | Known, deliberately not done — owner's call |
| **INVALID** | Measured, but the measurement was untrustworthy, so the arm is excluded |

---

## A. Production defects — all FIXED

### A1. `web_page_chars` was dead config
**Symptom.** `config.web_page_chars = 1500` was passed into `_fetch_page_text`,
accepted, and discarded. Full extracted pages reached the answerer.
**Root cause.** The cap was applied only in the logger, never to the return value.
**Impact.** ~8.7k tokens per web search, roughly 2× a 20-chunk local batch.
**Fix.** `16c2d06`. `_select_passages` scores newline-separated blocks by
query-term overlap and keeps the matching ones in page order; `_cut_at_sentence`
cuts at a sentence boundary and skips a block with no clean boundary rather than
cutting mid-word. Head truncation was measurably the wrong policy — the first
1,500 chars of real result pages are site chrome.
**Verified by.** `test_select_passages_prefers_query_relevant_paragraphs`,
`test_cut_at_sentence_avoids_mid_word_truncation`, `test_fetch_page_text_applies_char_cap`.

### A2. Search snippet was overwritten by the page excerpt
**Symptom.** `_snippet_docs` put the engine's snippet in `page_content`, then
`_enrich` replaced the whole thing with the page excerpt.
**Root cause.** Unconditional assignment.
**Impact.** The only query-targeted text in the result was discarded.
**Fix.** `16c2d06`. Snippet kept in metadata and prepended only when the extracted
text does not already contain it.

### A3. `INCORRECT` answered from the chunks it had just rejected
**Symptom.** `refine()` concatenated `good_docs + web_docs` for every verdict, so a
verdict of `INCORRECT` — documentation grade below threshold — still answered from
the evidence that failed the grade.
**Root cause.** No verdict-specific routing in `refine`.
**Impact.** CRAG semantics inverted on the failure path.
**Fix.** `16c2d06`. `INCORRECT` discards local evidence and the `agentic_context`
fallback; with no web docs it returns `""` and `generate` answers from the fixed
no-context string without spending a call. `AMBIGUOUS` unchanged, because its local
evidence is partial rather than irrelevant.
**Verified by.** `test_refine_incorrect_uses_web_docs_only`,
`test_refine_incorrect_with_no_web_docs_does_not_fall_back_to_local`.

### A4. Textbook provenance asserted on web-sourced context
**Symptom.** `enumerate_answer_prompt` tells the model it is answering "about a
specific textbook using only the supplied context". On the `INCORRECT` path the
context is public web pages, so the instruction asserts something false.
**Fix.** `16c2d06`. `enumerate_web_prompt`, selected only for
`verdict == "INCORRECT"` **and** style `enumerate`, adding a prompt-injection guard
(web page text is attacker-influenced input, not instruction).

### A5. `"enumerate_web"` was registered as a selectable style
**Symptom.** Listed in `ANSWER_PROMPTS`, so `KSTATE_FINAL_PROMPT=enumerate_web`
would apply web framing to a `CORRECT` request whose context *is* the textbook —
reinstating exactly the false provenance A4 removes.
**Root cause.** A verdict-conditional prompt exposed as a global style.
**Fix.** `16c2d06`. Selection is by verdict in `generate()`; not registered.
**Verified by.** `test_enumerate_web_prompt_structured_and_not_style_selectable`
asserts `"enumerate_web" not in ANSWER_PROMPTS`.

### A6. A duplicate prompt definition shadowed the real one
**Symptom.** Two `enumerate_web_prompt` definitions; the second won, so the
injection-guard test failed even though a correct version existed.
**Root cause.** A merge, not a design error.
**Fix.** `16c2d06`. Deduplicated, keeping the injection guard and the provenance
correction in one definition.

### A7. DDG timeout could not cancel its thread — shared-pool deadlock
**Symptom.** Web searches intermittently hung the whole process.
**Root cause.** `asyncio.wait_for(asyncio.to_thread(_run), timeout=...)` cancels
the *awaitable*, not the thread. A hung DDGS search therefore consumed a worker
slot in the loop's default `ThreadPoolExecutor` **permanently**. That pool is
bounded at `min(32, cpu+4)` — 8 on this box — and `retrieval.py` calls
`asyncio.to_thread(hybrid_retriever.hybrid_search, q)` on **every query**. Enough
hung searches would deadlock the entire RAG path behind a web search that had
already "timed out" and returned.
**Fix.** `463622f`. Two changes: `timeout=` is now passed to DDGS so the blocking
operation is bounded at the source, and the search runs on a dedicated 2-worker
executor so a leak can never reach the shared pool. `wait_for` retained as an outer
bound only.
**Verified by.** `evaluation/suite/web_timeout_design_probe.py` reproduces the
defect with pure-CPU sleepers and no network: 8 hung calls return in 0.52 s (the
timeout appears to work), leave 8 unreclaimed threads, and then a trivial
`to_thread` times out after 2.0 s. Post-fix, a real search returns 3 results in
3.2 s and the default pool still serves work.

### A8. The RRF diagnostic reported a wrong answer
**Symptom.** Claimed **21 of 21** gold anchors were "absent from the fused pool",
including three controls that demonstrably retrieve.
**Root cause.** Keyspace mismatch. Rank maps were keyed by pool index while gold
anchors were looked up by `chunks.pkl` position, so every lookup missed. A keyspace
mismatch reads exactly like a total retrieval failure.
**Impact.** Would have "refuted" fusion on a fabricated result.
**Fix.** `5bca0c3`. Rewritten to key every rank map by `get_doc_hash(doc)` — valid
in all three index spaces — and to call the production legs directly instead of
reimplementing them. The misleading output was **deleted, not kept**.
**Verified by.** Controls now land where they should: g003-f01 → fused 5,
g010-f01 → fused 1, g072-f01 → fused 10. Real result: **fusion is not the
bottleneck** — 0 of 4 lost anchors had a dense rank ≤ 12.

### A9. Domain classifier lied on failure
**Symptom.** Any exception returned `domain="OUT_OF_SCOPE"` with
`domain_confidence=1.0`. Observed live on g073: the run printed "This question is
outside my supported AI domain" when the INTENT call had actually failed and
retrieval never ran.
**Root cause.** Fail-closed conflated with fail-*decided*, and confidence was
fabricated rather than withheld.
**Impact.** A transient 429 became a user-visible policy refusal, indistinguishable
from a genuine refusal in the metrics, because the case still produced an answer and
a verdict.
**Fix.** `0447787`. Unknown is now `domain=""` (already a legal `State` value) with
confidence `0.0` and reason `classification_unavailable`. `fail_node` wording changed
so it reads as an outage.
**Deliberately unchanged:** the gate stays **fail-closed**. The corpus is three ML
textbooks so retrieval cannot answer a non-ML question, but a fail-*open* gate would
hand it to the web fallback — and the web answers anything. Only the
distinguishability changed, not the direction.
**Verified by.** `test_check_domain_scope_failure_is_not_a_scope_decision` asserts
the opposite of what the test asserted before — the old test **pinned the bug**.

### A10. Scope gate route was not pluggable
**Symptom.** The model was hardcoded onto `Stage.INTENT`, so the bake-off could not
run both arms from production code.
**Fix.** `0447787`. `KSTATE_DOMAIN_SCOPE=jev` (default) or `=prompt`.

### A11. `domain_confidence` reported 0.000 for a confident in-domain verdict
**Symptom.** The field stored P(OUT_OF_SCOPE) unconditionally, so a confident
in-domain result reported near-zero confidence — the same class of mislabelled
number as A9.
**Fix.** `0447787`. Stores the probability of the *assigned* class.

### A12. Unit tests were spending money
**Symptom.** After the default scope arm became Jev,
`test_check_domain_scope` and `test_check_domain_scope_fallback` made **real paid
API calls** — one returned a genuine 0.06, which read like a plausible assertion.
**Root cause.** Tests that mock the LLM path did not pin which arm was active.
**Fix.** `0447787`. Both pin `KSTATE_DOMAIN_SCOPE=prompt`, plus a guard test asserting
the default is *not* prompt so the pins stay load-bearing.

### A13. `page_end` was 1-based while `page` was 0-based
**Symptom.** `retrieval.py:107` wrote `page: p_start - 1` (0-based) and
`page_end: p_end` (1-based) — two conventions in one dict. **Every one of 6,721
chunks overstated its page span by exactly one.** A section printed pp.444-448 was
recorded as 443..448.
**Root cause.** Inherited, never validated; introduced in the same multi-feature
commit that introduced `chunk_size=1000` (`501270b`).
**Proof it was a defect, not a convention.** **0 of 6,721 chunks had
`page == page_end`**, which is impossible for a single-page section, and the 525
chunks yielding `page_end - page == 1` were precisely the `pp.A-A` ones. After the
fix exactly **525** chunks have `page == page_end` — a count this fix never
referenced, so it is independent confirmation.
**Fix.** `225efd4`. Both keys 0-based. **Cost was zero** — `page_end` appears in no
`page_content`, no `get_doc_hash` (which hashes `source | page | page_content`), and
no anchor record, so: no re-embed, no BM25 rebuild, **no anchor re-mine**. The FAISS
docstore holds metadata *copies* and was patched 6,721/6,721.
**Verified by.** Anchors 140/140 resolve with 0 page mismatches; g073 gold fused
ranks bit-identical `[42, 7, None]`; every aggregate retrieval metric bit-identical
at widths 12 and 20; production docstore consistent across all 6,721 positions.
Backups at `*.pre_pagebase`.

### A14. The validator could not see A13
**Symptom.** `verify_phase1_index.py` guarded with `page_end <= page`, which — given
keys that disagreed by one — was **unsatisfiable for valid data**. It never fired
while passing a corpus carrying the defect it existed to catch.
**Fix.** `225efd4`. Guard is now `page_end < page` in a single base.

### A15. A test pinned A13
**Symptom.** `test_pymupdf_page_number_is_one_based` asserted `page == 6` (correct)
**and** `page_end == 7` (the defect) in the same three-line body.
**Fix.** `225efd4`. `page_end == 6`, plus a new invariant test that pp.7-9 is
0-based 6..8 with span 2.

---

## B. Errors I made in my own harnesses — all FIXED

Recorded because the failure mode was consistent: **cheap validations were run after
expensive ones, and missing data was scored as if it were a real result.**

### B1. Multi-anchor metric used intersection instead of per-anchor (false `0.0000`)
A fact's gold anchors are *different passages in different chunks* — that is what
makes it multi-anchor. Intersecting the anchor sets asks "is there ONE chunk holding
every anchor", essentially never true, so every multi-anchor fact scored absent and
the primary metric was meaningless.
**Fix.** `all(anchor_set & window)` per anchor. Correct result: 14 multi-anchor
facts, not zero.

### B2. Zero-overlap metric measured something else
Printed `0.2%` against a documented `67%`. It counted only pairs crossing a section
boundary and used a substring test rather than the documented suffix→prefix measure.
That was not a refutation, it was a different measurement.
**Fix.** Reproduced the documented definition independently: **68.7%**, and
decomposed it — **93.7% at section boundaries** vs 68.7% overall, which is why
`chunk_overlap` structurally cannot reach it.

### B3. A duplicate function definition shadowed the correct one
The new dict-returning `zero_overlap_rate` was defined, then the old float-returning
one re-appeared later in the file and won. Crash: `TypeError: 'float' object is not
subscriptable`.
**Fix.** Dead definition removed.

### B4. Expensive work ran before cheap validation (~53 min wasted)
Embedded 8,561 and 6,721 chunks (~1,440 s and ~1,722 s) for two arms, *then*
discovered via a free substring check that their anchors resolved at 83.6% and
55.7% and marked both INVALID.
**Fix.** Anchor resolution is now a gate **before** the index build; sub-threshold
arms skip embedding entirely. Paid off immediately on the next run — `size800`
skipped its build, saving ~24 min.

### B5. Results were written after presentation (~85 min lost)
The scorecard raised `KeyError: '12'` on an INVALID arm that had no width data. The
JSON write happened *after* the scorecard, so ~85 minutes of completed measurement
existed only in a temp log.
**Fix.** Results written **before** the scorecard; the scorecard skips arms with no
width data. Two follow-on bugs from the same edit: my assertion was backwards
(required §8.19 to survive extraction of §8.19), and the repair then **dropped §8.20
entirely**. Caught only because I verified afterwards — which is now the habit.

### B6. The carry arm broke anchor contiguity (three attempts)
v1 prepended carried text *and* rebuilt the header — resolution 55.7%, header
duplicated, median chunk inflated 857→1,106, so it was never a single-variable test.
v2 fixed the header but still placed the carry *between* header and body, and
resolution stayed 55.7%: **`anchor_text` in the manifest is `header + body`
contiguous**, so anything inserted between them silently breaks it. v3 appends after
the body and recovers 97.1%.
**Measured clean and negative:** anchor recall 0.6500 vs 0.6571 baseline for 13,144
vs 9,745 chars — strictly worse per token.
**Lesson worth keeping:** a span that is contiguous in the data must stay contiguous
in every derived artifact.

### B7. Redundant expensive stages
PDF markdown re-parsed per arm (~700 s each, ~35 min total); index rebuilt per width
(16 full embeddings for one sweep).
**Fix.** Parse cached to `pages_md_cache.pkl`; index built once per bake and reused
across widths.

### B8. Embeddings appeared to hang
16 s CPU over 25 minutes with no output. Not compute — HF Hub round-trips blocking
on flaky DNS. Measured after the fix: 64 documents embed in 0.1 s.
**Fix.** `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` set in the probe scripts. A
low-CPU stall is a network symptom, not a slow algorithm.

### B9. Vacuous pass #1 — 100% API failure scored as a real result
Called a non-existent `JevClient.evaluate()`; all 27 requests raised; the scorer
defaulted missing probabilities to "out of scope" and reported **balanced accuracy
0.500** — indistinguishable from the degenerate always-refuse classifier.
**Fix.** Use the real `call()`; `sweep_jev` now **refuses to score** an arm with any
missing answer and reports INVALID.

### B10. Vacuous pass #2 — the web smoke never reached the branch it tested
Stage 1 passed while never exercising the key assertion. Neither unanswerable case
graded `INCORRECT` (g077 → AMBIGUOUS, g082 → CORRECT), so "no local leak into
INCORRECT" **never executed**.
**Fix.** Stage 2 pins the verdict and drives `web_search_docs → refine` with no
generation call. **Still incomplete** — see D3.

### B11. Wrong model ID for the endpoint
`typesafe/jev-1.13` is OpenRouter's namespaced ID; the adapter posts to TypeSafe
direct (`api.typesafe.ai/v1/systemone`) and returns **HTTP 400**. Verified both
directions: `jev-1.13.0` and `jev-latest` return 200.
**Fix.** `jev-1.13.0`.

### B12. Threshold grid floor truncated the search
The sweep ran 0.05–0.95 and the optimum landed exactly on the floor, meaning the true
optimum was outside the grid. Widened to 0.01–0.99; the optimum moved to 0.02.
**General rule:** an optimum at the edge of a grid is not an optimum.

### B13. Fusion grid had a gap that made "0.50 is best" unprovable
Grid jumped 0.00 → 0.50, so 0.50 was the left edge of what was sampled. Filled in
0.30–0.45; 0.50 is now a **true interior optimum** bracketed at 0.45 and 0.55.
**Same class as B12.**

### B14. Cost accounting reported the last call, not the total
`usage` was overwritten per iteration, so 27 requests were reported as one.
**Fix.** Summed, with an estimated USD figure.

### B15. Promote script depended on a file that was never written
Expected a scratch pickle from the safety check. `build_chunks_pymupdf_md` *returns*
the list; the disk write lives in `load_chunks`, which the check bypassed. The
check's comparison was still valid (in memory) but promotion had nothing to load.
**Fix.** Rebuild in memory; promote re-verifies preconditions itself rather than
trusting the earlier JSON.

### B16. Stale frozen artifact reported as a code defect
The stricter page guard flagged 73 out-of-range findings against `chunks_alt.pkl`,
the frozen D-030 bake-off artifact, which still carries pre-fix metadata (0
single-page sections vs production's 525).
**Fix.** The validator now **detects** that condition instead of reporting it, and
scopes its page checks. `body_geometry_identical` stays `true`.

### B17. Overstated a result, then had to retract it
Unbounded parent-child expansion looked like the win of the day (0.1429 → 0.5000).
It was **volume, not co-location**: 12 of 14 multi-anchor facts span more than one
section, so a section-level parent cannot co-locate them by construction. I also
wrote "chunk geometry is now closed" off a single unbounded run and had to retract
it.
**Fix.** Recorded as a **lead**; §8.19 bootstrapped the delta to a 95% CI of
[-0.071, +0.500] straddling zero.

### B18. Documentation defects
Sections inserted out of numeric order; §8.20 dropped during an extraction and
restored only because I verified; a §8.13 "intrinsic limit" conclusion written
without knowing chunk-geometry research exists.
**Fix.** Reordered to sequential 8.1–8.20; both corrections recorded in place.

---

## C. Refuted hypotheses — recorded negatives, not defects

| Hypothesis | Result | Where |
|---|---|---|
| Raise the graded window 12→20 | 1 of 13 facts; context volume traded for nothing | §8.3, §8.16 |
| Strip the duplicated section header | 0 of 13 clear the bar | `7a9ec15` |
| Change `rrf_k` | no effect; and 0/4 lost anchors had dense rank ≤12 | §8.14 |
| Weight dense:BM25 4:1 (the published prior) | **worse** than unweighted 1:1 on this corpus | §8.20 |
| Chunk size 800 | INVALID — broke gold spans; also lost recall | §8.16 |
| Overlap 150→200 | moved zero-overlap only 68.7%→63.5% | §8.16 |
| Carry boundary context (correctly implemented) | strictly worse per token | §8.16 |
| Per-chunk isolation for the gate | closed; the failure is judge reliability | §9.1 |
| Strict generator prompt | flipped 4/5 targets but collapsed control g072 | `7c7e699` |
| Neighbour stitching at fleet scale | −5 facts | `f28de47` |

---

## D. OPEN — known, with reasons

| # | Item | Why it is open |
|---|---|---|
| **D1** | **F2 / Jev answerability gate not shipped** | Measured 6/6 refusal on all 50 cases at ₹0.57, but opt-in via `KSTATE_JEV_GATE=1` and **default off**. If the 6/6 refusal result is assumed live in the served system, it is not. |
| **D2** | **Embedding model swap** | The only untried retrieval lever after §8.14, §8.16 and §8.20 closed fusion, geometry and weighting. Deferred as core infrastructure — owner's call, and the call was to defer. |
| **D3** | **Web path unverified end-to-end** | `web_path_smoke.py` stage 1 passes **vacuously** (B10). Stage 2 exists but has not completed a run. The `INCORRECT` merge fix is unit-tested, not smoke-tested. |
| **D4** | **g073 doc-grading verdict** | "Answer is in the books but the retriever misses it → does it route to the web?" is verified on both sides — retrieval puts 1 of 3 gold anchors in the window (ranks 42, 7, None), and given `INCORRECT` the route fires with no local leak — but the **grading verdict in the middle** needs `DOC_GRADING`, which resolves to the halted aicredits provider. |
| **D5** | **`neighbour1@12` needs an outcome run** | Wins the anchor co-location proxy (0.1429→0.3571 within budget) but the bootstrap CI straddles zero, the metric does not predict answers (§8.5), and Arm 2 measured the same ±1 mechanism on the outcome at −5 facts. **Unreconciled.** |
| **D6** | **RAGAS `answer_relevancy`** | Blocked on async-client detection through RAGAS 0.4.3's instructor layer; 5 documented attempts, all `TypeError` before any HTTP, **₹0 spent**. Recommendation is **not** to unblock: it is "an experiment on one borrowed metric, not a dependency," the fix is a mid-project dependency upgrade, and the project now has a calibrated, validated judge that measures the same property more precisely. |
| **D7** | **No held-out split anywhere** | ~8–10 experiments have run against the same 110 answerable facts. Pre-registration protects each experiment; it does **not** protect across them. Nothing today tunes on one half and reports on the other. |
| **D8** | **`enrich_chunk_ids_v2.py:96` implicit contract** | Compares `doc.metadata["page"]` to `anchor["page"]` in 0-based terms with no direct test coverage. Harmless today because the page-base fix kept `page` 0-based, which is exactly why that option was chosen. |

---

## E. DEFERRED by owner decision

| Decision | Detail |
|---|---|
| **aicredits halted** | `OPENAI_API_KEY` commented in `.env`. Guarded by `KSTATE_ALLOW_AICREDITS=1`. Restore by uncommenting one line. Blocks D4 and any answer-quality regression run. |
| **Embedder swap** | See D2. Correctly deferred: it changes the index, the docstore, every anchor, and `pipeline_fingerprint`. |
| **`_alt` and `pypdf_legacy` artifacts** | Not deleted. `chunks_alt.pkl` is the frozen D-030 bake-off record and is deliberately **not** rebuilt; the validator detects that it predates the page-base fix rather than reporting it as a defect (B16). |

---

## F. Standing rules this session established

1. **Cheap validation before expensive work.** Anchor resolution is a substring
   check; embedding is ~1,500 s. Gate on the cheap one. (B4)
2. **An incomplete arm is INVALID, never scored.** Three separate vacuous passes
   came from defaulting missing data into a plausible number. (B9, B10)
3. **Write results before presenting them.** (B5)
4. **A metric that cannot detect a known difference is not measuring anything.**
   Every probe now has a bookend check — e.g. BM25-only scores 0.6000 against the
   shipped 0.6571, proving the harness responds to fusion weighting before "no
   difference" is believable.
5. **An optimum at the edge of a grid is not an optimum.** (B12, B13)
6. **Low CPU + no progress = network, not compute.** (B8)
7. **Verify after every write, not before the next one.** Two sections were lost
   today by not doing this. (B5, B18)
8. **Keep contiguous spans contiguous.** (B6)
9. **`node`/`.venv` only.** `python` on PATH lacks `rank_bm25`; tests must run under
   `.venv\Scripts\python.exe`.