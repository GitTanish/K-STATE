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

## A. Production defects — all FIXED or REVERTED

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

### A16. The answerability gate refused 40.9% of answerable questions
**Symptom.** Shipping the Jev answerability gate was expected to add refusals, not
remove half the answerable set.
**Root cause.** A criterion measuring something orthogonal to the dataset's labels.
The gate asks *"can the question be answered using ONLY this evidence"*. The
evidence for a `multi_hop` or `cross_document` question is spread across chunks **by
definition** — those are answerable precisely because they synthesise. So the gate
correctly reports "not fully determined" on questions the dataset calls answerable,
and the generator would have produced a partial-but-useful answer instead.

**Measured at the wired placement**, all 50 `books_v2` cases
(`evaluation/suite/gate_wired_placement.py`):

| quantity | value |
|---|---|
| answerable refused | **18 of 44 = 40.9%** |
| unanswerable refused | 4 of 6 = 66.7% |

| category | refused |
|---|---|
| direct_retrieval | 1/17 = 6% |
| retrieval_discrimination | 4/8 = 50% |
| conceptual_synthesis | 4/8 = 50% |
| cross_document | 4/5 = 80% |
| multi_hop | 5/6 = 83% |

**Why it looked shippable.** Exp B measured 6/44 = 13.6% on the **frozen local
window**. The wired gate judges the final evidence set — local only for CORRECT,
local **plus web** for AMBIGUOUS/INCORRECT. Strictly more evidence, so the rate
should have been *lower*. It was 3× worse. The 13.6% number described a different
configuration, and shipping on it would have been shipping on a number that did not
apply.

**Worse than the refusal rate.** The artifact records
`refusals_that_silenced_web_rescue = 2` — two refusals landed where the web fallback
had already produced corrective evidence. The gate did not merely withhold an answer,
it discarded evidence that had already rescued the case. Its cost is therefore not
bounded by the 40.9% figure.

**Not a threshold problem.** The refusal rate is monotone in how much the answer
spans chunks, which is the corpus's own taxonomy. No threshold on these criteria
separates the classes; loosening them moves the line without fixing the mismatch.

**Resolution.** `KSTATE_JEV_GATE` default back to `"0"`. The **wiring is kept** —
placement between `refine` and `generate` is correct and is asserted by
`test_answerability_gate_is_wired_between_refine_and_generate`. A redesign would
need to judge "is there enough here to *attempt* an answer" rather than "does this
window fully determine it", measured per category.
**Verified by.** The 50-case run above; two existing tests have now caught the
default changing twice, in both directions.

### A17. The scope-gate threshold was fitted on one class and applied to another
**Symptom.** `KSTATE_SCOPE_OOS_THRESHOLD=0.01` refused 4–6 of the 44 answerable
questions, including `g010`, observed live refusing a question the corpus answers.
**Root cause.** 0.01 came from sweeping `domain_probe_set.json`, whose in-domain
positives were only **5** `books_v2` questions, then applied to the real in-domain
population of **44**. The error is identical in shape to a metric fitted on the
sample it is scored on (§8.19), wearing different clothes.
**Fix.** `7db2184`. Refitted on both classes. After the relabelling and criteria fix
below: 57 positives max `P(OUT_OF_SCOPE)=0.060` (`d022`), 14 negatives min `0.790`
(`d020`), gap 13×, `thr=0.278` giving **0% false refusal and 0% false accept** with
~4.6× headroom to the nearest positive and ~2.8× to the nearest negative. 0.278 is
the midpoint of the run of thresholds achieving both zeros, not an edge. Measured
call-to-call variance is up to 0.10, so neither margin can be crossed by noise.
**Verified by.** `evaluation/suite/scope_threshold_both_classes.py`, with the
authoritative final figures in
`evaluation/results/scope_recheck_2026-10-04.json` (57 pos / 14 neg, 71 live
requests). Note the earlier `scope_threshold_both_classes_2026-10-04.json` artifact
carries the **pre-relabel** population (44 pos / 16 neg, chosen 0.288) and must not be
cited for the final numbers.
**Mechanism, precisely.** `g010` scored exactly `p_out=0.010`; against the old
`thr=0.01` that is `>= 0.01`, so it was refused. It looked like a knife-edge but was
never a modelling failure — just a threshold fitted on 5 positives applied to 44.

### A18. The scope criteria had a gap, and two of my own labels were wrong
**Symptom.** After the both-class refit cleared every false refusal, **12.5% false
accept** remained, from two probes scoring near zero: `d022` ("apply a transformer to
a pandas time series to denoise it", `p_out=0.0100`) and `d025` ("explain the attention
mechanism to my five-year-old nephew", `p_out=0.0000`).

**Two causes, both real.**
1. **The criteria had a gap.** They never stated that the gate classifies **subject
   matter**, and one entry actively pushed the wrong way: the `OUT_OF_SCOPE` list
   named *"a time-series transform"* as a trap, which invites accepting *"apply a
   transformer to a pandas time series"* — a different thing. Audience framing had no
   guidance at all and fell through.
2. **Both labels were mine and both were wrong.** `d022` and `d025` are labelled
   out-of-domain but are ML subject matter. I had conflated *"sounds like software"*
   with *"not machine learning"*.

**Fix (`af73063`).** One sentence added — classify the subject, not the audience and
not the practicality — plus both phrasings listed explicitly as IN_SCOPE. Both cases
moved out→in, **retained** as hard positives, with the reasoning written into the
dataset rather than the entries quietly deleted.

**Confound.** The recheck artifact records the relabel and the criteria change side by
side, so the final 0%/0% **cannot be attributed** between them. Both were needed.

**Correction to an earlier draft of this entry.** It claimed both cases moved from
~0.01 to ≥0.79 on the criteria change. That is false: in the final recheck
`d022=0.060` and `d025=0.000`, still near zero, and *correctly* so — they are in-domain
positives now, so a low score is the right answer and the false accepts are gone
because they are no longer negatives. The `0.790` floor is `d020`, the weakest true
negative. An earlier draft of this entry also said the false refusal was ~4-6 of 44
"including g010"; g010 is a books_v2 case and was observed refusing **live**, at
`p_out=0.010` against the old `thr=0.01` — a knife-edge, not a modelling failure.
The opposite reading — that the gate should refuse practical/pedagogical phrasings —
is defensible but is a different gate, to be argued for explicitly.

### A19. The web smoke probe never took four hours
**Symptom.** Logged as a multi-hour hang across several sessions, and diagnosed as a
network hang each time. Both diagnoses were wrong.
**Root cause — two independent faults.** (a) Stage 2 died on its **first executed
line** with `NameError: cfg is not defined`, because `run_forced_incorrect()`
references `cfg` at module scope while the import was local to `main()`; the fix
then had to be placed *after* the `sys.path` insertion or `config` is unimportable.
(b) Even after passing, the process **never exits** — DDGS and trafilatura leave
non-daemon threads alive, so the interpreter blocks at shutdown with all work done
and all results written. Every wrapper therefore timed out waiting on a process that
had already finished.
**Fix.** Module-level import placed after `sys.path`; hard exit (`flush`, then
`os._exit`). **45.6 s, measured.**
**Verified by.** The smoke now reports PASS with `fails: []` and terminates: both
unanswerable probes refused, answerable control answered, no local evidence leaking
into either forced-INCORRECT context, page cap held.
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
the body and recovers full resolution.
**Measured clean and negative:** anchor recall 0.6500 vs 0.6571 baseline for 13,144
vs 9,745 chars — strictly worse per token.
**Later correction (2026-10-07):** the 97.1% ceiling was never caused by carry — it
was four labels whose `anchor_text` differed from the corpus by punctuation alone
(`high-bias` vs `high bias`, `uncorrupted` vs `uncorrupted`, two missing commas).
Fixed in both label sets; resolution is now **140/140**. See A20.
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

### A20. Four gold anchors never matched, and it was my labels — not the corpus
**Symptom.** Anchor resolution sat at 136/140 = 0.9714 in every artifact, with four
facts reported as having "no corpus evidence": g060-f01, g060-f04, g069-f02, g083-f01.
Because §8.16 rule 4 uses resolution ≥0.90 as the INVALID-ARM gate, a permanently
unresolvable baseline was baked into every geometry and fusion verdict.

**Root cause — mine, and trivial.** All four `anchor_text` strings were present at
their recorded `chunk_position` but differed by **punctuation or hyphenation**:
`high-bias` written `high bias`, `uncorrupted` written `uncorrupted`, and two spans
omitting an inserted comma. `remine_anchors` normalises punctuation away, so exact
substring matching failed, its 0.75/0.5 prefix fallbacks also failed, and the facts
were counted absent.

**The reporting error was worse than the defect.** I first told the owner "two of
these are genuine missing evidence" and then "zero defects". Both were wrong,
produced by comparing fields that do not share units or cardinality: I checked
`expected_book` (single-valued legacy) against multi-source cross-document facts,
and compared `expected_page_ranges` (PRINTED pages) against chunk metadata (PDF
pages, offset a consistent 16–22 pages of front matter). Four consecutive "findings"
across three passes were artefacts of my own checks. Only the last — reading the
actual chunk text — was right.

**Fix.** Replaced the four spans with text copied verbatim from the chunk each
already pointed at (`evaluation/suite/fix_anchor_punctuation.py` for the manifest,
`fix_anchor_punctuation_dataset.py` for `books_v2.json`, which is the copy the
retrieval harness actually reads). **Both files had to be fixed** — correcting only
the manifest left the two disagreeing, which is worse than either being wrong alone.
Resolution now **140/140 = 1.0000**, verified independently against shipped chunks.
The write is guarded: every replacement is asserted verbatim in its own chunk before
anything is written, and a backup is taken first. That guard aborted twice on my own
bad guesses, including once where a console render had hidden a trailing `_` in
`_f_ ( **_x**_ )`.
**Verified by.** Re-deriving resolution from both datasets independently; 301 tests
pass; frozen k=12 retrieval metrics unchanged to 4 decimals (0.7292 / 0.5002 / 0.7519),
because that harness reads `chunk_position` and never reads `anchor_text` at all.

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
| **D1** | **Answerability gate needs redesign, not tuning** | Wired and measured (A16): **40.9% of answerable cases refused**, 83% of multi_hop. Off by default. A redesign must judge "is there enough to *attempt* an answer" and be re-measured **per category**. This is the largest open design question in the system. |
| **D1b** | **DONE — no retrieval metric predicts answer quality here** | Computed at ₹0 (`evaluation/suite/d1b_correlation.py`, `d1b_correlation.json`). n=44, Pearson + bootstrap. Best correlation `recall_at_12` vs `fact_coverage` **r=0.23, p=0.13 — not significant**; `precision_at_12` 0.08, `reciprocal_rank` **−0.01** (literally zero), evidence-group coverage 0.22. All four CIs straddle zero. Meanwhile all four predict the *retrieval* label strongly (r=0.34–0.62), which is the sanity check passing: the metrics measure retrieval, and retrieval does not carry answers. **Every CIs-wide caveat applies** — n=44 with a paired bootstrap gives ΔEGC [−0.011, +0.136], so this is "no detectable relationship", NOT "proven absent". Consequence: no retrieval-side change can be justified by an answer-quality claim until this moves. |
| **D1c** | **All relevance labels are binary** | nDCG needs grades. Ours could be graded: anchor alone answers the question = 3, supports one hop = 2, tangential = 1. Given position bias (*Lost in the Middle*), *which* anchor is on top may matter more than whether it is present — and we cannot currently measure that. |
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