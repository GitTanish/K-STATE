# Issue remediation — 2026-09-23

Resolves the 16 issues listed after the Phase 3 completion run. Status per issue,
what changed, and what the change cost.

## Resolved

| # | Issue | Resolution | Evidence |
|---|---|---|---|
| 1 | Abstention never enforced in the final-answer path | Added `final_answer_gated_benchmark.py`: every case passes through the triage gate before any generation, and refusal is emitted **without an LLM call**. Added `abstention_gate.py` with a terminal refusal rule (absence-asserting facet, or triage ABSTAIN). | Unanswerable refusal rate **0.0 → 1.0** in all three arms; blind-judge unsupported-claim rate on probes **0.77–0.98 → 0.03**; 0 false refusals on 44 answerable cases |
| 2 | g059 invalid premise | **Resolved — owner-confirmed (option 1).** g059 stays answerable with `required_sources: [book1]`; the second fact is de-attributed to "prototype-based clustering by nearest centroid" and anchored to Bishop 1416/1419. Denominators stay 44/6, so all published metrics remain valid. Residual: `category` is still `cross_document` although the case is now single-book. | `DECISION.md` D-068, `verify_g059` output |
| 3 | Two more wrong legacy attributions | Corrected and validated: g057-f03 → book3/5535, g062 `required_sources` → `[book1, book3]`. Source-scope now enforced at promotion time (an anchor outside `required_sources` raises). | `promote_fact_anchors.py`, `SOURCE_STATUS_FIXES` |
| 4 | cross_document / multi_hop recall | Diagnosed as a **chunk-budget** problem, not a query problem: size-matched query decomposition gains nothing. Per-fact **interleaved prioritization** at the same 10-chunk budget: cross_document R@10 **0.400 → 0.733**, multi_hop **0.556 → 0.889**, overall R@10 **0.727 → 0.846**, MRR 0.453 → 0.546, cases with all facts covered 29 → 33. | `fact_recall_decomposed_2026-09-23.json` |
| 5 | Only 6/13 negative-probe distractors retrieved | **Not a retrieval defect.** The rate is 0.4615 in *all four* retrieval arms, including per-fact decomposition and prioritization — the near-miss simply is not retrievable for 7 of 13 facets. Refusal is now enforced by the gate instead of relying on retrieval luck. | same file, `negative_probe_distractors` |
| 6 | "Union > replacement" reversed | Superseded with a size-matched comparison. base-first union at 10 chunks was the wrong ordering; per-fact interleaving at the same budget dominates it. End-to-end the three arms are within noise on correctness (0.746 / 0.748 / 0.733) and prioritization reduces unsupported claims (0.438 → 0.396). | `final_answer_gated_arm_blind_2026-09-23.json` |
| 7 | Stale pool fingerprint | The gated benchmark **refuses to run** when the triage capture's index fingerprint does not match the current index (`--allow-stale-triage` to override). `triage_router_benchmark.py` now records full provenance. Gate capture used: `books_v2_triage_jev_2026-09-25_22-00-28.json`, fingerprint match confirmed. | `provenance.py`, `final_answer_gated_benchmark.py` |
| 8 | Probe artifacts overwritten | Timestamp-stamped output paths, `run_id`, input fingerprints, and a hard refusal to overwrite without `--overwrite`. Applied to `adjudicate_fact_candidates.py` and `promote_fact_anchors.py`. | both scripts |
| 9 | Confidence used as a gate | Probe artifacts now store `probability_of_choice` and `confidence_minus_choice_probability` separately, with `confidence_is_promotion_gate: false` and an explicit caveat in `meta`. Promotion rule recorded in the artifact: two-order consensus or deterministic source verification, never confidence. | `adjudicate_fact_candidates.py` |
| 10 | Only the 14-case pool ran end-to-end | Full **50-case** run: 150 answers, 132 generation calls, 0 errors, 0 fallbacks, 150/150 quality-eligible. | `final_answer_gated_benchmark_2026-09-23.json` |
| 11 | 36 cases had no correctness read | All 150 answers blind-adjudicated (50 Jev calls, 0 generation). | `final_answer_gated_arm_blind_2026-09-23.json` |
| 12 | Candidate miner defects | Math symbols normalized before tokenization (`>=`→`ge`, `⩾`→`ge`, …), two-character tokens kept, stopword list extended with attribution/corpus metadata, scoring extracted into testable `score_chunk`/`coverage`. 10 regression tests. Negative probes now scoped to their expected book. | `tests/test_fact_anchor_mining_unit.py` |
| 13 | 49 anchors with low statement coverage | Unchanged and now **reported rather than hidden**: every anchor's statement coverage is recorded, and low-coverage anchors are listed in the promotion artifact. These are authored paraphrases; chunk selection for them is source-verified, not lexical. | `low_statement_coverage_anchors` in the promotion artifact |
| 14 | Stale manifest fingerprints | Fingerprints are now computed at build time for the dataset, 14 index/lock/PDF files, and 11 pipeline scripts. The validator **fails** on a stale dataset fingerprint, a stale index fingerprint, or a changed pipeline script — verified by running it against the pre-fix manifest. | `build_fact_manifest.py`, `validate_fact_manifest.py` |
| 15 | Generator cannot reproduce the dataset | The generator accepts `KSTATE_BOOKS_V2_OUT`; both overlay steps accept `--dataset`; `verify_dataset_pipeline.py` replays generator → adjudications → promotion into a temp file and diffs field-by-field against the shipped dataset. **Full replay passes with 0 unexplained differences**; the only diffs are the 7 recorded overlay cases. | `dataset_pipeline_verification.json` |
| 16 | Historical metrics carry stale labels | `provenance.py` stamps every metric artifact with the dataset sha, a `label_set_sha256` over (id, category, answerability, required_facts), and the index fingerprint. Current label set: 50 cases, 44/6, sha `f101a7f7…`. | `provenance.py` |

## Root cause found for #1 (the one that mattered)

The gate could only produce a terminal `ABSTAIN` through a hand-tuned regex
list, `ABSENCE_PATTERNS` in `triage_router.py`, which fires on **3 of 13**
negative-probe facets. Everything else fell to `RETRY_LOCAL` = "retrieve more",
which for a fact that cannot exist in the corpus loops straight back into
generation. So 0% refusal was structural, not a wiring oversight.

`abstention_gate.py` replaces phrasing-matching on the required facts with a
fact-level absence test (12 patterns, case-level coverage asserted for all 6
probe cases, and asserted **not** to fire on any of the 110 answerable facts).
All 6 probes now refuse; 0 answerable cases do.

A second signal, `zero_coverage_after_corrective_retrieval`, was implemented and
then **demoted to report-only**: it fired on exactly one case, g083, whose anchors
are a retrieval miss rather than a missing fact, and it caught no probe that the
absence test did not already catch. Enforcing it would cost a 1/44 false refusal
for zero additional refusals.

## Numbers after remediation

Fact-level retrieval, 10-chunk budget, size-matched:

| Arm | R@1 | R@3 | R@5 | R@10 | MRR | all-facts-covered |
|---|---|---|---|---|---|---|
| baseline | 0.336 | 0.509 | 0.627 | 0.727 | 0.453 | 29/44 |
| prioritized | **0.382** | **0.691** | **0.764** | **0.846** | **0.546** | **33/44** |
| hybrid (pins base top-1) | 0.336 | 0.636 | 0.764 | 0.846 | 0.510 | 33/44 |

Full 50-case gated run + blind adjudication, `aicredits:openai/gpt-4o-mini`:

| Arm | answerable correct | answerable unsupported | probe refusal | probe unsupported |
|---|---|---|---|---|
| baseline | 0.746 | 0.438 | 1.00 | 0.043 |
| prioritized | 0.748 | **0.396** | 1.00 | 0.030 |
| corrective_prioritized | 0.733 | 0.397 | 1.00 | 0.028 |

Retrieval recall improved substantially; end-to-end correctness did not follow
(arms within 0.015 of each other). With a 10-chunk context and a small model the
extra evidence changes *what gets claimed* (fewer unsupported claims) more than
*whether the answer is right*.

## Remaining, and why

1. **Router integration** — the terminal refusal rule lives in
   `abstention_gate.py` and is used by the evaluation harness only. Porting it
   into `triage_router.py` changes the validated D-050 decision surface and stays
   owner-gated. Until then, production has no terminal refusal state.
2. **g083 and g059 are retrieval misses, not gate bugs.** g083's anchors
   (book2 3970/3971) are not retrieved by any arm and the blind judge scores its
   answers 0.08–0.09 correct with 0.81–0.86 unsupported. Fixing those two cases
   is retrieval work, not safety work.
3. **Context budget** — the 10-chunk budget is what made decomposition useless.
   Raising it recovers multi-anchor coverage (88/110 facts at ~14 chunks) but the
   full-50 run showed no answer-quality gain, so this is not worth paying for yet.
4. **g059 category label** — the case is now single-book but still bucketed as
   `cross_document` in the per-category recall tables. Cosmetic, but it means the
   cross_document bucket describes the question rather than the evidence.

## Verification

- `pytest` (excluding `test_api_keys.py`, `test_mistral_api.py`): **242 passed**
- `validate_fact_manifest.py --require-complete`: passed (0 pending, 140 anchors)
- `chunk_continuity_audit.py`: passed (0 missing, 0 split risk)
- `verify_dataset_pipeline.py` (full generator replay): passed, 0 unexplained diffs
- Full gated benchmark: 150/150 quality-eligible, 0 errors, 0 fallbacks
- Blind adjudication: 50/50 Jev calls succeeded
