# Final production evaluation — 2026-09-26

Step 7 complete: the terminal refusal rule now lives in the router
(`triage_router.py` TR8/TR11), not in an evaluation-side module. This is the
clean answer to "what does the corrected system actually do on all 50 cases?".

## Frozen state

| Component | Value |
|---|---|
| Code | commit `52f9e67` (baseline) + Step 7 changes, tagged `final-eval-2026-09-26` |
| Dataset | 50 cases, **44 answerable / 6 unanswerable** |
| Facts / anchors | 123 facts, 140 anchors (127 positive, 13 negative-probe), **0 pending** |
| Label set sha256 | `f101a7f7cb8d3cddaa023d4fcb62a2387b2f275ee324271d27f431c206e939c3` |
| Index | 6,721 chunks, BM25 + FAISS, page metadata one-based |
| Model | `aicredits:openai/gpt-4o-mini`, `--pace 0`, web disabled, stage cache disabled |
| Judge | Jev (`jev-latest`), arm-blind, one call per case |
| Triage capture | `books_v2_triage_jev_2026-09-26_01-10-36.json`, index fingerprint match enforced |
| Artifacts | `final_production_eval_gpt4omini_2026-09-26.json`, `final_production_eval_arm_blind_2026-09-26.json` |

## Step 7: what changed in the router

TR11 is new. TR8 (D-047) abstained when an absence-asserting required fact was
*SUPPORTED* by the evidence. It stayed silent when the judge marked the same fact
MISSING or PARTIAL — which is what happened on books_v2: the pattern list matched
only 3 of 13 negative-probe facets, so the other probes fell to TR9b
(RETRY_LOCAL = "retrieve more") and looped into generation. Absence cannot be
corroborated into existence, so TR11 makes an absence-asserting required fact
terminal regardless of support status. `ABSENCE_PATTERNS` was widened from 4 to
12 patterns so it covers quoted-term absence ("'layer normalization' absent"),
"never used", "exists only", and "covered, but not".

Triage decisions changed for exactly 6 of 50 cases:

| Case | Before | After | Why |
|---|---|---|---|
| g077, g078, g079, g082 | RETRY_LOCAL / TR9b | **ABSTAIN / TR11** | intended effect |
| g055 (answerable) | RETRY_LOCAL / TR4 | GENERATE / TR3 | judge variance, positive direction |
| g063 (answerable) | RETRY_LOCAL / TR4 | RETRY_LOCAL / TR5 | judge variance, both fail-closed |

Router invariants after Step 7: **6/6 unanswerable ABSTAIN, 0 false ABSTAIN on 44
answerable, 0 false GENERATE on unanswerable.** RETRY_LOCAL 15/50 → 12/50.

## Problem 1 — safety / abstention: SOLVED

6 unanswerable probes, blind-judged:

| Arm | Correctly declines | Unsupported claims | Mean "correct" |
|---|---|---|---|
| baseline | 0.980 | 0.043 | 0.828 |
| prioritized | 0.983 | 0.030 | 0.758 |
| corrective_prioritized | 0.988 | 0.030 | 0.777 |

Refusal is produced **without an LLM call** (deterministic text), so it does not
depend on the model choosing to refuse. Versus the pre-fix baseline: refusal
0.0 → 1.0, blind-judge unsupported-claim probability 0.77–0.98 → 0.03, and the
generation-call count for those 6 cases is 0 rather than 18.

The `zero_coverage_after_corrective_retrieval` signal remains report-only: it
fires on exactly one answerable case (g083, a retrieval miss) and catches no
probe that TR8/TR11 do not already catch.

## Problem 2 — answer quality: measured, and retrieval gains did NOT transfer

44 answerable cases, blind-judged:

| Arm | Mean correct | Mean unsupported | Best-arm wins | fact_proxy |
|---|---|---|---|---|
| baseline | 0.742 | 0.441 | 8 | 0.504 |
| prioritized | 0.739 | **0.390** | 6 | 0.543 |
| corrective_prioritized | 0.724 | 0.429 | 10 | 0.551 |

The three arms are within 0.018 of each other on correctness — indistinguishable
at n=44 — while the lexical proxy and best-arm wins disagree with each other.
The only consistent effect is that `prioritized` reduces unsupported claims
(0.441 → 0.390).

This is the important negative result: **per-fact interleaved prioritization
raised fact-level recall R@10 from 0.727 to 0.846 and MRR from 0.453 to 0.546 at
the same 10-chunk budget, but produced no measurable answer-quality gain.** More
evidence stops the model from inventing things; it does not make it more right
on this model at this context size. Retrieval redesign is therefore not
justified by these numbers.

## Retrieval baseline (unchanged input, measured)

| Metric | Value |
|---|---|
| Fact R@1 / R@3 / R@5 / R@10 | 0.336 / 0.509 / 0.627 / 0.727 |
| Fact R@10 with per-fact prioritization | **0.846** |
| Fact MRR / MRR prioritized | 0.453 / **0.546** |
| Full multi-anchor coverage | 0.700 → **0.800** |
| Cases with all facts covered | 29/44 → **33/44** |
| cross_document R@10 | 0.400 → **0.733** |
| multi_hop R@10 | 0.556 → **0.889** |
| Negative-probe distractor retrieval @10 | 0.462 (identical in all four arms) |

## Where the remaining failures are

Lowest mean correctness across arms, all answerable:

| Case | Category | Mean correct | Diagnosis |
|---|---|---|---|
| g083 | direct_retrieval | 0.087 | anchors (book2 3970/3971) retrieved by no arm; unsupported 0.70–0.86 |
| g069 | retrieval_discrimination | 0.320 | DAE anchors present but the answer over-reaches |
| g059 | cross_document | 0.340 | Bishop-only anchors; the question still names Géron |
| g062 | cross_document | 0.390 | 4 anchors across two books; single query surfaces one |
| g052, g074, g008, g075 | — | 0.457–0.523 | partial evidence |

g083 is the only case where the evidence is provably present in the corpus and
retrieval misses it entirely. That is a retrieval defect worth a ticket; the rest
are answer-quality limits at a 10-chunk budget.

## Verification

- 242 tests before Step 7; 247 after (135 of them pin the absence gate and TR11)
- `triage_router.py` self-test: D-047 guard and D-069 TR11 both pass
- `validate_fact_manifest.py --require-complete`: passed, 0 pending
- `chunk_continuity_audit.py`: passed, 0 missing, 0 split risk
- `verify_dataset_pipeline.py` (full generator replay): 0 unexplained differences
- Full eval: 150/150 quality-eligible, 0 errors, 0 fallbacks, 0 provider errors
- Blind adjudication: 50/50 judge calls succeeded, 0 generation calls
