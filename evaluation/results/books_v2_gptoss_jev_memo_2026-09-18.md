# GPT-OSS claim pipeline vs Jev on books_v2 real retrieval — Decision Memo

**Date**: 2026-09-18
**Scope**: 43 answerable `books_v2` cases (the 7 unanswerable records are excluded
by design), real top-10 hybrid-RRF retrieval from the production 6,721-chunk
pymupdf_md index, cache off, no production changes
(`graph.py`/`models.py`/`model_router.py` untouched).
**Arms**: GPT-OSS claim pipeline (`claim_evaluator.evaluate_claims` @
`groq:openai/gpt-oss-120b`, D-042) and Jev claim-level (P1 unanimity) + holistic
(TypeSafe direct `jev-latest` → `jev-1.13.0`, D-043).
**Related**: `books_v2_gptoss_jev_benchmark_2026-09-18.md` (all tables), raw
`books_claim_benchmark_gptoss_jev_2026-09-18.json`, design docs from D-042/D-043.

Layers in every answer: **Measured** / **Observed** / **Limitations** /
**Recommendation**.

---

## Q1. Does the GPT-OSS claim pipeline meet the D-042 noisy-retrieval bar?

- **Measured**
  - Expected CORRECT on all 43 (books_v2 labels). GPT-OSS certifies quote-verified
    SUPPORTED on **17/43 (39.5%)** — target was ≥40/43. **Gate NOT met.**
  - Per-claim: SUPPORTED 63 / PARTIAL 29 / MISSING 16 (of 108). 30 PARTIALs are
    *only* the quote-containment downgrade ("quoted evidence not verified in
    cited chunk"), not semantic rejection.
  - By category: direct_retrieval 11/16, conceptual_synthesis 2/8,
    retrieval_discrimination 4/8, **multi_hop 0/6, cross_document 0/5**.
- **Observed**: the verbatim-quote guard is systematically unsatisfiable on real
  noisy retrieval the moment facts span chunks, require synthesis, or are phrased
  in dataset language (not book verbatim). GPT-OSS certifies ZERO multi_hop and
  cross_document cases not because evidence is absent but because no single chunk
  contains a verbatim quote of each claim.
- **Limitations**: D-042 was validated only on 26 synthetic single-claim cases,
  which is exactly the regime where a verbatim quote exists; the design docs
  flagged this risk ("test the quote guard on noisy real retrieval before any
  cutover").
- **Recommendation**: **Do NOT cut over DOC_GRADING to the quote-containment
  claim pipeline on this evidence path.** Keep `claim_evaluator` usable as an
  audit-only arm; treat the 17/43 as the honest ceiling of a verbatim guard on
  real retrieval.

## Q2. Is Jev conservative on real retrieval (tripwire usefulness)?

- **Measured**
  - Jev P1: CORRECT 34/43 (79%), AMBIGUOUS 5, UNSUPPORTED 4, INCORRECT 0.
  - Jev holistic: CORRECT 35/43, AMBIGUOUS 8.
  - Per-claim: SUPPORTED 93 / PARTIAL 3 / MISSING 12 — the mirror image of
    GPT-OSS (63/29/16). Jev certifies the 28-claim quote-guard-downgrade block.
  - noul separation is clean: supported mean 0.825 (max 0.99), contradicted mean
    0.065 (max 0.23). No CONTRADICTED claim anywhere (0/108).
- **Observed**: on real multi-claim retrieval Jev is **permissive, not
  conservative** — opposite of its D-043 behavior (61.5% UNSUPPORTED on synthetic
  single claims). Its 4 UNSUPPORTED P1 cases: 3 are gold-absent (g060, g063,
  g076), 1 gold-present (g071, an actual paraphrase miss). Jev refuses only when
  a real claim is missing, and almost always when gold is out of context.
- **Limitations**: 43 cases is a modest sample; the D-043 "conservatism" was
  measured against non-verbatim-entailed synthetic claims, not this evidence, so
  the two runs answer different questions.
- **Recommendation**: Jev's conservative UNSUPPORTED lean does **not** transfer
  to this real-retrieval path — it is not a brake. Its noul probabilities
  (not verdicts) remain the useful signal: clean supported-vs-contradicted
  separation, 0 CONTRADICTED flags, refusal concentrated on gold-absent cases.

## Q3. Which arm is the safer router on this evidence?

- **Measured** (all 43 expect CORRECT; FALSE-CORRECT = CORRECT while gold chunk
  absent from top-10 — a proxy, since all labels are truthy):
  - GPT-OSS: 2 (g004, g070). Jev P1: 6 (g004, g006, g058, g059, g065, g070).
  - Verdict-level CORRECT agreement: 26/43; per-claim SUPPORTED-vs-not
    agreement: 74/108 (68.5%).
  - No arm produced INCORRECT; nobody faked a refusal on correct-relevant
    evidence except g071 (Jev P1, gold present, UNSUPPORTED).
- **Observed**: "CORRECT while gold absent" is a *retrieval* artifact, not
  hallucination: g004 is unmatched-gold by construction, and g006/g070 are rank
  misses where the claim is supported by other top-10 chunks. Neither arm
  hallucinated: every CORRECT rides supported top-10 evidence or a real
  gold-present chunk. GPT-OSS's guard errs by refusing more, Jev's by certifying
  more; neither errs by fabricating.
- **Limitations**: F.C.-by-gold-absence is a proxy; the label for all 43 is
  CORRECT so cross-arm FALSE-CORRECT has no ground-truth INCORRECT to compare.
- **Recommendation**: the two arms are complements, since they fail orthogonally
  (quote guard refuses paraphrase + multi-hop; Jev certifies those). A practical
  conflict policy: **Jev per-claim MISSING + holistic AMBIGUOUS both → degrades;
  Jev SUPPORTED alongside GPT-OSS PARTIAL-on-quote → accept GPT-OSS's claim but
  drop the quote requirement outside the 26-case synthetic set.**

## Q4. Multi-hop / cross-document verdicts

- **Measured**:
  - multi_hop (n=6): GPT-OSS CORRECT 0/6, Jev P1 1/6, Jev holistic 3/6, gold in
    top-10 4/6.
  - cross_document (n=5): GPT-OSS CORRECT 0/5, Jev P1 3/5, Jev holistic 3/5,
    gold in top-10 1/5.
- **Observed**: neither arm is dependable across hops/sources; Jev's holistic
  question does better than its per-claim unanimity (multi_hop 3 vs 1) because the
  holistic lens weighs combined evidence, which claim-per-chunk checks scatter.
  GPT-OSS is decisively broken here (0/11) by quote containment.
- **Recommendation**: do not trust any single-arm verdict for multi-hop or
  cross-document; these need the full CRAG merge + answer-level judging, not a
  chunk-only grader. If claim-level is ever used here, only Jev (or a
  paraphrase-tolerant check) should see these categories.

## Q5. Cost / latency on the 43-case real-run

- **Measured**: GPT-OSS 43 calls, avg 1703ms real model time (total 73.2s;
  wall-clock dominated by 45s Groq TPM pacing — free tier 8000 tokens/min vs
  ~5500 tokens/call means ~1.4 calls/min sustainable). Jev claim avg 1135ms,
  holistic avg 407ms. Jev est. cost $0.00634 (claim) + $0.00461 (holistic) — all
  43 cases, sub-cent.
- **Observed**: Groq `gpt-oss-120b` free tier throttles hard on 10-chunk prompts:
  un-paced runs park at a rolling TPM deficit and return 401 `expired_api_key`
  (treated as non-transient by the router → false fail-closed AMBIGUOUS). A
  standalone probe of all three keys + both models passes, so this is a quota
  artifact, not a key bug. Only a paced rerun (--pace 45) produced correct data.
- **Recommendation**: any future Groq-heavy claim evaluation must pace ≥45s/call
  (or shrink chunk count/`max_tokens`) and must verify `zero "verifier error"`
  per-claim reasons before reading verdicts. Documented in
  `books_v2_gptoss_jev_benchmark_2026-09-18.md`.

## Q6. Final recommendation + owner-gated next steps

- **Measured bottom line**: the D-042 quote-containment gate **fails on real
  noisy retrieval** (17/43 ≪ 40/43); Jev is **not** a conservative tripwire on
  this path (34/43 CORRECT, certification happens on 93/108 claims) but its nouls
  are well-separated with **0 CONTRADICTED** and refusals concentrated on
  gold-absent cases.
- **Observed root cause**: both prior benchmarks (D-042 65.4% best, D-043 61.5%
  P1) were run on 26 synthetic single-claim cases whose premises are verbatim in
  one chunk — that regime is *exactly* where a quote guard works and Jev looks
  UNSUPPORTED-happy. Real retrieval breaks the premise for GPT-OSS and removes
  the reason Jev used to clamp down.
- **Recommendation**:
  1. **Do not cut over** the quote-containment claim pipeline as production
     DOC_GRADING; keep current grading, and treat `claim_evaluator` as an
     audit-only/complementary arm for now.
  2. **One owner-gated experiment**: relax the quote-containment guard to a
     paraphrase-tolerant check (Jev noul `supported` ≥ 0.5 *or* chunk lexical
     overlap) and re-run just the multi_hop/cross_document 11 cases to see
     whether GPT-OSS jumps off 0 — this isolates guard vs model contribution.
  3. **If** a Jev signal is desired in production, use per-claim nouls as an
     escalation gate (any claim `supported < 0.3` → force AMBIGUOUS), not Jev
     verdicts.
  4. Keep retrieval ahead of graders: gold in top-10 only 32/43 (74.4%);
   cross_document gold 1/5. Retrieval quality, not grader choice, is the binding
     constraint on these categories.
- **Status**: EVALUATION COMPLETE — NO production change. Decision on the
  paraphrase-tolerant follow-up experiment is owner-gated.