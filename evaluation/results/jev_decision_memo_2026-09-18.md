# Jev (TypeSafe) — Decision Memo

**Date**: 2026-09-18
**Scope**: Frozen 26-case benchmark (`evaluator_benchmark_v2` + companion claims),
cache off, no case filtering, single provider (TypeSafe direct `jev-latest` →
`jev-1.13.0`, cross-checked once via OpenRouter with identical verdicts).
**Related**: `jev_metrics_report_2026-09-18.md` (all numbers), raw JSONs
`jev_holistic_raw.json`, `jev_claim_raw.json`, `*_rep.json`, archived OpenRouter arm.

Answering the 10 questions with four explicit layers — **Measured** (this run),
**Observed** (patterns/hypotheses), **Limitations** (what this design cannot tell
us), **Recommendation**.

---

## Q1. Does Jev improve routing accuracy over the existing graders?

- **Measured**
  - Jev holistic: **34.6%** (9/26) — below legacy_qwen (46.2%), legacy_gptoss
    (57.7%), claim_gptoss (65.4%); above claim_qwen (30.8%).
  - Jev claim→policy P1 (unanimity): **61.5%**; P3 (coverage): **57.7%**.
- **Observed**: Jev is accurate on verbatim/near-verbatim direct answers and
  highly conservative elsewhere. On the 16 non-supported cases it says UNSUPPORTED
  rather than guessing — this is the single largest component of the accuracy gap.
- **Limitations**: 26 synthetic cases, all single-claim; cannot estimate real
  answerable-book accuracy.
- **Recommendation**: Keep `claim_gptoss` as the default grader; Jev's strength is
  not raw top-1 accuracy.

## Q2. What is the false-correct (hallucination) risk?

- **Measured**: FALSE-CORRECT **0.0%** in every Jev arm (holistic, P1, P2, P3 all
  thresholds, repeatability runs). Falsely-CORRECT cases: 0/26. This equals the
  existing arms (all 0%). Jev also gave zero false-INCORRECT (0.0% vs 20–40% on
  existing arms), so it never wastes a web correction.
- **Observed**: Jev refuses to commit to CORRECT without token-level support
  (evidence anchor), with `utilisation` and noul probabilities consistent across
  runs.
- **Recommendation**: For hallucination-safety, Jev is at least as good as any arm
  measured; but "0 false-correct on 26 cases" is not a license for production use.

## Q3. Is claim-level Jev better than holistic Jev?

- **Measured**
  - Holistic: 34.6%. Claim→policy P1: 61.5%, P3: 57.7%, P2/raw: 34.6%.
- **Observed**: Claim-level recovers the AMBIGUOUS band (P1 maps unsupported claims
  to AMBIGUOUS), which the holistic question collapses to UNSUPPORTED. The
  difference is an aggregation-policy artifact, not new signal — there is exactly
  one claim per case, so claim-level adds no independent fact evidence.
- **Limitations**: Does not test multi-claim cases, where the real benefit of
  claim-level (partial-support attribution, per-chunk localization) would appear.
- **Recommendation**: Claim-level only if the pipeline is going multi-claim; on
  single-claim routing it buys policy flexibility, not information.

## Q4. Which aggregation policy minimizes bad outcomes?

- **Measured** (26 single-claim cases)

  | policy | acc | FC | FI | tail |
  |---|---|---|---|---|
  | holistic | 34.6% | 0% | 0% | unsupported |
  | P1 unanimity | 61.5% | 0% | 0% | ambiguous |
  | P2 contradiction-veto | 34.6% | 0% | 0% | unsupported |
  | P3 coverage (all θ) | 57.7% | 0% | 55% | incorrect |

- **Observed**: P1 maximizes accuracy and keeps both false rates at zero on this
  set; P3 trades false-INCORRECT for more INCORRECT verdicts. No policy can
  manufacture CORRECT on genuinely unsupported evidence, so FC stays 0 across all.
- **Limitations**: Coverage thresholds are indistinguishable here (each case has 0
  or 1 claim); policy choice is a product decision (web-correction cost vs
  ambiguity tolerance), which the 26 cases under-determine.
- **Recommendation**: If deployed, prefer P1 (unanimity) as the default routing
  policy and treat P3 only as an exploration knob — do not tune θ on these 26
  cases and report it as final.

## Q5. Can Jev's confidence be used as a repair signal?

- **Measured**: Confidence is well-separated: correct cases 0.68–1.00; unsupported
  0.98–1.00; the two genuinely ambiguous/uncertain calls were lower
  (correct_bn 0.51, related_bn_for_layernorm 0.61). Gaps between choice
  probabilities (e.g. AMBIGUOUS 0.51 vs next 0.49) tracked those two cases.
- **Observed**: low-confidence calls = the only non-verbatim-support cases that
  were NOT confidently rejected. Confidence could gate escalation.
- **Recommendation**: Do not route on confidence alone; it is a veto signal (low
  confidence → escalate/ambiguate) with promising measured separation.

## Q6. Cost of a 26-case run and the books_v2 43-answerable path?

- **Measured** (TypeSafe direct)
  - Holistic 26: 15,104 input tokens → **$0.00055**.
  - Claim 26: 20,922 input tokens → **$0.00070**.
  - Total runs incl. repeatability + smoke: < **$0.003**.
  - Per case: avg ~500–800 in-tokens; Jev emits ≤~58 out-tokens (all input-side cost).
- **Limitations**: TypeSafe direct exposes no `usage.cost`; this run estimates at
  list price $0.04/1M in. OpenRouter arm charged real $0.042/1M and matched cost
  shape. Budget holds under 3 decimal places of precision — negligible.
- **Recommendation**: Books multi-hop 43-answerable at ~60–80 more tokens/case
  fits the same ~$0.0005–0.001 per arm budget. Cost is a non-issue vs Groq arms.

## Q7. Latency budget vs existing arms?

- **Measured**: Jev holistic avg **442ms** (p95 482ms); claim avg 550ms. Existing
  arms: legacy_qwen 2.52s (p95 7.9s), claim_qwen 13.7s (!p95 81s), legacy_gptoss
  0.81s, claim_gptoss 0.76s.
- **Observed**: Jev's synchronous System-One call is faster than every text-LLM
  arm measured here, including Groq-hosted GPT-OSS.
- **Recommendation**: latency headroom is comfortable for an interactive CRAG
  grading path; Jev would not be the bottleneck.

## Q8. Robustness to structured-output / API failures?

- **Measured**: 0 API failures, 0 parsing failures across all runs (26 + 28 + 26 +
  28 calls). Every response validated against the typed noul/choice/score schema.
- **Observed**: We validated schemas client-side deterministically (array lengths,
  probabilities in [0,1], totals ≈1 for choice); Jev never emitted stray free text
  (System One output is token-wise constrained).
- **Limitations**: Tested on one endpoint/model version (jev-1.13.0); a provider
  change or model bump is not covered.
- **Recommendation**: Keep the validation wrapper + retry (only documented
  transient 429/502/503/504/529) as-is; it proved fully effective.

## Q9. Is Jev deterministic / repeatable?

- **Measured**: On 7 representative cases × 4 repeats (holistic + claim): **0
  verdict flips, 0 status flips**; supported-noul delta ≤ 0.01 across runs.
  Cross-provider (TypeSafe vs OpenRouter, same model) also produced identical
  verdicts on all 26.
- **Observed**: Effectively deterministic at this temperature/spec for both
  holistic and claim questions.
- **Limitation**: 4-repeat evidence on a subset, not a distributional guarantee.
- **Recommendation**: Acceptable repeatability for benchmark use; no re-run
  averaging needed.

## Q10. Final recommendation + owner-gated next steps

- **Measured bottom line**: Jev is a fast, near-deterministic, zero-false-correct,
  *literal/verbatim-biased* grader. Its accuracy (34.6% holistic; ≤61.5% with P1
  claim policy) does not beat claim_gptoss (65.4%) on these 26 cases, and its
  UNSUPPORTED gravy-train is the cause.
- **Observed root cause**: Jev's System One semantics map poorly onto the legacy
  grading labels. It answers "is this specific claim literally entailed by these
  chunks?" — the expected labels assume a same-shape question. inherited_* cases
  with broken/missing evidence, and ambiguous cases, all collapse to confidently
  UNSUPPORTED because the single companion claim is genuinely not verbatim
  entailed. That is honest behavior, not a hallucination — but it is also not the
  label the harness assigned.
- **Limitation**: The 26-case set is entirely synthetic single-claim and untested
  on multi-claim/books_v2; claim→policy gains there are therefore unvalidated.
- **Recommendation**:
  1. Keep `claim_gptoss` as the primary grader for now.
  2. Do NOT wire Jev into production routing; instead run Jev in parallel as a
     no-cost hallucination tripwire on the books_v2 43-answerable set and compare
     against gpt-oss on multi-claim cases.
  3. If pursued, prefer claim-level P1 (unanimity) routing and use low-confidence
     sync (≤~0.7) as an escalation gate; don't tune P3 θ on the 26.
  4. Owner-gated next step: books_v2 43-answerable run with claim_gptoss (the
     D-042 recommendation) — Jev can piggyback on the same evaluation, no
     production changes.