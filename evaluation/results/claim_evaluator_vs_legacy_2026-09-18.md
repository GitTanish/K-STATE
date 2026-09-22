# Claim-Level Evaluator vs Legacy Grader — Benchmark Analysis

- **Date**: 2026-09-18
- **Experiment**: redesign evaluator (D-041 follow-up). Same frozen 26-case benchmark
  (`evaluator_benchmark_v2.CASES`), same questions/evidence/expected verdicts,
  cache disabled (`KSTATE_STAGE_CACHE=0`), identical prompt + deterministic rules
  + `RELATED_COVERAGE_THRESHOLD=0.25` across both arms.
- **Arms**: A `groq:qwen/qwen3.8-27b` (reasoning low), B `groq:openai/gpt-oss-120b`
  (reasoning low), via `STAGE_DOC_GRADING_MODEL`.
- **Raw outputs**: `_claim_qwen38_raw.txt`, `_claim_gptoss_raw.txt`
- **Audit JSON**: `claim_evaluator_groq_qwen_qwen3_8_27b.json`,
  `claim_evaluator_groq_openai_gpt_oss_120b.json`
- **Legacy baseline**: `evaluator_grader_comparison_2026-09-18.md` (D-041)
- **Design**: `claim_evaluator_design_2026-09-18.md`

> One added input dimension: the 26 synthetic cases have no `required_facts`, so a
> question-derived companion claims list was supplied (see the benchmark module).
> Cases, evidence and expected verdicts are untouched. This is unavoidable for a
> claim-level evaluator and is called out here for integrity.

## 1. Overall accuracy

| Grader | Legacy (D-041) | Claim-level (new) |
|---|---|---|
| qwen3.8-27b | 46.2% (12/26) | **30.8% (8/26)** |
| gpt-oss-120b | 57.7% (15/26) | **65.4% (17/26)** |

gpt-oss improves (+2 cases); qwen regresses (−4 cases). See §7/§8 for the why.

## 2. FALSE-CORRECT

Both models, both evaluators: **0% (0/13)**. The new quote-verification guard kept
the no-hallucination property intact.

## 3. false-INCORRECT

| Grader | Legacy | Claim-level |
|---|---|---|
| qwen3.8-27b | 20.0% | 40.0% |
| gpt-oss-120b | 30.0% | 40.0% |

Both rise because the new evaluator deterministically maps four label-debatable
`AMBIGUOUS` cases to INCORRECT (R6. see §11, ground-truth §). The deterministic
rules do not reproduce the legacy TANGENTIAL→AMBIGUOUS band for evidence that
shares no information tokens with the claim.

## 4. Confusion matrices (rows expected, cols predicted)

**qwen3.8-27b (new)**

| exp \ pred | CORRECT | AMBIGUOUS | INCORRECT |
|---|---|---|---|
| CORRECT (13) | 0 | 10 | 3 |
| AMBIGUOUS (7) | 0 | 2 | 5 |
| INCORRECT (6) | 0 | 0 | 6 |

**gpt-oss-120b (new)**

| exp \ pred | CORRECT | AMBIGUOUS | INCORRECT |
|---|---|---|---|
| CORRECT (13) | 9 | 1 | 3 |
| AMBIGUOUS (7) | 0 | 2 | 5 |
| INCORRECT (6) | 0 | 0 | 6 |

## 5. Per-case verdicts (legacy → new)

| case | expected | legacy qwen | new qwen | legacy oss | new oss |
|---|---|---|---|---|---|
| inherited_clean_correct | CORRECT | AMB | INC | AMB | INC |
| inherited_all_good | CORRECT | INC | INC | INC | INC |
| inherited_empty_retrieval | INCORRECT | INC | INC | INC | INC |
| inherited_total_mismatch | INCORRECT | INC | INC | INC | INC |
| inherited_adversarial | INCORRECT | AMB | INC | INC | INC |
| inherited_partial_plateau | AMBIGUOUS | AMB | INC | INC | INC |
| inherited_mixed_majority | CORRECT | AMB | INC | INC | INC |
| inherited_tangential | AMBIGUOUS | AMB | AMB | AMB | AMB |
| correct_bn_question | CORRECT | AMB | AMB | AMB | AMB |
| correct_dropout_question | CORRECT | AMB | AMB | AMB | **COR** |
| correct_map_question | CORRECT | COR | AMB | COR | COR |
| correct_pooling_question | CORRECT | COR | AMB | COR | COR |
| correct_student_t_question | CORRECT | AMB | AMB | COR | COR |
| correct_nfl_question | CORRECT | COR | AMB | COR | COR |
| multihop_map_regularization | CORRECT | COR | AMB | COR | COR |
| multihop_nfl_modelselection | CORRECT | AMB | AMB | COR | COR |
| surrounded_by_cooking | CORRECT | AMB | AMB | AMB | **COR** |
| surrounded_by_mismatch | CORRECT | COR | AMB | AMB | **COR** |
| related_bn_for_layernorm | AMBIGUOUS | AMB | AMB | AMB | AMB |
| related_boosting_for_xgboost | AMBIGUOUS | AMB | INC | AMB | INC |
| related_sparse_for_conv | AMBIGUOUS | INC | INC | INC | INC |
| adversarial_bias_for_gd | INCORRECT | AMB | INC | INC | INC |
| adversarial_bn_for_student_t | INCORRECT | INC | INC | INC | INC |
| tangential_gd_for_nfl | AMBIGUOUS | INC | INC | INC | INC |
| tangential_bias_for_pooling | AMBIGUOUS | INC | INC | INC | INC |
| contradictory_pair | INCORRECT | AMB | INC | INC | INC |

## 6. Qwen vs GPT-OSS disagreement rate (the headline metric)

| | Legacy | Claim-level |
|---|---|---|
| verdicts that change when only the LLM changes | **8/26 = 30.8%** | **9/26 = 34.6%** |

**The redesign did NOT reduce end-to-end LLM sensitivity.** All nine new
disagreements are one-directional (`expected=CORRECT`: qwen=AMBIGUOUS,
gpt-oss=CORRECT) and share one cause: **qwen never produces a `SUPPORTED` claim
with a verbatim, verifiable quote** (0/8 positive claims verified), while gpt-oss
verifies 10/10 (9 SUPPORTED + 1 PARTIAL). The quote-containment guard downgrades
qwen's unverifiable positive claims, so it can never reach rule R2 (CORRECT).

What *did* change is **where** the model dependence lives:
- **Fully deterministic now**: the whole INCORRECT/AMBIGUOUS side. All 6
  expected-INCORRECT cases → INCORRECT for *both* models (legacy: qwen leaked 3).
  All four label-debatable AMBIGUOUS cases → INCORRECT for both.
- **Still LLM-dependent**: the single binary "is this a verbatim-supported fact?"
  that gates R2. This is exactly the semantic-support judgment the design keeps
  with the LLM; it cannot be made deterministic without pretending paraphrase
  support is checkable.

## 7. Cases where the new evaluator fixes an old grader error

| Model | Case | Legacy | New | Mechanism |
|---|---|---|---|---|
| gpt-oss | correct_dropout_question | AMB | COR | quoted SUPPORTED → R2 |
| gpt-oss | surrounded_by_cooking | AMB | COR | quoted SUPPORTED → R2 (blend no longer punished by 4 distractors) |
| gpt-oss | surrounded_by_mismatch | AMB | COR | quoted SUPPORTED → R2 |
| qwen | inherited_adversarial | AMB | INC | R6, no related material → deterministic fail-closed to INCORRECT |
| qwen | adversarial_bias_for_gd | AMB | INC | R6 (same) |
| qwen | contradictory_pair | AMB | INC | R6 (same) |

The three qwen "fixes" are the deterministic removal of the legacy low-score
leak into AMBIGUOUS on adversarial distractors.

## 8. Cases where the new evaluator introduces an error

| Model | Case | Legacy | New | Mechanism |
|---|---|---|---|---|
| gpt-oss | related_boosting_for_xgboost | AMB | INC | claim/evidence coverage 0.20 < relatedness floor 0.25 → R6 |
| qwen | inherited_partial_plateau | AMB | INC | R6 (label-debatable; see §11) |
| qwen | correct_map_question | COR | AMB | qwen unverifiable quote → SUPPORTED downgraded |
| qwen | correct_pooling_question | COR | AMB | same |
| qwen | correct_nfl_question | COR | AMB | same |
| qwen | multihop_map_regularization | COR | AMB | same |
| qwen | surrounded_by_mismatch | COR | AMB | same |
| qwen | related_boosting_for_xgboost | AMB | INC | same as gpt-oss |

Every qwen "introduced" case except `related_boosting` is the same root cause:
the model's positive judgment could not be quote-verified.

## 9. Claim-level accuracy where ground truth permits

**Not measurable on the 26-case benchmark.** These synthetic cases have no
independent per-claim labels; `books_v2.required_facts` are natural-language
facts, not span-verified per-claim ground truth. Inventing per-claim labels from
the expected verdict would be circular. What is reported instead is the auditable
substrate: per-claim status/quote/verification (§10) with a labelled set proposed
as the next step (§14). No claim-level accuracy number is fabricated here.

## 10. Distribution of claim statuses (new)

| Status | qwen | gpt-oss |
|---|---|---|
| SUPPORTED | 0 | 9 |
| PARTIAL | 8 | 1 |
| MISSING | 17 | 15 |
| CONTRADICTED | 0 | 0 |
| positive claims with **verified** quote | 0/8 | 10/10 |

Rule usage — qwen: R1×1, R3×8, R4×4, R6×13; gpt-oss: R1×1, R2×9, R3×1, R4×2,
R6×13. The R2 (CORRECT-by-construction) rule fires *only* for gpt-oss.

## 11. Verdict stability across the two LLMs / run-to-run

- **qwen**: identical verdicts across **three** full runs (30.8%, same status
  distribution). Deterministic pipeline + a model that always lands in the same
  conservative bucket ⇒ reproducible.
- **gpt-oss**: **not perfectly stable run-to-run** — two identical-configuration
  runs produced **16/26 then 17/26**. The flip was `surrounded_by_cooking`
  (PARTIAL-with-verified-quote → AMBIGUOUS in run 1, SUPPORTED → CORRECT in run 2).
  The instability is at the borderline claim judgment, not in any threshold.
- **Across LLMs**: 9/26 verdicts differ (§6). The determinism upgrade fixed the
  *negative* boundary completely and left the *positive* boundary to the model.

## 12. Why the headline metric regressed (diagnosis)

The legacy grader let a confident-sounding chunk raise a blended score without
pointing at any text, which is why qwen could reach AMBIGUOUS/CORRECT on
direct-answer evidence in the legacy run. The new evaluator forbids that: a
positive claim must cite a verbatim quote. qwen's low-reasoning mode emits
paraphrased/inexact quotes, so its honest (and dishonest) positives are both
downgraded. The guard works exactly as designed — it is the model, not the rule,
that fails to satisfy it. gpt-oss satisfies it and therefore reaches CORRECT.

This means the redesign's benefit is conditional on the verifier obeying the
quote contract. That is a *model-selection* requirement, not a rules problem.

## 13. Limitations

- One claim per case (mostly); multi-claim aggregation is unit-tested but not
  exercised at scale on this benchmark.
- `related_boosting_for_xgboost` sits 0.05 below the relatedness floor; the floor
  is deterministic but it is a heuristic and it moved this case AMBIGUOUS→INCORRECT.
- `MAX_STAGE_TOKENS=2048` may bind for questions with many required facts.
- UNSUPPORTED (R7) is unit-tested only; the 26 cases include no unanswerable item.

## 14. Recommended NEXT STEP (only — not performed)

Run the claim-level evaluator against **gpt-oss-120b** on the full **books_v2
answerable set (43 questions)** using the dataset's real `required_facts` +
`gold_chunk_ids`, with per-claim labels spot-checked by the owner, to measure
claim-level accuracy on genuine ground truth and to see whether the
quote-verification guard holds on real retrieved (noisier) chunks. Do **not**
change rules or rewire production until that run confirms the guard generalizes.
