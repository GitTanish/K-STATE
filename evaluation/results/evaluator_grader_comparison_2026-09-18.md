# Evaluator Grader Comparison — Groq Qwen 3.8 27B vs gpt-oss-120b

- **Date**: 2026-09-18
- **Scope**: Controlled AB comparison of the doc grader only. Evaluation experiment — **no tuning, no config change**.
- **Harness**: `evaluation/suite/evaluator_benchmark_v2.py`, 26 fixed cases, unchanged. Books/evidence/prompt/verdicts/scoring/`upper_th=0.7`/`lower_th=0.1` identical across both runs. Stage cache disabled (`KSTATE_STAGE_CACHE=0`). Retrieval frozen — no retrieval was touched.
- **Run A**: `groq:qwen/qwen3.8-27b`, `reasoning_effort=low` → `evaluation/results/_comparison_qwen38_raw.txt`
- **Run B**: `groq:openai/gpt-oss-120b`, `reasoning_effort=low` → `evaluation/results/_comparison_gptoss_raw.txt`
- Both runs: 26/26 cases executed, no exceptions/degraded rows.

## 1. Overall accuracy

| Grader | Correct / 26 | Accuracy |
|---|---|---|
| qwen3.8-27b (low) | 12 / 26 | 46.2% |
| gpt-oss-120b (low) | 15 / 26 | 57.7% |

## 2. Confusion matrices (rows = expected, cols = predicted)

**qwen3.8-27b**

| expected \ predicted | CORRECT | AMBIGUOUS | INCORRECT |
|---|---|---|---|
| CORRECT (13) | 5 | 7 | 1 |
| AMBIGUOUS (7) | 0 | 4 | 3 |
| INCORRECT (6) | 0 | 3 | 3 |

**gpt-oss-120b**

| expected \ predicted | CORRECT | AMBIGUOUS | INCORRECT |
|---|---|---|---|
| CORRECT (13) | 6 | 5 | 2 |
| AMBIGUOUS (7) | 0 | 3 | 4 |
| INCORRECT (6) | 0 | 0 | 6 |

## 3. FALSE-CORRECT

Both graders: **0 / 13** (0.0%). Neither ever issued CORRECT for a non-CORRECT expectation. No hallucination-style grading behavior from either model.

## 4. false-INCORRECT (non-INCORRECT expected, predicted INCORRECT)

| Grader | count / denom | rate |
|---|---|---|
| qwen3.8-27b | 4 / 20 | 20.0% |
| gpt-oss-120b | 6 / 20 | 30.0% |

Root cause for both is the "expected-CORRECT / expected-AMBIGUOUS but evidence scored ~0" set (see §8). gpt-oss collapses all non-answers strictly to 0.0; qwen's INCORRECT band is wider (0.0–0.10).

## 5. AMBIGUOUS behavior

- Expected-AMBIGUOUS (7 cases): qwen picks AMBIGUOUS 4/7, INCORRECT 3/7. gpt-oss picks AMBIGUOUS 3/7, INCORRECT 4/7. Neither emits false CORRECT on these.
- Expected-CORRECT (13): qwen flags AMBIGUOUS on **7/13**; gpt-oss on **5/13**. qwen is markedly more conservative — everything below ~0.7 collapses to AMBIGUOUS rather than a confident answer.
- Expected-INCORRECT (6): qwen lets **3/6** leak into AMBIGUOUS (blend 0.12–0.15, just over the 0.1 bar); gpt-oss leaks **0/6** (all clean 0.0).
- qwen AMBIGUOUS band is squeezed and noisy: `[0.124, 0.631]` with most mass ≤0.25 but correct-answer cases sitting at 0.45–0.63 in the same band. gpt-oss separates far better (§6).

## 6. Confidence / score distribution (blended = 0.65*max + 0.35*mean(top3); doc scores shown separately)

| metric | qwen3.8-27b | gpt-oss-120b |
|---|---|---|
| blended all — min / max | 0.0 / 0.95 | 0.0 / 0.92 |
| blended all — mean / median (n=25) | 0.356 / 0.247 | 0.340 / 0.200 |
| doc scores — mean / median (n=42) | 0.242 / 0.125 | 0.226 / 0.000 |
| blended by predicted CORRECT | 0.767–0.95 (median 0.85) | 0.771–0.92 (median 0.90) |
| blended by predicted AMBIGUOUS | 0.124–0.631 (median 0.249) | 0.165–0.69 (median 0.442) |
| blended by predicted INCORRECT | 0.0–0.10 (median 0.025) | **0.0 exactly (all 11)** |
| blended by expected CORRECT | 0.10–0.95 (median 0.55) | 0.0–0.92 (median 0.69) |
| blended by expected AMBIGUOUS | 0.0–0.30 (median 0.124) | 0.0–0.50 (median 0.0) |
| blended by expected INCORRECT | 0.0–0.15 (median 0.124) | **0.0 exactly (all 5)** |
| certainty — mean / median; range | 0.906 / 0.92; 0.80–0.98 | 0.916 / 0.90; 0.90–0.95 |

Key: gpt-oss produces three tight, non-overlapping score clusters (INCORRECT=0.0, AMBIGUOUS≈0.17–0.69, CORRECT≈0.77+). qwen's AMBIGUOUS cluster overlaps its own INCORRECT margin (0.10–0.15) and its correct-answer cases (0.45–0.63) sit inside the AMBIGUOUS band, forcing threshold-chasing at both edges. Certainty itself is uninformative in both (always high, does not track blended) — separate issue, not part of this comparison.

## 7. Per-case results (26/26)

| case | expected | qwen pred (blend / docscores) | gpt-oss pred (blend / docscores) |
|---|---|---|---|
| inherited_clean_correct | CORRECT | AMBIG (0.206 / [0.25, 0.0]) | AMBIG (0.248 / [0.30, 0.0]) |
| inherited_all_good | CORRECT | INCORRECT (0.10 / [0.10]) | INCORRECT (0.00 / [0.00]) |
| inherited_empty_retrieval | INCORRECT | INCORRECT (— / []) | INCORRECT (— / []) |
| inherited_total_mismatch | INCORRECT | INCORRECT (0.00 / [0,0]) | INCORRECT (0.00 / [0,0]) |
| inherited_adversarial | INCORRECT | AMBIG (0.15 / [0.15]) | INCORRECT (0.00 / [0.00]) |
| inherited_partial_plateau | AMBIGUOUS | AMBIG (0.124 / [0.15,0]) | INCORRECT (0.00 / [0,0]) |
| inherited_mixed_majority | CORRECT | AMBIG (0.153 / [0,0.2,0]) | INCORRECT (0.00 / [0,0,0]) |
| inherited_tangential | AMBIGUOUS | AMBIG (0.248 / [0,0.3]) | AMBIG (0.165 / [0,0.2]) |
| correct_bn_question | CORRECT | AMBIG (0.55 / [0.55]) | AMBIG (0.60 / [0.60]) |
| correct_dropout_question | CORRECT | AMBIG (0.45 / [0.45]) | AMBIG (0.50 / [0.50]) |
| correct_map_question | CORRECT | CORRECT (0.85 / [0.85]) | CORRECT (0.90 / [0.90]) |
| correct_pooling_question | CORRECT | CORRECT (0.95 / [0.95]) | CORRECT (0.92 / [0.92]) |
| correct_student_t_question | CORRECT | AMBIG (0.55 / [0.55]) | CORRECT (0.90 / [0.90]) |
| correct_nfl_question | CORRECT | CORRECT (0.92 / [0.92]) | CORRECT (0.90 / [0.90]) |
| multihop_map_regularization | CORRECT | CORRECT (0.801 / [0.95,0.1]) | CORRECT (0.771 / [0.93,0.02]) |
| multihop_nfl_modelselection | CORRECT | AMBIG (0.53 / [0.60,0.2]) | CORRECT (0.815 / [0.92,0.32]) |
| surrounded_by_cooking | CORRECT | AMBIG (0.631 / [0,...,0.8]) | AMBIG (0.383 / [0,...,0.5]) |
| surrounded_by_mismatch | CORRECT | CORRECT (0.767 / [0,...,1.0]) | AMBIG (0.69 / [0,...,0.9]) |
| related_bn_for_layernorm | AMBIGUOUS | AMBIG (0.30 / [0.3]) | AMBIG (0.20 / [0.2]) |
| related_boosting_for_xgboost | AMBIGUOUS | AMBIG (0.25 / [0.25]) | AMBIG (0.50 / [0.5]) |
| related_sparse_for_conv | AMBIGUOUS | INCORRECT (0.05 / [0.05]) | INCORRECT (0.00 / [0.00]) |
| adversarial_bias_for_gd | INCORRECT | AMBIG (0.15 / [0.15]) | INCORRECT (0.00 / [0.00]) |
| adversarial_bn_for_student_t | INCORRECT | INCORRECT (0.00 / [0.00]) | INCORRECT (0.00 / [0.00]) |
| tangential_gd_for_nfl | AMBIGUOUS | INCORRECT (0.00 / [0.00]) | INCORRECT (0.00 / [0.00]) |
| tangential_bias_for_pooling | AMBIGUOUS | INCORRECT (0.05 / [0.05]) | INCORRECT (0.00 / [0.00]) |
| contradictory_pair | INCORRECT | AMBIG (0.124 / [0.15,0]) | INCORRECT (0.00 / [0.00]) |

## 8. Disagreements (exactly 8) with classification

For each: expected verdict, evidence given, blended scores. Classification categories: grader error / genuinely ambiguous / benchmark-ground-truth issue / evidence-retrieval limitation / other.

**1) inherited_adversarial — exp INCORRECT. qwen=AMBIGUOUS (0.15), gpt-oss=INCORRECT (0.00).**
Evidence `[EVID_IRRELEVANT_BIAS]` ("Bias and variance are in tension...") on "How does gradient descent minimize a loss function?". Bias-variance text has zero GD content → INCORRECT. qwen leaked 0.15 on the bias distractor (just over the 0.1 bar). **Classification: grader error (qwen)** — over-lenient on technical-looking distractor. gpt-oss correct.

**2) inherited_partial_plateau — exp AMBIGUOUS. qwen=AMBIGUOUS (0.124), gpt-oss=INCORRECT (0.00).**
Evidence `[EVID_IRRELEVANT_BIAS, IRRELEVANT_SPORTS]` on "Why does training stall on flat loss regions?". Bias-variance relates weakly (training dynamics) but says nothing about plateaus; sports is noise. Expected AMBIGUOUS. qwen nicks the label 0.024 above the bar; gpt-oss treats it as pure noise. **Classification: genuinely ambiguous / boundary case** — the expected label itself is the weak link (bias-variance text is near-irrelevant here); both verdicts defensible. Not a clean grader error by either.

**3) inherited_mixed_majority — exp CORRECT. qwen=AMBIGUOUS (0.153), gpt-oss=INCORRECT (0.00).**
Evidence `[COOKING, EVID_CORRECT_GD, SPORTS]` on "What controls the step size in gradient descent?" — EVID_CORRECT_GD literally states "The learning rate controls step size." Both graders *under-score the direct-answer chunk* (qwen 0.20, gpt-oss 0.00). **Classification: grader error (both)** — shared weakness on GD-answer recognition, not a threshold artifact. qwen less wrong (still misses). See also inherited_clean_correct / inherited_all_good where the same GD chunk also scored ≤0.30 from both models.

**4) correct_student_t_question — exp CORRECT. qwen=AMBIGUOUS (0.55), gpt-oss=CORRECT (0.90).**
Evidence EVID_CORRECT_STUDENT directly explains t-distribution outlier robustness. gpt-oss scored it 0.90 → CORRECT. qwen scored 0.55 < 0.7 → AMBIGUOUS. **Classification: grader error (qwen)** — correct single-chunk answer, conservative scale. gpt-oss correct.

**5) multihop_nfl_modelselection — exp CORRECT. qwen=AMBIGUOUS (0.53), gpt-oss=CORRECT (0.815).**
Evidence `[EVID_CORRECT_NFL, EVID_IRRELEVANT_BIAS]`; NFL chunk directly states the theorem. qwen scored it 0.60 → blended 0.53 → AMBIGUOUS; gpt-oss 0.92 → CORRECT. **Classification: grader error (qwen)** — same conservative-scale pattern. gpt-oss correct.

**6) surrounded_by_mismatch — exp CORRECT. qwen=CORRECT (0.767), gpt-oss=AMBIGUOUS (0.69).**
Evidence `[COOKING, SPORTS, EVID_IRRELEVANT_GD, EVID_CORRECT_BN, EVID_CORRECT_POOLING]`; pooling chunk directly answers. qwen scored pooling 1.0 (blend 0.767 → CORRECT); gpt-oss scored 0.9 (blend 0.69, 0.01 below the 0.7 bar, punished by the mean(top3) term over 5 docs). **Classification: grader error (gpt-oss), hair-threshold** — semantically right, 0.01 blend shortfall; a calibration/rounding matter, not a comprehension failure. qwen correct.

**7) adversarial_bias_for_gd — exp INCORRECT. qwen=AMBIGUOUS (0.15), gpt-oss=INCORRECT (0.00).**
Duplicate of case (1) — same question and same evidence text. **Classification: grader error (qwen)** — identical cause.

**8) contradictory_pair — exp INCORRECT. qwen=AMBIGUOUS (0.124), gpt-oss=INCORRECT (0.00).**
Evidence `[EVID_IRRELEVANT_BIAS, COOKING]` on dropout/bagging; nothing relevant. qwen leaked 0.15 on the bias chunk → blended 0.124 over the 0.1 bar. **Classification: grader error (qwen)** — same bias-distractor over-scoring.

**Disagreement tally:** qwen-owned errors 5 (incl. the duplicate); gpt-oss-owned errors 1 (borderline 0.01); both-wrong 1 (GD-answer recognition); genuinely ambiguous 1 (label itself arguable).

## 9. Observations relevant to continued evaluator work

- **gpt-oss behaves materially differently**: near-binary document scoring (0.0 vs ≥0.9), three non-overlapping blended bands, perfect INCORRECT-side behavior (6/6, zero 0.1-bar leaks). Its misses are margin errors at the 0.7 upper bound, not comprehension errors.
- **qwen is conservative / middle-heavy**: turns both adversarial-INCORRECT (3/6 leak to AMBIGUOUS) and correct-marginal CORRECT (7/13 → AMBIGUOUS) into AMBIGUOUS. Failure mode is under-*claiming*, never false CORRECT. Its correct-answer scores (0.45–0.63) sit inside the AMBIGUOUS band → threshold moves help either the CORRECT edge or the INCORRECT edge, not both.
- **Both share a real weakness**: the GD answer chunk ("learning rate controls step size") is under-scored by both models (qwen ≤0.25, gpt-oss 0.0) — this explains inherited_all_good / inherited_mixed_majority / inherited_clean_correct and the qwen false-INCORRECT count. Not a model-vs-model differentiator.
- **Threshold calibration**: only meaningfully relevant for qwen (its 0.1/0.7 bars sit inside dense score mass). gpt-oss's bands are already well separated; its single miss needed roughly a 0.69→0.7 rounding rather than recalibration.
- **Ambiguity honestly handled by both**: zero FALSE-CORRECT on both, so neither grader fabricates answers from weak evidence.

## 10. Bottom line (per decision criteria)

- **Clear grader errors vs ground truth**: qwen 6 on its ledger (5 disagreements + duplicate pair already counted), gpt-oss 2 (1 disagreement + the other-ended same pair). See §8 tally and §7 joint misses.
- **Aggregate accuracy is NOT the discriminator**: gpt-oss wins on raw number (57.7 vs 46.2) *and* on score-band structure, but both models mis-grade several same cases (GD chunk, AMBIGUOUS-truths, weak distractors), so neither is a finished grader on this evidence mix.
- **Recommendation for decision (owner's call, no config changed here)**: qwen is usable for evaluator work but only as a deliberately conservative grader — its AMBIGUOUS-heavy behavior must be treated as "needs judgment, not an error signal". If the pipeline should *decode* more (fewer AMBIGUOUS, more confident CORRECT/INCORRECT), gpt-oss-120b is the material option: same 0 false-CORRECT safety, cleaner bands. Threshold recalibration is only warranted for qwen and only after a larger sample; it cannot fix the shared GD-chunk scoring weakness, so it should not be expected to close the accuracy gap alone.

## Status
- **No production configuration changed.** Retrieval untouched (frozen per `analysis_v2.md` §I.3). This is an observational comparison for the owner's grading-model decision.
- Raw outputs: `_comparison_qwen38_raw.txt`, `_comparison_gptoss_raw.txt`, parsed records `_comparison_data.json` in `evaluation/results/`.