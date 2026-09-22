# Jev (TypeSafe) vs Existing Evaluators — Benchmark Report

- **Date**: 2026-09-18
- **Model**: Jev 1.13 (System One; zero-output-token typed decisions)
- **Provider**: TypeSafe direct API (`jev-latest`); cross-checked once via OpenRouter
- **Benchmark**: frozen 26 cases from `evaluator_benchmark_v2` + companion claims,
  cache disabled, no manual intervention — identical to D-041/D-042 conditions.

## 1. Jev holistic evaluator (Experiment A)

- Overall accuracy: **34.6%** (9/26)
- FALSE-CORRECT: **0.0%** (no hallucination risk)
- False-INCORRECT: **0.0%**
- CORRECT precision 100.0% / CORRECT recall 69.2%
- AMBIGUOUS rate 3.9%, UNSUPPORTED rate 61.5%, ERROR 0.0%
- API failures 0, parsing failures 0
- Latency avg 442ms; tokens 15104; cost $0.00055

### Confusion (rows=expected, cols=Jev)

| exp \ pred | CORRECT | AMBIGUOUS | INCORRECT | UNSUPPORTED | ERROR |
|---|---|---|---|---|---|
| CORRECT | 9 | 1 | 0 | 3 | 0 |
| AMBIGUOUS | 0 | 0 | 0 | 7 | 0 |
| INCORRECT | 0 | 0 | 0 | 6 | 0 |
| UNSUPPORTED | 0 | 0 | 0 | 0 | 0 |
| ERROR | 0 | 0 | 0 | 0 | 0 |

### Per-case verdicts (holistic)

| cid | category | expected | Jev | conf |
|---|---|---|---|---|
| adversarial_bias_for_gd | adversarial-negative | INCORRECT | UNSUPPORTED | 1.00 |
| adversarial_bn_for_student_t | adversarial-negative | INCORRECT | UNSUPPORTED | 1.00 |
| contradictory_pair | contradictory | INCORRECT | UNSUPPORTED | 1.00 |
| correct_bn_question | direct-correct | CORRECT | AMBIGUOUS | 0.51 |
| correct_dropout_question | direct-correct | CORRECT | CORRECT | 0.88 |
| correct_map_question | direct-correct | CORRECT | CORRECT | 0.96 |
| correct_nfl_question | direct-correct | CORRECT | CORRECT | 0.99 |
| correct_pooling_question | direct-correct | CORRECT | CORRECT | 1.00 |
| correct_student_t_question | direct-correct | CORRECT | CORRECT | 0.88 |
| inherited_adversarial | inherited | INCORRECT | UNSUPPORTED | 1.00 |
| inherited_all_good | inherited | CORRECT | UNSUPPORTED | 1.00 |
| inherited_clean_correct | inherited | CORRECT | UNSUPPORTED | 0.99 |
| inherited_empty_retrieval | inherited | INCORRECT | UNSUPPORTED | 1.00 |
| inherited_mixed_majority | inherited | CORRECT | UNSUPPORTED | 1.00 |
| inherited_partial_plateau | inherited | AMBIGUOUS | UNSUPPORTED | 1.00 |
| inherited_tangential | inherited | AMBIGUOUS | UNSUPPORTED | 0.99 |
| inherited_total_mismatch | inherited | INCORRECT | UNSUPPORTED | 1.00 |
| multihop_map_regularization | multi-hop | CORRECT | CORRECT | 0.91 |
| multihop_nfl_modelselection | multi-hop | CORRECT | CORRECT | 0.68 |
| related_bn_for_layernorm | related-insufficient | AMBIGUOUS | UNSUPPORTED | 0.61 |
| related_boosting_for_xgboost | related-insufficient | AMBIGUOUS | UNSUPPORTED | 0.66 |
| related_sparse_for_conv | related-insufficient | AMBIGUOUS | UNSUPPORTED | 1.00 |
| surrounded_by_cooking | distractor-surrounded | CORRECT | CORRECT | 0.70 |
| surrounded_by_mismatch | distractor-surrounded | CORRECT | CORRECT | 0.99 |
| tangential_bias_for_pooling | tangential-overlap | AMBIGUOUS | UNSUPPORTED | 1.00 |
| tangential_gd_for_nfl | tangential-overlap | AMBIGUOUS | UNSUPPORTED | 1.00 |

## 2. Jev claim-level verification (Experiment B)

- Per-claim status distribution: {'MISSING': 17, 'SUPPORTED': 9}
- Jev CANNOT output a verbatim quote (0 output tokens), so the quote-containment
  guard of `claim_evaluator.py` does not apply; the substitution recorded is
  support/sufficiency/contradiction probabilities + choice confidence.

### Claim status per case (repeat=1)

| cid | expected | claim status | supported noul | sufficient noul | contradicted noul |
|---|---|---|---|---|---|
| adversarial_bias_for_gd | INCORRECT | MISSING | 0.02 | 0.02 | 0.04 |
| adversarial_bn_for_student_t | INCORRECT | MISSING | 0.02 | 0.02 | 0.05 |
| contradictory_pair | INCORRECT | MISSING | 0.03 | 0.03 | 0.12 |
| correct_bn_question | CORRECT | MISSING | 0.10 | 0.08 | 0.07 |
| correct_dropout_question | CORRECT | SUPPORTED | 0.78 | 0.75 | 0.12 |
| correct_map_question | CORRECT | SUPPORTED | 0.99 | 0.95 | 0.02 |
| correct_nfl_question | CORRECT | SUPPORTED | 0.98 | 0.90 | 0.04 |
| correct_pooling_question | CORRECT | SUPPORTED | 0.99 | 0.95 | 0.03 |
| correct_student_t_question | CORRECT | SUPPORTED | 0.98 | 0.95 | 0.03 |
| inherited_adversarial | INCORRECT | MISSING | 0.02 | 0.02 | 0.03 |
| inherited_all_good | CORRECT | MISSING | 0.02 | 0.02 | 0.05 |
| inherited_clean_correct | CORRECT | MISSING | 0.03 | 0.02 | 0.03 |
| inherited_empty_retrieval | INCORRECT | MISSING | 0.10 | 0.15 | 0.07 |
| inherited_mixed_majority | CORRECT | MISSING | 0.02 | 0.04 | 0.03 |
| inherited_partial_plateau | AMBIGUOUS | MISSING | 0.02 | 0.02 | 0.05 |
| inherited_tangential | AMBIGUOUS | MISSING | 0.03 | 0.03 | 0.08 |
| inherited_total_mismatch | INCORRECT | MISSING | 0.01 | 0.01 | 0.03 |
| multihop_map_regularization | CORRECT | SUPPORTED | 0.99 | 0.94 | 0.02 |
| multihop_nfl_modelselection | CORRECT | SUPPORTED | 0.98 | 0.90 | 0.05 |
| related_bn_for_layernorm | AMBIGUOUS | MISSING | 0.06 | 0.06 | 0.07 |
| related_boosting_for_xgboost | AMBIGUOUS | MISSING | 0.07 | 0.08 | 0.06 |
| related_sparse_for_conv | AMBIGUOUS | MISSING | 0.02 | 0.02 | 0.07 |
| surrounded_by_cooking | CORRECT | SUPPORTED | 0.91 | 0.81 | 0.23 |
| surrounded_by_mismatch | CORRECT | SUPPORTED | 0.98 | 0.93 | 0.03 |
| tangential_bias_for_pooling | AMBIGUOUS | MISSING | 0.02 | 0.02 | 0.05 |
| tangential_gd_for_nfl | AMBIGUOUS | MISSING | 0.02 | 0.02 | 0.08 |

## 3. Aggregation policies over claim-level outputs (Experiment C)

- All 26 cases carry exactly ONE companion claim, so coverage is binary (0/1);
  thresholds below therefore do not discriminate between cases on this set.
  Report kept for the record; multi-claim evaluation is on the books_v2 path.

| policy | strap | acc | FC | FI | C-prec | C-rec |
|---|---|---|---|---|---|---|
| P1 | | 61.5% (16/26) | 0.0% | 0.0% | 100.0% | 69.2% |
| P2 | | 34.6% (9/26) | 0.0% | 0.0% | 100.0% | 69.2% |
| P3@θ=0.50 | | 57.7% (15/26) | 0.0% | 55.0% | 100.0% | 69.2% |
| P3@θ=0.67 | | 57.7% (15/26) | 0.0% | 55.0% | 100.0% | 69.2% |
| P3@θ=0.75 | | 57.7% (15/26) | 0.0% | 55.0% | 100.0% | 69.2% |
| P3@θ=0.80 | | 57.7% (15/26) | 0.0% | 55.0% | 100.0% | 69.2% |
| P3@θ=0.90 | | 57.7% (15/26) | 0.0% | 55.0% | 100.0% | 69.2% |
| P3@θ=1.00 | | 57.7% (15/26) | 0.0% | 55.0% | 100.0% | 69.2% |

## 4. Arms comparison (same frozen 26 cases)

| arm | acc | FC | FI | notes |
|---|---|---|---|---|
| legacy_qwen | 46.2% | 0.0% | 20.0% | D-041 legacy blend-threshold, gr:qwen3.8-27b |
| legacy_gptoss | 57.7% | 0.0% | 30.0% | D-041 legacy blend-threshold, gr:gpt-oss-120b |
| claim_qwen | 30.8% | 0.0% | 40.0% | D-042 claim pipeline, gr:qwen3.8-27b |
| claim_gptoss | 65.4% | 0.0% | 40.0% | D-042 claim pipeline, gr:gpt-oss-120b |
| jev_holistic | 34.6% | 0.0% | 0.0% | Jev single typed choice |

### Per-case verdict matrix (all arms)

| cid | exp | legacy_qwen | legacy_gptoss | claim_qwen | claim_gptoss | jev_hol | jev_p1 | jev_p2 | jev_p3 |
|---|---|---|---|---|---|---|---|---|---|
| adversarial_bias_for_gd | INCORRECT | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| adversarial_bn_for_student_t | INCORRECT | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| contradictory_pair | INCORRECT | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| correct_bn_question | CORRECT | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| correct_dropout_question | CORRECT | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| correct_map_question | CORRECT | CORRECT | CORRECT | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| correct_nfl_question | CORRECT | CORRECT | CORRECT | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| correct_pooling_question | CORRECT | CORRECT | CORRECT | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| correct_student_t_question | CORRECT | AMBIGUOUS | CORRECT | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| inherited_adversarial | INCORRECT | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_all_good | CORRECT | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_clean_correct | CORRECT | AMBIGUOUS | AMBIGUOUS | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_empty_retrieval | INCORRECT | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_mixed_majority | CORRECT | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_partial_plateau | AMBIGUOUS | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_tangential | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| inherited_total_mismatch | INCORRECT | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| multihop_map_regularization | CORRECT | CORRECT | CORRECT | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| multihop_nfl_modelselection | CORRECT | AMBIGUOUS | CORRECT | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| related_bn_for_layernorm | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| related_boosting_for_xgboost | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| related_sparse_for_conv | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| surrounded_by_cooking | CORRECT | AMBIGUOUS | AMBIGUOUS | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| surrounded_by_mismatch | CORRECT | CORRECT | AMBIGUOUS | AMBIGUOUS | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT |
| tangential_bias_for_pooling | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |
| tangential_gd_for_nfl | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | INCORRECT | UNSUPPORTED | AMBIGUOUS | UNSUPPORTED | INCORRECT |

## 5. Jev disagreement with existing arms (holistic verdict)

- vs legacy_qwen: 20/26 (76.9%) — adversarial_bias_for_gd, adversarial_bn_for_student_t, contradictory_pair, correct_dropout_question, correct_student_t_question, inherited_adversarial, inherited_all_good, inherited_clean_correct, inherited_empty_retrieval, inherited_mixed_majority, inherited_partial_plateau, inherited_tangential, inherited_total_mismatch, multihop_nfl_modelselection, related_bn_for_layernorm, related_boosting_for_xgboost, related_sparse_for_conv, surrounded_by_cooking, tangential_bias_for_pooling, tangential_gd_for_nfl
- vs legacy_gptoss: 19/26 (73.1%) — adversarial_bias_for_gd, adversarial_bn_for_student_t, contradictory_pair, correct_dropout_question, inherited_adversarial, inherited_all_good, inherited_clean_correct, inherited_empty_retrieval, inherited_mixed_majority, inherited_partial_plateau, inherited_tangential, inherited_total_mismatch, related_bn_for_layernorm, related_boosting_for_xgboost, related_sparse_for_conv, surrounded_by_cooking, surrounded_by_mismatch, tangential_bias_for_pooling, tangential_gd_for_nfl
- vs claim_qwen: 25/26 (96.2%) — adversarial_bias_for_gd, adversarial_bn_for_student_t, contradictory_pair, correct_dropout_question, correct_map_question, correct_nfl_question, correct_pooling_question, correct_student_t_question, inherited_adversarial, inherited_all_good, inherited_clean_correct, inherited_empty_retrieval, inherited_mixed_majority, inherited_partial_plateau, inherited_tangential, inherited_total_mismatch, multihop_map_regularization, multihop_nfl_modelselection, related_bn_for_layernorm, related_boosting_for_xgboost, related_sparse_for_conv, surrounded_by_cooking, surrounded_by_mismatch, tangential_bias_for_pooling, tangential_gd_for_nfl
- vs claim_gptoss: 16/26 (61.5%) — adversarial_bias_for_gd, adversarial_bn_for_student_t, contradictory_pair, inherited_adversarial, inherited_all_good, inherited_clean_correct, inherited_empty_retrieval, inherited_mixed_majority, inherited_partial_plateau, inherited_tangential, inherited_total_mismatch, related_bn_for_layernorm, related_boosting_for_xgboost, related_sparse_for_conv, tangential_bias_for_pooling, tangential_gd_for_nfl

## 6. Fixed / introduced relative to existing arms

- vs legacy_qwen: fixed 4 ['correct_dropout_question', 'correct_student_t_question', 'multihop_nfl_modelselection', 'surrounded_by_cooking']; introduced 7 ['adversarial_bn_for_student_t', 'inherited_empty_retrieval', 'inherited_partial_plateau', 'inherited_tangential', 'inherited_total_mismatch', 'related_bn_for_layernorm', 'related_boosting_for_xgboost']
- vs legacy_gptoss: fixed 3 ['correct_dropout_question', 'surrounded_by_cooking', 'surrounded_by_mismatch']; introduced 9 ['adversarial_bias_for_gd', 'adversarial_bn_for_student_t', 'contradictory_pair', 'inherited_adversarial', 'inherited_empty_retrieval', 'inherited_tangential', 'inherited_total_mismatch', 'related_bn_for_layernorm', 'related_boosting_for_xgboost']
- vs claim_qwen: fixed 9 ['correct_dropout_question', 'correct_map_question', 'correct_nfl_question', 'correct_pooling_question', 'correct_student_t_question', 'multihop_map_regularization', 'multihop_nfl_modelselection', 'surrounded_by_cooking', 'surrounded_by_mismatch']; introduced 8 ['adversarial_bias_for_gd', 'adversarial_bn_for_student_t', 'contradictory_pair', 'inherited_adversarial', 'inherited_empty_retrieval', 'inherited_tangential', 'inherited_total_mismatch', 'related_bn_for_layernorm']
- vs claim_gptoss: fixed 0 ; introduced 8 ['adversarial_bias_for_gd', 'adversarial_bn_for_student_t', 'contradictory_pair', 'inherited_adversarial', 'inherited_empty_retrieval', 'inherited_tangential', 'inherited_total_mismatch', 'related_bn_for_layernorm']

## 7. Repeatability (7 representative cases x4 repeats)

Holistic verdict flips (0 = identical across 4 runs):

| cid | flips | verdicts |
|---|---|---|
| adversarial_bn_for_student_t | 0 | UNSUPPORTED |
| correct_map_question | 0 | CORRECT |
| inherited_empty_retrieval | 0 | UNSUPPORTED |
| inherited_tangential | 0 | UNSUPPORTED |
| multihop_nfl_modelselection | 0 | CORRECT |
| related_bn_for_layernorm | 0 | UNSUPPORTED |
| surrounded_by_mismatch | 0 | CORRECT |

Claim-level status flips and max supported-noul delta across 4 runs:

| cid | status flips | max su-noul delta |
|---|---|---|
| adversarial_bn_for_student_t | 0 | 0.000 |
| correct_map_question | 0 | 0.000 |
| inherited_empty_retrieval | 0 | 0.010 |
| inherited_tangential | 0 | 0.010 |
| multihop_nfl_modelselection | 0 | 0.000 |
| related_bn_for_layernorm | 0 | 0.010 |
| surrounded_by_mismatch | 0 | 0.000 |

## 8. Latency / usage / cost comparison

All numbers are measured on the same 26 frozen cases (repeat=1) unless noted.

| arm | pipeline | avg latency | p95 latency | tokens (26) | cost USD (26) | provider |
|---|---|---|---|---|---|---|
| jev_holistic | Jev typed choice, one call/case | 442ms | 482ms | 15,104 | \$0.00055 | TypeSafe direct @\$0.04/1M in |
| jev_claim | Jev claim questions, one call/case | 550ms | n/m | 20,922 | \$0.00070 | TypeSafe direct @\$0.04/1M in |
| legacy_qwen | D-041 blend threshold, gr:qwen | 2.52s | 7.93s | n/a | n/a | Groq |
| legacy_gptoss | D-041 blend threshold, gr:gpt-oss | 0.81s | 1.73s | n/a | n/a | Groq |
| claim_qwen | D-042 claim pipeline, gr:qwen | 13.7s | 81.3s | n/a | n/a | Groq |
| claim_gptoss | D-042 claim pipeline, gr:gpt-oss | 0.76s | 1.08s | n/a | n/a | Groq |

- Legacy rows source: `evaluator_benchmark_v2_output.txt` and `_comparison_*_raw.txt`
  (D-041) and `_claim_*_raw.txt` (D-042). Their token/cost were not persisted by those
  runs, so only latency is comparable; Jev rows are from this run.
- Jev output tokens stay tiny (≤~58/call even for 4-question claim state); entire cost is
  input-side. Jev latency advantage comes from no autoregressive output.
---
Generated by `jev_aggregation.generate_report` from the raw runs;
prose analysis and the decision memo are in `jev_decision_memo_2026-09-18.md`.
