# K-State Evaluation Suite

Layered evaluation per the CRAG-proof blueprint. Not one aggregate score -
an empirical chain: retrieval -> evaluator -> routing -> correction -> cost.

| # | Layer | Script | Cost | Status | Headline numbers (2026-08-22) |
|---|-------|--------|------|--------|-------------------------------|
| 1 | Retrieval quality | `retrieval_metrics.py` | offline/free | **RUN** | R@5 66.7% / R@10 79.2% / MRR .506 / NDCG@5 .471 over 24 scorable questions |
| 2 | Evaluator quality | `evaluator_quality.py` | ~8 grading calls | **RUN** | Routing accuracy 75%; **False-CORRECT 20%**; False-INCORRECT 20% |
| 9 | Failure injection | same script (constructed cases) | free-ish | **RUN** | Adversarial plausible-wrong doc correctly rejected (scored 0.00); empty-retrieval fail-closed |
| 3 | Corrective routing vs baseline | *planned* (`ablation_matrix.py`) | live run | scaffold | needs Baseline-RAG path toggle |
| 4 | Refinement ΔRecall | *planned* (`refinement_delta.py`) | live run | scaffold | rewrite -> re-retrieve rank deltas |
| 5 | Web correction routing table | derived from golden_results.jsonl | free (log parse) | wired | feed any golden run file |
| 6 | Answer claim-level faithfulness | *planned* (`claim_support.py`) | LLM judge | scaffold | claim decomposition + evidence match |
| 7 | Confidence calibration (ECE/Brier) | *planned* (`calibration.py`) | uses stored doc_scores | scaffold | bucket grader scores vs phrase-verified relevance |
| 8 | Ablation matrix | *planned* (`ablation_matrix.py`) | live runs | scaffold | Baseline/Hybrid/+Refine/+Evaluator/Full |
| 10 | Cost & latency | router usage deltas + node timings via astream updates | free | wired into API | tokens_used now real |

## Ground-truth calibration findings (important)

- `books_v1.json` page labels are PRINTED book numbers; PDF indices differ by
  a drifting offset (+20..+24). Judging must locate evidence text directly.
- Space-insensitive matching (`squash()`) rescued 12/38 previously-unfindable
  snippets - PDF extraction fuses words ("evidencelowerbound").
- **52% (26/50) of ground-truth evidence remains unrecoverable verbatim** from
  the PyPDFLoader-ingested corpus = hard quantified motivation for the Docling
  ingestion upgrade (see DECISION.md D-022).

## Evaluator weak spot (actionable)

Injected-case confusion shows the AMBIGUOUS band is unstable:
- tangential-only case graded INCORRECT (scores 0.10) instead of AMBIGUOUS
- partial-relevance case graded CORRECT (score 1.00) instead of AMBIGUOUS

The 0.7/0.1 thresholds push near-miss chunks to extremes. Calibration work
(layer 7) should precede any threshold tuning.
