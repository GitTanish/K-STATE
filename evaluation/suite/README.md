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
| 6 | Answer claim-level faithfulness | `claim_evaluator.py` (new 2026-09-18) | n LLM calls per required fact | **RUN** | 26-case benchmark: qwen 8/26, gpt-oss 17/26, FALSE-CORRECT 0% both; verdict = deterministic aggregation R0–R7, LLM confined to SUPPORTED/PARTIAL/MISSING/CONTRADICTED + verbatim quote (D-042) |
| 7 | Jev (TypeSafe System One) as evaluator | `jev_adapter.py` + `jev_holistic_benchmark.py` + `jev_claim_benchmark.py` + `jev_aggregation.py` (new 2026-09-18, D-043) | TypeSafe direct calls, ~$0.00055/26-case arm | **RUN** | Jev 1.13: holistic 34.6% (9/26), claim→P1 unanimity 61.5%, FALSE-CORRECT 0% + false-INCORRECT 0% in all arms; deterministic-scale repeatable, 0 API/parse failures; metrics+10-Q memo in jev_metrics_report_2026-09-18.md / jev_decision_memo_2026-09-18.md |
| 11 | Claim pipeline + Jev on real retrieval | `books_claim_benchmark.py` (new 2026-09-18, D-044) | 43 GPT-OSS + 86 Jev calls; GPT-OSS needs `--pace 45` (Groq TPM) | **RUN** | 43 books_v2 answerable on REAL top-10 RRF chunks: GPT-OSS quote-verified SUPPORTED **17/43 (39.5%) — D-042 cutover bar NOT met** (verbatim-quote guard kills multi_hop 0/6 + cross_document 0/5, 30 paraphrase downgrades); Jev P1 CORRECT 34/43 (permissive on real retrieval, not a conservative tripwire; nouls clean 0.825/0.065, 0 CONTRADICTED). Reports in books_v2_gptoss_jev_benchmark_2026-09-18.md / books_v2_gptoss_jev_memo_2026-09-18.md |
| 12 | Deterministic 3-axis triage router | `triage_router.py` + `triage_router_benchmark.py` (new 2026-09-22, D-045/D-046) | jev free/unpaced + Groq gpt-oss-120b `--pace 45`, `KSTATE_STAGE_CACHE=0` | **RUN** | 50 books_v2 (43 answerable + 7 unanswerable): gpt 33 GENERATE/16 RETRY/1 ABSTAIN/0 err, precision-vs-offline-gold 28/32 (88%); jev 36 GENERATE/14 RETRY/0 ABS, gold-recall 29/32 (91%); cross-arm agreement 44/50 (88%); fail-closed unanswerable 6/7 both arms. TR1..TR7 deterministic contract, no LLM verdict threshold. Gold presence = offline recall tripwire only. Report in triage_router_report_2026-09-22.md; **BLOCKER** g080 (unanswerable, both arms -> GENERATE/TR3, absence-facet marked SUPPORTED) — D-047 proposed; verdict: READY FOR SEPARATE PRODUCTION DESIGN REVIEW |
| 8 | Confidence calibration (ECE/Brier) | *planned* (`calibration.py`) | uses stored doc_scores | scaffold | bucket grader scores vs phrase-verified relevance |
| 9 | Ablation matrix | *planned* (`ablation_matrix.py`) | live runs | scaffold | Baseline/Hybrid/+Refine/+Evaluator/Full |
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
