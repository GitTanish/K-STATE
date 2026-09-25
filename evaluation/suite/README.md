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
| 12 | Deterministic 3-axis triage router | `triage_router.py` + `triage_router_benchmark.py` (new 2026-09-22, D-045/D-046/D-047/D-049/D-050) | jev free/unpaced + Groq gpt-oss-120b `--pace 45`, `KSTATE_STAGE_CACHE=0` | **RUN — Problem 1 CLOSED** | 50 books_v2 (43 answerable + 7 unanswerable), D-050 contract (TR1..TR10 + evidence-set answerability slots): **false GENERATE 0/7 both arms**, **false ABSTAIN 0/43 both arms**, unanswerable 7/7 fail-closed, RETRY rate jev 28% / gpt 34% (TR9b INSUFFICIENT label 11/arm = D-048 pool), cross-arm agreement 90% (up from 88% D-046), agreement vs D-046 jev 94% / gpt 86% (all intended-fix diffs fail-closed). D-046 baseline (before D-047/D-050): gpt 33 GEN/16 RT/1 ABS, gold precision 88%, 1 false-accept (g080). TR1..TR10 deterministic contract, no LLM verdict threshold; gold = offline recall tripwire only. Reports: triage_router_d050_report_2026-09-22.md (live), triage_router_report_2026-09-22.md (D-046 baseline + status banner), triage_router_answerability_interface_design_2026-09-22.md (contract memo). **g080-class answerability inversion CLOSED (D-047/D-050)**; verdict: READY FOR SEPARATE PRODUCTION DESIGN REVIEW (graph.py integration = roadmap item 7, owner-gated) |
| 13 | Corrective local retrieval (RETRY_LOCAL) | `retry_local_validation.py` + `final_answer_benchmark.py` + `retrieval_only_ablation.py` (new 2026-09-22, D-048 + D-048b–j) | jev free/unpaced; Groq GPT-OSS answer arm `--pace 45`, `KSTATE_STAGE_CACHE=0`; Qwen/OpenCode attempted separately | **RUN — union preferred; final-answer rerun gated** | D-048 single-shot: 14 RETRY control stable 14/14, recover 7/14, rewrite→GENERATE 2, target→0, unanswerable never GENERATE; contract fix: `missing_facets` includes PARTIAL. **D-048b `--repeats 3` + placebo**: 168 grades 0 err — control recovery **0/42**, rewrite majority-recovery **5/9 answerable all 3/3**, GENERATE g071+g072 **3/3**, placebo 0/9. **D-048c attribution**: 0 LLM calls; candidate overlap mean 5.1/10; g074 loses baseline gold, g072 gains gold, g069 retains gold. **D-048d `--union`**: 126 fresh grades 0 err; raw typed answers persisted; union guard **42/42 pass**, replacement GENERATE **6/27** vs union **12/27** answerable runs, g074/g076 converted 3/3, g063 regression removed, unanswerable GENERATE **0**; union input tokens +27.6% vs replacement. **D-048e GPT-OSS**: 42 generations + 42 refinements, lexical proxy **0.528/0.554/0.588**, but **7/42 masked fallbacks**; result is infrastructure-contaminated and inconclusive, not evidence against union. **D-048f/g** Qwen/Muse arms invalid. **D-048h** raw OpenCode API 403; CLI models probe 8/9 usable. **D-048i** GPT-OSS clean smoke 3/3, but shard0 g082 401 expired key; no aggregate. **D-048j retrieval-only**: 98 Jev grades, 0 generation; union20 mean coverage **0.631 / 6 GENERATE**, facet-union no gain; all guards 14/14. GPT-OSS remains primary and final-answer rerun waits for clean credentials. |
| 8 | Confidence calibration (ECE/Brier) | *planned* (`calibration.py`) | uses stored doc_scores | scaffold | bucket grader scores vs phrase-verified relevance |
| 9 | Ablation matrix | *planned* (`ablation_matrix.py`) | live runs | scaffold | Baseline/Hybrid/+Refine/+Evaluator/Full |
| 10 | Cost & latency | router usage deltas + node timings via astream updates | free | wired into API | tokens_used now real |


> **Post-adjudication dataset note (2026-09-23):** the historical D-044/D-050
> rows above use 43 answerable + 7 unanswerable cases. The approved g083
> reclassification changes the current dataset to 44 answerable + 6
> unanswerable; rerun dependent metrics before comparing them.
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
