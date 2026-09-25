# triage_router design memo (D-045)

Architecture + contract decisions for the deterministic 3-axis evidence router.
Written before code (build log Step 1) as required by owner directive 2026-09-22.
NO production change: `graph.py` / `models.py` / `model_router.py` / `policy.py`
untouched; no thresholds, prompts, or dataset edits.

> **AMENDMENT (D-047 + D-050, same day):** the Decision Contract section below
> describes the original TR1..TR7. The live contract is now **TR1..TR10** —
> D-047 added TR8 (deterministic absence guard, ABSTAIN when a SUPPORTED facet
> asserts the sought value is absent) and D-050 added the two evidence-set
> answerability slots + TR9a/9b/9c + TR10, and hardened TR3 into a four-way
> confirmation (coverage==1.0 AND relevance AND classification==SUFFICIENT AND
> answerable==YES). Thresholds and the three-axis hypothesis are unchanged.
> See `triage_router_answerability_interface_design_2026-09-22.md` (D-050
> memo) and `triage_router_d050_report_2026-09-22.md` (live validation).
> Body below is the original D-045 memo, kept for provenance.

## Problem (measured, D-044)

The D-044 verbatim-quote containment guard collapsed relevance, support, and
grounding into one binary/one label. Confirmed by measurement: GPT-OSS legacy
evaluator 17/43 (39.5%) because the quote guard fails paraphrases and multi-hop;
Jev claim aggregation 34/43 (79.1%); hybrid gold-in-top-10 only 32/43 (74.4%)
with cross_document 1/5 and g004/g076 uncountable (fused-word PDF text layers).

Inherited glue ghosts (TriagerClient, format_facet_state 3-arg,
build_facet_questions 2-arg, aggregate_triage 5-arg) show the previous iteration
of this module was never wired — the phantom names contradicted the real module.
D-045 establishes the REAL contract (verified byte-wise) and benchmarks it.

## Three-axis hypothesis (Astra 10-question frame)

Replace the collapsed verdict with three orthogonal questions, each independently
fixable:

1. RELEVANCE — is the retrieved evidence about the question?
   (`compute_deterministic_signals.related_value` + LLM `question_relevance`.)
2. SUPPORT — does the evidence semantically support each required claim/facet,
   paraphrase-tolerant, NOT verbatim-quote containment.
   (typed per-facet `f<N>_supported` slot.)
3. SUFFICIENCY — is each claim effectively grounded / is enough of the claim set
   covered / is the question answerable from local evidence?
   (`f<N>_sufficient` + coverage + contradiction + answerability.)

HYPOTHESIS: these three axes are (a) distinguishable in the evidence, (b)
measurable without the old quote-guard failure mode, and (c) sufficient — MAPS
to a deterministic decision contract TR1..TR7 with no LLM threshold judgment.

Anti-hypotheses tested implicitly: single-axis (relevance-only) collapses on
paraphrase; quote-guard-only collapses on multi-hop; LLM-judged verdicts are
non-reproducible (D-044 measured). A deterministic contract over typed slots
is the falsifying alternative.

## Decision contract (thresholds frozen in module)

- TR1 ABSTAIN  — no evidence chunks or no facets (fail-closed).
- TR2 RETRY_LOCAL — any facet CONTRADICTED (corroborate/retry).
- TR3 GENERATE — coverage == COVERAGE_GENERATE AND relevance related.
- TR4 RETRY_LOCAL — coverage >= COVERAGE_RETRY, relevant, missing facets
  (targeted facet-corrective query).
- TR5 RETRY_LOCAL — evidence related but coverage below TR4 (query rewrite,
  not yet WEB because evidence family present).
- TR6 WEB — weakly related, no facet support (temporal/current/outside info).
- TR7 ABSTAIN — no relevant or supporting evidence (fail-closed refusal).
- answerable = True only under GENERATE (TR3) or explicit TR6/WEB handling.

Thresholds are constants (`COVERAGE_GENERATE`, `COVERAGE_RETRY`,
`RELATED_THRESHOLD`) in `triage_router.py`. Hard-coded → testify-able.

## Gold policy

gold_chunk_ids presence is an OFFLINE recall tripwire only. It is NEVER the
definition of valid evidence: a GENERATE with gold absent is not auto-wrong
(paraphrase/other-chunk evidence is valid), and RETRY_LOCAL/ABSTAIN with gold
present is not auto-wrong (gold may not be the best evidence). Both are recorded
and reported, but neither drives the decision.

## Chunk-id mapping (harness, fixed this session)

FAISS position == `all_chunks` order; `vector_store.index_to_docstore_id[pos]`
= docstore UUID; `get_doc_hash(doc)` maps any retrieved Document back to its
UUID. Hybrid docs carry NO `id` metadata (source/page/page_end only) — naive
`metadata["id"]` produced all-`""` chunk_ids and gold_present=False for 50/50.
Fixed with a memoized `build_chunk_id_map()` (same method as
`books_claim_benchmark.py`).

## Benchmarks / scope

- Dataset: `evaluation/datasets/books_v2.json`, `answerability` ENUM
  (43 answerable + 7 unanswerable) — not bool `answerable`.
- Arms: jev (TypeSafe System One, free, unpaced) + gpt (Groq gpt-oss-120b via
  ModelRouter Stage.DOC_GRADING, ALWAYS --pace 45; D-044 TPM tripwire: unpaced
  = 401 expired_api_key → fail-closed ABSTAIN blobs).
- Frozen: `KSTATE_STAGE_CACHE=0` (config.py L76 → StageCache disabled) — no
  stage result caching between cases.
- Failures recorded separately (rule=ERROR/GPTERR/JEVERR) from decisions;
  provider connection errors are not model verdicts and are retried once per
  case, never re-rolled for score improvement.