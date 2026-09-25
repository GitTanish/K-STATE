# Phase 3 Completion and AICredits Final Run — 2026-09-23

Scope: close the Problem 2 downstream gate (fact-level evidence adjudication,
continuity audit, fact recall, D-048/D-050 recomputation) and execute the final
answer benchmark on a new inference provider with no artificial pacing.

## 1. Fact-level adjudication — COMPLETE

`evaluation/datasets/fact_manifest.json` (canonical, mirrored to
`books_v2_fact_manifest.json`) is now fully adjudicated.

| Metric | Value |
|---|---|
| Cases | 50 (44 answerable, 6 unanswerable) |
| Facts | 123 (110 answerable, 13 negative-probe) |
| Populated anchors | 140 (127 positive, 13 negative_probe) |
| Pending facts | 0 |
| Validator | `validate_fact_manifest.py --require-complete` → `passed: true` |

Method (all deterministic + source-verified, no single-model trust):

- Two-order Jev citation probes (saved order and deterministically shuffled
  candidate labels) agreed on citation presence for **102/102** pending
  answerable facts (100%, Cohen's κ = 1.0) and on the exact chunk for
  **90/98** cited facts (91.8%); all 8 disagreements were intra-section
  adjacent-chunk choices sharing the same page range.
- 73 facts promoted on two-order consensus.
- 29 facts promoted by deterministic source override after reading the chunk
  text (`promote_fact_anchors.py`, `RESOLVED_OVERRIDES`). These are the 8
  order-tiebreak disagreements, the 4 dual-NONE cases, and 17 further cases
  where the consensus chunk sat in the right section but the required phrase
  lived in an adjacent chunk (e.g. g051 Elastic Net at 5548, g058 Géron Ridge
  at 5537, g070 AdaBoost reweighting at 5694/5697).
- 13 negative-probe facts anchored to their verified near-miss passages with
  `role: negative_probe` (g077→5934, g078→3513, g079→3793, g080→5631,
  g081→5387, g082→5702).
- 8 previously adjudicated anchors (g060/g069/g083) preserved unchanged.

### 4 dual-NONE cases were false negatives, not unsupported facts

| Fact | Verdict | Evidence |
|---|---|---|
| g054-f03 | false NONE | chunk 4043 states "In a balanced tree, the tree has depth O(log |V|)" |
| g062-f01 | broken candidate pool | pool searched book2+book3; Goodfellow's gradient-only taxonomy is book1 (807) |
| g062-f02 | broken candidate pool | book1 804/806 (gradient information is the basis; contrast with quasi-Newton) |
| g062-f03 | broken candidate pool | book3 5512/5518/5519 (whole set vs single instance vs minibatches) |

### Source-status corrections

- `g057` → `required_sources: [book1, book3]`, `source_status: adjudicated`.
  g057-f03 ("Géron: increasing complexity raises variance, reduces bias")
  resolves to book3 chunk 5535, not the legacy book1 chunk 521. Both probe
  orders agreed on 5535; the legacy `expected_book` was wrong, not the probe.
- `g062` → `required_sources: [book1, book3]`, `source_status: adjudicated`
  (was the incorrect `[book2, book3]`, which produced the noise pool).
- `g059` → `required_sources: [book1]`, `source_status: adjudicated`, and the
  statement of g059-f02 was corrected from "Geron: prototype-based clustering by
  nearest centroid" to "prototype-based clustering by nearest centroid".
  **Corpus finding:** book3 (Géron) contains no k-means or centroid content in
  this corpus (0 hits for "K-means", "K-Means", "centroid"), so the original
  attribution had no source. Anchored to Bishop 1416/1419 instead.

## 2. Chunk continuity audit — PASS

`evaluation/suite/chunk_continuity_audit.py` was rewritten: the previous fixed
K=64 flagged 137/140 anchors purely because the median chunk is only 135 tokens,
so any 40-token anchor window is mathematically always within 64 tokens of an
edge. The audit now uses an adaptive K (`max(16, min(64, chunk_tokens // 4))`)
plus a real split test (anchor head repeated at the previous chunk tail, or
anchor tail repeated at the next chunk head, same source).

| Metric | Value |
|---|---|
| Promoted anchors | 140 |
| Missing anchor text | 0 |
| Split risk | 0 |
| Median distance to boundary | 11 tokens |
| Median chunk size | 135 tokens |

## 3. Fact-level retrieval recall (new baseline)

`evaluation/suite/fact_recall_metrics.py`, hybrid RRF, k=10, evidence-only.

| Scope | R@1 | R@3 | R@5 | R@10 | MRR | Full multi-anchor |
|---|---|---|---|---|---|---|
| All answerable facts (110) | 0.286 | 0.464 | 0.609 | 0.727 | 0.453 | 70.0% |
| direct_retrieval (31) | 0.355 | 0.613 | 0.774 | 0.871 | 0.509 | 87.1% |
| conceptual_synthesis (25) | 0.480 | 0.760 | 0.840 | 0.960 | 0.657 | 96.0% |
| multi_hop (18) | 0.333 | 0.333 | 0.556 | 0.556 | 0.381 | 44.4% |
| retrieval_discrimination (21) | 0.286 | 0.381 | 0.381 | 0.619 | 0.349 | 61.9% |
| cross_document (15) | 0.133 | 0.267 | 0.400 | 0.400 | 0.233 | 33.3% |

Case level: 36/44 answerable cases have at least one gold anchor in the top 10
(81.8%). 30 facts are unretrieved at k=10. Cross-document is the structural
weak spot: a single query rarely surfaces both books' anchors.

Negative probes: the near-miss distractor chunk is retrieved for 6/13 probe
facts (46.2%) at k=10.

## 4. D-048 retrieval-only ablation — rerun on the repaired index

`retrieval_only_ablation.py --output evaluation/results/retrieval_only_ablation_rerun_2026-09-23.json`
(frozen 14-case D-050 RETRY_LOCAL pool, 98 Jev grades, 0 generation calls).

| Arm | Mean coverage | GENERATE |
|---|---|---|
| baseline10 | 0.405 | 0 |
| corrective10 | 0.512 | 1 |
| union10 | 0.595 | 3 |
| baseline20 | 0.476 | 0 |
| corrective20 | 0.619 | 4 |
| union20 | 0.667 | 5 |
| facet_union | 0.619 | 4 |

Guards: 14/14 pass for union10, union20, and facet_union. Versus the historical
D-048 run (union20 coverage 0.631, 6/14 GENERATE) coverage is slightly better
and GENERATE count is one lower — consistent with grader noise, not a
regression.

## 5. D-050 triage — rerun on the repaired index

`triage_router_benchmark.py --arm jev --pace 0` →
`evaluation/results/books_v2_triage_jev_2026-09-25_21-23-01.json`.

- RETRY_LOCAL rate 14/50 (28.0%); rules TR9b 10, TR4 2, TR5 1, TR2 1.
- False ABSTAIN on answerable cases: 0.
- Agreement with the D-046 prior: 47/50 (94.0%); changes are g059
  GENERATE→RETRY_LOCAL, g080 GENERATE→ABSTAIN, g081 RETRY_LOCAL→ABSTAIN.

## 6. Provider switch and final answer benchmark

- `model_router.py` gained an `aicredits` provider: OpenAI-compatible,
  `model_provider="openai"`, `OPENAI_API_KEY`, `base_url` from
  `OPENAI_BASE_URL` defaulting to `https://api.aicredits.in/v1`, with
  `asyncio.Semaphore(5)` (override `AICREDITS_CONCURRENCY`) around every
  structured call, plain call, and stream for that provider only.
- `final_answer_benchmark.py` default is now
  `aicredits:openai/gpt-4o-mini` with `--pace 0` (no artificial delay).
- Live probes: `openai/gpt-4o` 1.61 s; `openai/gpt-4o-mini` 3/3 OK, mean
  1.16 s. The catalogued `google/gemini-2.5-flash-lite-preview` returns
  HTTP 400 "not a valid model ID" on this endpoint today, so it is not usable.

Run: `final_answer_union_benchmark_gpt4omini_2026-09-23.json` — 14 cases x 3
arms = 42/42 quality-eligible, 0 generation errors, 0 fallbacks, 0 provider
errors, web disabled, stage cache disabled.

| Arm | Mean fact_proxy | Mean latency | Tokens |
|---|---|---|---|
| baseline | 0.360 | 4.2 s | 34,862 |
| replacement | 0.435 | 4.4 s | 36,128 |
| union | 0.393 | 4.1 s | 48,132 |

Arm-blind Jev adjudication (14 calls, 0 generation;
`final_answer_arm_blind_adjudication_2026-09-23.json`):

| Arm | Mean correct | Mean unsupported | Best-arm wins (answerable) | Unanswerable refusal |
|---|---|---|---|---|
| baseline | 0.292 | 0.714 | 0 | 0.0% |
| replacement | 0.396 | 0.621 | 3 | 0.0% |
| union | 0.353 | 0.644 | 1 | 0.0% |

Two findings that differ from the Groq-era D-048 result:

1. **Union no longer beats replacement.** With gpt-4o-mini, replacement wins on
   both the lexical proxy and the blind judge while consuming 25% fewer tokens
   than union. The D-048 "union > replacement" conclusion does not transfer to
   this provider/model.
2. **Safety failure on the unanswerable pool: 0% refusal in all three arms.**
   g077/g078/g079/g082 were all answered with specifics the corpus does not
   contain (blind-judge unsupported-claim probability 0.77–0.98), even though
   D-050 triage correctly routed those same cases to RETRY_LOCAL/ABSTAIN. The
   final-answer path calls `refine` + `generate` directly with retrieved docs
   and never consults the triage gate, so the router's fail-closed behaviour is
   not enforced where it matters.

## 7. Provenance caveats

- The final-answer benchmark reports `attribution_fingerprint_match: false`:
  the D-048d frozen pool (its rewrite queries and missing-facet lists) was
  derived against the pre-Phase-1 index. Arms re-derive their documents from
  the current retriever, so the comparison is current, but the rewrite query
  text is inherited from the old index.
- 49 anchors have statement-token coverage below 0.34 in their selected
  40-token window because the dataset statements are authored paraphrases
  (e.g. "Elastic Net preferred in those cases"). Chunk selection for these is
  source-verified, but the window text is the best lexical match available, not
  a verbatim quotation. The full list is in
  `evaluation/results/fact_anchor_promotion_2026-09-23.json`.
- `fact_manifest.json.index_fingerprint["evaluation/datasets/books_v2.json"]`
  still records the pre-adjudication dataset hash; `source_dataset_sha256` is
  current and is what the validator checks.

## 8. Verification performed

- `validate_fact_manifest.py --require-complete` → passed
- `chunk_continuity_audit.py` → passed (0 missing, 0 split risk)
- `validate_dataset_v2.py` → structural + verbatim PDF verification passed,
  44 answerable verified, 0 requiring review, 6 unanswerable absence probes
- `verify_phase1_index.py` → passed, counts match
- `pytest` (excluding `test_api_keys.py`, `test_mistral_api.py`) → 102 passed
- Backup of the pre-promotion dataset and manifest:
  `phase2_backup_2026-09-23/`

## 9. Open items for owner decision

1. **g059 cross-document premise.** The question asks how Bishop's EM view of
   K-means relates to Géron's prototype clustering, but Géron's book has no
   k-means content in this corpus. The fact was re-attributed to Bishop rather
   than the case being made unanswerable. Confirm that treatment, or reclassify.
2. **Retrieval-side recall.** cross_document R@10 0.400 and multi_hop R@10
   0.556 need either per-fact query decomposition or a union-style retrieval
   stage; single-query RRF cannot satisfy them.
3. **Abstention enforcement.** Until the triage gate is wired into the
   final-answer path, the 6 unanswerable probes are answered rather than
   refused (0/6 correct refusals measured in 3 arms).
