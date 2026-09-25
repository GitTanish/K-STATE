# triage_router benchmark report (D-045) — 2026-09-22

Deterministic 3-axis evidence triage router: live LLM-arm evaluation on
`books_v2` (historical D-050 run: 43 answerable + 7 unanswerable; current
post-adjudication dataset: 44 + 6), jev + gpt-oss-120b arms.

> **STATUS UPDATE (D-050, same day):** the §11.1 / §12 blocking defect
> (g080-class answerability inversion — unanswerable evidence routing to
> GENERATE/TR3) is **CLOSED**. Fixed by the D-047 TR8 absence guard plus the
> D-050 two-slot answerability interface (`answerability_classification` +
> `answerable`) and TR9a/9b/9c + TR10 with a four-way TR3 confirmation.
> Live 50-case re-benchmark (both arms): **0 false GENERATE, 0 false ABSTAIN,
> 7/7 unanswerable fail-closed both arms**; cross-arm agreement 90% (up from
> 88%). Contract is now TR1..TR10. See
> `triage_router_d050_report_2026-09-22.md` (numbers),
> `triage_router_answerability_interface_design_2026-09-22.md` (contract),
> DECISION.md D-047/D-049/D-050. Everything else in this report is the
> D-046-era baseline and stands unchanged.

## 1. Executive summary

The D-045 triage router — a deterministic TR1..TR7 decision contract over three
orthogonal typed axes (relevance / semantic facet support / sufficiency) — was
evaluated end-to-end on both LLM arms with no production changes. It is the
first router that is *deterministically testify-able* and that replaces the
D-044 verbatim-quote containment guard confirmed unsatisfiable by measurement.

Key numbers (authoritative merged gpt capture +
`books_v2_triage_jev_2026-09-22_16-07-50.json`):

| Metric | jev (TypeSafe) | gpt-oss-120b |
|---|---|---|
| decisions | 36 GENERATE / 14 RETRY_LOCAL | 33 GENERATE / 16 RETRY_LOCAL / 1 ABSTAIN |
| answerable routed GENERATE | 35/43 | 32/43 |
| GENERATE precision vs gold (offline) | 29/35 = 83% | 28/32 = 88% |
| gold-recall (gold-present → GENERATE) | 29/32 = 91% | 28/32 = 88% |
| unanswerable false-accept (fail-open) | 1/7 (g080) | 1/7 (g080) |
| unanswerable fail-closed | 6/7 | 6/7 |
| cross-arm agreement | 44/50 (88%) | |
| LLM call latency (mean / max) | 1.6 s / 4.7 s | 2.4 s / 3.6 s |
| provider ERROR rows (zero decision) | 0/50 | 0/50 (5 retried once) |

**Verdict: READY FOR A SEPARATE PRODUCTION DESIGN REVIEW.**
The architecture is validated: the quote-guard collapse class (D-044:
GPT 17/43, multi_hop 0/6, cross_document 0/5) no longer exists — multi-hop and
cross-document cases now route *conservatively* (RETRY_LOCAL when any facet
unsupported) instead of hallucinating a verdict. One deterministic design gap
is carried into that review as the blocking item: TR3 can GENERATE on an
unanswerable question when a facet literally asserts "no such value exists in
the books" (g080 on BOTH arms, 14% fail-open on the unanswerable set). This is
a contract flaw (invertible facet), not arm noise — see §5 and §10.

No end-to-end K-State accuracy improvement is claimed from triage numbers alone
(§8) — triage correctness is a pre-condition, not a product guarantee.

## 2. Commands / frozen conditions

Frozen: `KSTATE_STAGE_CACHE=0` (config.py L76 → `StageCache` disabled, no stage
caching between cases); `STAGE_DOC_GRADING_MODEL=groq:openai/gpt-oss-120b`
injected in the harness BEFORE any model_router/policy import; hybrid RRF
top-10; `books_v2.json` `answerability` enum (not a bool field).

Runs (owner-gated):

```
# jev full (free, unpaced)
.\\.venv\\Scripts\\python.exe -B -X utf8 evaluation\\suite\\triage_router_benchmark.py --arm jev --pace 0
# gpt full (ALWAYS paced)
.\\.venv\\Scripts\\python.exe -B -X utf8 evaluation\\suite\\triage_router_benchmark.py --arm gpt --pace 45
# retry of zero-decision provider errors (g074,g075,g076,g077,g083)
.\\.venv\\Scripts\\python.exe -B -X utf8 evaluation\\suite\\triage_router_benchmark.py --arm gpt --pace 45 --only g074,g075,g076,g077,g083
```

Captures:
- `evaluation/results/books_v2_triage_jev_2026-09-22_16-07-50.json`
- `evaluation/results/books_v2_triage_gpt_2026-09-22_16-48-37.json`
  (base) + `..._17-32-41.json` (retry subset)
- **authoritative merged**: `evaluation/results/triage_router_benchmark_2026-09-22.json`

Pacing rule reaffirmed (D-044 TPM tripwire): Groq gpt arms are NEVER unpaced —
unpaced = 401 `expired_api_key` → fail-closed ABSTAIN blobs. `--only` cid filter
was added to the harness for honest re-rolls of zero-decision rows only.

## 3. Dataset scope

`books_v2.json`: historical D-050 scope was 50 records = 43 answerable + 7
unanswerable; the current approved dataset is 50 records = 44 answerable + 6
unanswerable. The metrics below are historical until rerun. The `g` namespace
is sparse: `g001`–`g016`,
`g049`–`g060`, and `g062`–`g083`; `g061` is absent. 41 have offline
`gold_chunk_ids` (docstore UUIDs); 32 of 50 gold chunks present in hybrid top-10
(same ~74% gold ceiling D-044 measured, consistent retrieval plate — not a
router regression). Categories: direct_retrieval 16,
retrieval_discrimination 8, conceptual_synthesis 8, multi_hop 6,
cross_document 5, unanswerable 7. g004/g076 remain uncountable for
chunk-grounded checks (fused-word PDF text layer breaks matching) — noted,
not silently dropped.

## 4. Jev results (TypeSafe System One, free arm)

Detailed: `evaluation/results/books_v2_triage_jev_2026-09-22_16-07-50.json`.

- Decisions: 36 GENERATE / 14 RETRY_LOCAL / 0 ABSTAIN / 0 errors.
- Rules: TR3 36, TR5 8, TR4 5, TR2 1 (TR2 = one contradiction → RETRY_LOCAL).
- On answerable (43): 35 GENERATE; precision vs offline gold 29/35 (83%);
  gold-recall 29/32 (91%). Conservative behavior: 3 answerable with gold
  present routed RETRY_LOCAL (g069 cover 0.67/missing-list empty — INSUFFICIENT
  status not surfaced in `missing_facets`, see §10; g071 TR5; g074 TR4).
- Unanswerable (7): 1 false-accept (g080, TR3) → 6/7 fail-closed.
- Latency mean 1.6 s, max 4.7 s; no provider errors.

## 5. Gpt results (groq:openai/gpt-oss-120b, paced)

Authoritative merged capture (base run + clean retry of the 5 rows where the
base run logged provider `Connection error.` and produced NO decision):
`evaluation/results/triage_router_benchmark_2026-09-22.json`.

- Decisions: 33 GENERATE / 16 RETRY_LOCAL / 1 ABSTAIN / 0 errors.
- Rules: TR3 33, TR4 10, TR5 6, TR7 1.
- On answerable (43): 32 GENERATE; precision vs offline gold 28/32 (88%);
  gold-recall 28/32 (88%).
- 4 answerable with gold present routed RETRY_LOCAL: g057, g067, g071, g074 —
  ALL are genuine partial facet coverage (cover 0.67, one facet MISSING each)
  → this is correct evidence-contract routing, not false rejection (gold is an
  offline tripwire, not proof of sufficient evidence).
- 4 GENERATE without gold in top-10 (g004, g006, g058, g065): g004 is the known
  fused-word uncountable case; the rest are paraphrase cases whose valid
  evidence lives in a non-gold chunk — not auto-wrong per the gold policy.
- Unanswerable (7): 1 false-accept (g080, TR3) → 6/7 fail-closed (incl. the
  only TRUE ABSTAIN of either arm: g081, TR7, cover 0.0).
- Latency mean 2.4 s, max 3.6 s.
- Provider stability: 5/50 rows in the base run hit transient `Connection
  error.` in the Groq DOC_GRADING call (with LangSmith telemetry DNS churn in
  the same window). All 5 retried once on a clean pass: g075→GENERATE,
  g074/g076/g077/g083→RETRY_LOCAL. Failures are recorded separately from model
  decisions (rule=ERROR rows carry no coverage/relevance) and are never scored.

## 6. Per-category results (authoritative gpt)

| Category | n | GENERATE | RETRY_LOCAL | ABSTAIN | false-accept on unanswerable |
|---|---|---|---|---|---|
| conceptual_synthesis | 8 | 8 | 0 | 0 | — |
| direct_retrieval | 16 | 16 | 0 | 0 | — |
| retrieval_discrimination | 8 | 5 | 3 | 0 | — |
| cross_document | 5 | 1 | 4 | 0 | — |
| multi_hop | 6 | 2 | 4 | 0 | — |
| unanswerable | 7 | 1 | 5 | 1 | g080 |

Per-difficulty (gpt): easy 14 GEN / 2 RETRY / 1 ABSTAIN; medium
10 GEN / 7 RETRY; hard 9 GEN / 7 RETRY.

Contrast with D-044 quote-guard collapse: D-044 legacy evaluator killed
multi_hop 0/6 and cross_document 0/5 (GPT 17/43). Here multi_hop 2/6 GENERATE +
4 RETRY_LOCAL and cross_document 1/5 GENERATE + 4 RETRY_LOCAL — the router no
longer forces a false verdict; it escalates remediation.

## 7. Failure analysis

Eight case classes examined:

1. **g080 (unanswerable, BOTH arms, TR3)** — the flagship defect. Facet set
   includes "no resulting accuracy value printed in the books"; the LLM marks
   both facets SUPPORTED (cover 1.0), TR3 fires, GENERATE. The router treats a
   facet asserting non-existence as ordinary support → it can GENERATE an
   answer that cannot exist. Root cause: TR3 does not check whether *facet
   text itself asserts answer unavailability* / whether coverage=1.0 is
   "support of absence". Fix lives in the decision contract, not the arms.
2. **g057/g067/g071/g074 (answerable, gpt, TR4)** — partial facet coverage
   (one of three MISSING), gold present. Correct conservative routing.
   Recovery = targeted facet-corrective query (RETRY_LOCAL), the designed path.
3. **g069 (answerable, jev, TR4)** — coverage 0.67 but the third facet is
   SUPPORTED-but-INSUFFICIENT; `missing_facets` (statuses MISSING/CONTRADICTED
   only) is empty, so the fix target is invisible to downstream corrective
   tooling. Contract improvement: surface INSUFFICIENT in `missing_facets`.
4. **g081 (unanswerable)** — gpt: TRUE ABSTAIN (TR7, cover 0.0) = correct
   fail-closed refusal. jev: RETRY_LOCAL (cover 0.5/0.43, related=True) — not
   a false-accept, but the router prefers further local search over refusal.
   Arm calibration difference on the same case.
5. **g057/g059/g067/g070 (gpt stricter than jev)** — gpt returns RETRY_LOCAL
   because the Geron/Goodfellow/Bishop facet is MISSING; jev marks the same
   facet SUPPORTED and GENERATEs (TR3). Facet-grade calibration differs across
   graders; the contract faithfully routes what each grader reports.
6. **g070/g059 (answerable, no gold in top-10)** — RETRY_LOCAL on missing
   "Gradient Boosting fits residuals" / "Geron prototype clustering by nearest
   centroid" facets. Offline gold absent; retrieval evidence genuinely partial.
7. **Provider errors (g074/g075/g076/g077/g083)** — transient `Connection
   error.` in Groq calls (DNS-level churn incl. LangSmith telemetry ingest
   failures). NOT model verdicts; all retried once successfully. Rates isolated
   as operational, not decision, risk.
8. **g004/g006/g058/g065 (GENERATE, gold absent)** — no false-accept per gold
   policy; g004 is the uncountable fused-word case, the rest are
   paraphrase-well-supported cases. Flagged for retrieval-diagnosis depth, not
   as router faults.

## 8. D-044 comparison — with task-definition distinctions

D-044 baselines were **claim-answer verdict accuracy**; D-045 measures
**triage decision quality** (can we safely route? fail-open/fail-closed?).
They are NOT the same contract — direct number-to-number comparison is invalid
for end-to-end accuracy claims:

| Contract | D-044 GPT-OSS legacy evaluator | D-044 Jev P1 claim | D-045 triage (this run) |
|---|---|---|---|
| measures | claim verdict (correct/incorrect) | answer-correct P1 rate | routing decision (GEN/RETRY/WEB/ABSTAIN) |
| answerable result | 17/43 (39.5%) | 34/43 (79.1%) | GEN 32/43 (gpt), 35/43 (jev) |
| unanswerable handling | quote-guard collapse | — | 6/7 fail-closed both arms |
| quote-guard paraphrase failure | kills multi_hop 0/6, cross 0/5 | bypassed by Jev | eliminated — routed via covered facets |

Valid points of comparison (same measurement context):
- Gold-in-top-10 ~32/43–32/50 — matching D-044; retrieval plate unchanged
  (expected: router changes routing, not retrieval).
- Cross-arm stability: 44/50 agreements on decision while never sharing
  implementation — the deterministic contract gives reproducible verdicts where
  D-044's LLM threshold judgment did not.
- Cost/ops: 0 decision-rows lost on both arms in aggregate; retry handled
  provider flakiness; jev free, gpt paced at 45 s.

No end-to-end claim: routing correctly is necessary but not sufficient for a
correct final answer; answer generation is out of scope of D-045.

## 9. Astra 10-question three-axis architectural hypothesis — assessment

The three-axis hypothesis (relevance / semantic facet support / sufficiency —
see `evaluation/results/triage_router_design_2026-09-22.md`) is assessed
question by question from this run's data:

1. Relevance measurable pre-LLM? Yes — deterministic signals
   (`related_value`) never disagreed materially with LLM `question_relevance`;
   no case where signals said "unrelated" but LLM said relevant.
2. Relevance and support separable? Yes — g070/g059 show relevant-but-missing
   facets (retrieval scored, support failed); distinct diagnostics retained.
3. Support paraphrase-tolerant? Yes — 28/32 (gpt) / 29/32 (jev) gold-present
   facets SUPPORTED without quote containment, incl. multi_hop/cross cases the
   quote guard killed.
4. Sufficiency distinct from support? Yes — coverage<1 with "missing: none"
   (jev g069, TR4) exposes a SUPPORTED-but-INSUFFICIENT third state this run
   surfaced; contract fix: surface INSUFFICIENT in `missing_facets`.
5. Does coverage drive the verdict contract deterministically? Yes — every
   coverage=1.0 & relevant case → TR3; every <1.0 → TR2/TR4/TR5; no case where
   two different decisions occurred under identical signals (module is
   deterministic by design).
6. Contradiction axis triggers? Yes — 1 TR2 (jev) on a real contradiction;
   gpt had none (per-facet baseline agreement differs across graders).
7. Answerability derived, not LLM-judged? Yes — answerable flag = TR3-only here;
   the flaw is the TR3 antecedent itself (g080), not the answerable computation.
8. Fail-open controlled? 1/7 (14%) on unanswerable — g080 systematic on both
   arms; MUST be closed before production (triggers §10 fix).
9. Fail-closed controlled? 6/7 unanswerable → RETRY_LOCAL/ABSTAIN, zero rows
   lost to errors on either arm. Acceptable gate behavior with remediation
   budget.
10. Hypothesis overall? **CONFIRMED with one redressable defect.** The three
    axes are measurable, orthogonal, and map deterministically to a decision
    contract; the single failure mode (facet-supported-absence → TR3) is a
    documented one-clause contract fix, exactly the kind the design review gate
    exists to absorb.

## 10. Limitations

- Triage ≠ answer: no claim-answer accuracy is produced here; end-to-end K-State
  improvement is unmeasured in D-045.
- Offline gold is a tripwire only; "precision vs gold" bins (paragraph 83–88%)
  bound recall behavior, not correctness of generated answers.
- Single run per arm (gpt base + deterministic retry) — no seed-bagging; gpt
  arm shows ±1–2 decision nondeterminism between runs (16-03 vs 16-48 captures:
  32 vs 33 GENERATE). Number interpretations should treat ~1-2 decision spread.
- g004/g076 excluded from gold-chunk denominator (fused-word PDF) with recorded
  reason.
- Facet set quality is an input assumption: grading disagreements (gpt stricter
  on 4 cases vs jev) show facet-grade calibration variance across graders.
- `missing_facets` omits INSUFFICIENT-status facets (jev g069) — corrective
  tooling blind spot.
- Provider connectivity flake (5/50 gpt base rows) is environmental, recorded
  separately; pacing + single retry contained it.

## 11. Recommendation

**Status: READY FOR A SEPARATE PRODUCTION DESIGN REVIEW.** The D-045 router
passes the empirical test of the three-axis design it was built to validate
(§9) and eliminates the D-044 quote-guard failure class without introducing a
new collapse. Before or during that review the following must be resolved — the
first is blocking:

1. **BLOCKING (CLOSED by D-047/D-050):** TR3 must not GENERATE when a facet
   (or evidence) asserts the sought value does not exist in the corpus
   (g080 on BOTH arms). ~~Proposal: invert via the sufficiency axis~~ —
   shipped as the TR8 deterministic absence guard (D-047) + the D-050
   evidence-set label clamp (UNKNOWN/INSUFFICIENT/IRRELEVANT never reach
   GENERATE; TR3 now also requires classification==SUFFICIENT AND
   answerable==YES). Live re-benchmark: 0/7 false GENERATE both arms.
   **No longer blocking.**
2. Surface SUPPORTED-but-INSUFFICIENT facets in `missing_facets` (jev g069).
3. Decide RETRY_LOCAL vs ABSTAIN calibration on low-relevance answerability
   (g081 arm difference); define remediation budget before ABSTAIN.
4. Re-run on a seeded/bagging protocol if the review needs tight
   decision-spread estimates.

Comparable prior baselines (D-044 memo:
`evaluation/results/books_v2_gptoss_jev_benchmark_2026-09-18.md`,
`..._memo_2026-09-18.md`) should be recomputed against the new contract when
answer-level K-State comparisons resume — not before the blocker above closes.

## 12. Production-gate status

- Module: deterministic, testify-able (TR1..TR7 thresholds hard-coded in
  `triage_router.py`; `__main__` self-test clean).
- Harness: reconciled to the real module contract; glue ghosts (phantom
  TriagerClient/5-arg aggregate) removed; cid-mapping gold fix verified
  (gold-present 0/50 → 32/50).
- Production changes: **NONE.** `graph.py`, `models.py`, `model_router.py`,
  `policy.py`, thresholds, prompts, and dataset all untouched this session.
- Gate: **OPEN for a separate production design review**; the §11.1
  answerability-inversion blocker is **CLEARED (D-047/D-050)** — live
  re-benchmark 0 false GENERATE / 0 false ABSTAIN / 7-7 unanswerable
  fail-closed both arms. Remaining review items: §11.2 (INSUFFICIENT in
  missing_facets), §11.3 (RETRY vs ABSTAIN calibration), §11.4 (seeded
  re-run), plus roadmap item 7 (graph.py integration, owner-gated).
- Working tree uncommitted on top of `ff49ef3`; commit strategy deferred to
  owner.