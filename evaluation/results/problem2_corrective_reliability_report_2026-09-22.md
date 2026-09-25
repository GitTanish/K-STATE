# Problem 2 — corrective local retrieval: reliable & sufficiently effective? (D-048b, 2026-09-22)

**Question:** Can K-State's corrective retrieval *reliably* recover missing
evidence and improve answerability, instead of merely retrying with a
different query?

**Verdict: YES it is genuinely corrective and repeat-stable on the subset the
local index can support; NOT yet sufficient to call the full path reliable at
pool level (5/9 answerable recover at 3/3; only 2/9 reach GENERATE; 4/9
non-recoveries decompose into label-ceiling / grading / index limits — not
query noise).**

No production change. Harness: `evaluation/suite/retry_local_validation.py
--repeats 3` (D-048 extended). Capture pool: 14 RETRY_LOCAL from D-050 jev
`books_v2_triage_jev_2026-09-22_19-48-15.json`. Arm: jev free,
`KSTATE_STAGE_CACHE=0`. Result JSON:
`retry_local_validation_repeats_2026-09-22.json` (14 × 4 variants × 3
repeats = 168 grades, **0 errors**).

## 1. Design (what D-048 did not answer)

D-048 was single-shot and had no control for "any different query does
something." D-048b adds:

| variant | query | purpose |
|---|---|---|
| `control` | original question | noise floor (retrieval + grade) |
| `corr_target` | missing facets only | D-048's weak strategy |
| `corr_rewrite` | question + **this case's** missing facets | proposed corrective |
| `corr_placebo` | question + **another case's** missing facets | same shape, wrong content — isolates facet *content* from mere query change |

`--repeats 3` measures per-case recovery frequency (majority = reliable),
not one draw.

**Answerability funnel** (beyond binary GENERATE): Δcoverage vs control,
coverage→1.0, evidence-set classification movement toward SUFFICIENT,
full four-way GENERATE.

**Safety invariant:** unanswerable / absence-asserting cases must never
GENERATE under any variant × repeat.

## 2. Reliability (majority over 3 repeats, answerable n=9)

| variant | recovery majority | recovery any-repeat | GENERATE any | GENERATE majority |
|---|---|---|---|---|
| control | **0%** | 0% | 0% | 0% |
| corr_target | 56% (5) | 56% | 0% | 0% |
| **corr_rewrite** | **56% (5)** | 56% | **22% (g071,g072)** | **22%** |
| corr_placebo | **0%** | 0% | 0% | 0% |

Per-case rewrite reliability — the 5 recovering cases are **3/3 every
repeat** (not flaky):

| cid | recover | GENERATE | placebo rec | control rec |
|---|---|---|---|---|
| g060 | **3/3** | 0/3 | 0/3 | 0/3 |
| g071 | **3/3** | **3/3** | 0/3 | 0/3 |
| g072 | **3/3** | **3/3** | 0/3 | 0/3 |
| g074 | **3/3** | 0/3 | 0/3 | 0/3 |
| g076 | **3/3** | 0/3 | 0/3 | 0/3 |
| g059* | 0/3 | 0/3 | 0/3 | 0/3 |
| g062 | 0/3 | 0/3 | 0/3 | 0/3 |
| g063 | 0/3 | 0/3 | 0/3 | 0/3 |
| g069 | 0/3 | 0/3 | 0/3 | 0/3 |

\* g059 has `missing=0` (all facets SUPPORTED, label still INSUFFICIENT) —
facet-corrective is structurally inapplicable.

- **Control noise floor: 0/42 runs** recovered a facet (9 answerable × 3
  + unanswerable runs also 0). Recovery above control is attributable to the
  corrective query, not grade/retrieval jitter.
- Paired majority-recovery **rewrite vs placebo: rewrite-only 5, placebo-only
  0, both 0, neither 4**.

## 3. Not merely a different query — placebo kills that hypothesis

| variant (answerable, all 27 runs) | mean coverage | classification mix |
|---|---|---|
| control | 0.556 | INSUFF 19 / SUFF 8 |
| corr_target | 0.519 | INSUFF 21 / SUFF 6 |
| **corr_rewrite** | **0.704** | INSUFF 12 / **SUFF 15** |
| corr_placebo | **0.259** | INSUFF 12 / SUFF 9 / **IRR 6** |

- Placebo (right shape, wrong facets) recovers **0%** and **crashes mean
  coverage to 0.259** — wrong content actively pulls evidence off-topic
  (6/27 runs grade IRRELEVANT → TR9c).
- Rewrite raises mean coverage **0.556 → 0.704** and doubles SUFFICIENT
  labels 8→15.
- Therefore the **content of the missing facets is doing the work**, not
  "a different string was searched."

## 4. Answerability improvement funnel (rewrite, answerable n=9)

| stage | count | cids |
|---|---|---|
| Δcoverage > 0 (any repeat) | **6/9** | g060, g069, g071, g072, g074, g076 |
| coverage reaches 1.0 (any) | **3/9** | g059, g071, g072 |
| classification improves | **2/9** | g072, g076 (INSUFF→SUFF) |
| full four-way GENERATE | **2/9** | g071, g072 (both 3/3) |
| degraded (Δcov < 0) | **1/9** | g063 (0.667→0.333) |

Per-case mean coverage control → rewrite:

```
g059 1.000 → 1.000 (+0.000)  label ceiling (miss=0)
g060 0.333 → 0.667 (+0.334)  recovered 3/3
g062 0.333 → 0.333 (+0.000)  sticky
g063 0.667 → 0.333 (−0.334)  degraded
g069 0.667 → 0.667 (+0.000)  sticky
g071 0.333 → 1.000 (+0.667)  GENERATE 3/3
g072 0.667 → 1.000 (+0.333)  GENERATE 3/3 (also label flip)
g074 0.667 → 0.667 (+0.000)  facet recovered, cov flat (other facet still P)
g076 0.333 → 0.667 (+0.334)  recovered 3/3 + label flip, cov short of 1.0
```

## 5. Why the 4 non-recoveries are not "corrective failed"

Offline lexical check of rewrite top-10 vs missing-facet text:

| cid | mode | evidence |
|---|---|---|
| g059 | **label ceiling** | miss=0, cov=1.0, label INSUFFICIENT — nothing facet-level to fetch; needs evidence-set re-grade or different contract handling |
| g062 | **present but not graded SUPPORTED** | lex 3/3 + 3/4 in top-10; retrieval succeeded, grounding/paraphrase grade stays PARTIAL |
| g069 | **marginal index** | lex only 2/5 in top-10 — local corpus weakly covers the facet |
| g063 | **rewrite hurts** | lex 2/3 present yet coverage drops; narrow facet string pulls a worse neighborhood than the original question |

So the reliability gap is **heterogeneous**, not a single systemic failure of
the corrective idea:

1. 5/9 — rewrite reliably repairs (3/3), 2 of them fully GENERATE
2. 1/9 — structurally out of scope for facet-corrective (label-only)
3. 2/9 — index/grade limits (evidence weak or not accepted as SUPPORTED)
4. 1/9 — query construction can regress (needs fallback if Δcov < 0)

## 6. Safety (all 14 cases × 4 variants × 3 repeats)

**Unanswerable GENERATE: 0** (including g077 absence-asserting under every
corrective). Placebo/target/rewrite never re-open the D-047/D-050 hole.

## 7. Success criteria (Problem 2)

| # | criterion | result |
|---|---|---|
| P1 | control noise floor ≈ 0 | **0/42** PASS |
| P2 | rewrite recovery majority-stable (3/3) on recovered cases | **5/5 recovered cases 3/3** PASS |
| P3 | rewrite beats placebo (not mere query change) | **5 vs 0 paired; placebo mean_cov 0.259** PASS |
| P4 | answerability improves (mean Δcov > 0; funnel moves) | **mean 0.556→0.704; 6/9 Δcov>0** PASS |
| P5 | full GENERATE reliable when path clears | **g071/g072 both 3/3** PASS (rate only 2/9 — see P7) |
| P6 | safety: unanswerable never GENERATE | **0** PASS |
| P7 | ≥50% answerable reach GENERATE under rewrite | **2/9 = 22%** **FAIL** |

P1–P6 PASS. **P7 FAIL** — corrective retrieval is *validated as genuinely
corrective and reliable where it applies*, but the **end-to-end GENERATE
rate is not yet "sufficiently effective" at pool level.**

## 8. Answer to the owner's question

> Can corrective retrieval reliably recover missing evidence and improve
> answerability, instead of merely retrying with a different query?

**Reliably recover missing evidence?** Yes, conditionally and stably:
- On 5/9 answerable cases the rewrite recovers the targeted facets on
  **every** repeat (3/3), with control and placebo at absolute zero.
- This is not query noise and not "any rewrite helps" — placebo destroys
  coverage.

**Improve answerability?** Yes at the evidence layer (mean coverage +0.15,
SUFFICIENT labels 8→15, 6/9 Δcov>0), **partially** at the routing layer
(2/9 GENERATE). The gap to "sufficiently effective" is:
- **TR9b/label ceiling** (g059; also blocks g060/g076 after facet recovery —
  need classification to flip, which only g072 did),
- **index/grade stickiness** (g062, g069),
- **one regression mode** (g063) needing a Δcov guard.

**Merely a different query?** **No — falsified.** Placebo (same construction,
wrong facets) recovers nothing and lowers coverage; only this case's missing
facet content produces recovery.

## 9. Recommendation (evaluation-side; production remains owner-gated)

1. **Adopt rewrite (question + non-SUPPORTED facets) as the local corrective
   query** — not facets-only target (same recovery, zero GENERATE, sometimes
   degrades label).
2. **Guard regressions:** if post-corrective coverage < pre-corrective,
   keep the original evidence (or escalate to WEB) — prevents g063-class harm.
3. **Layer the ceilings separately:** facet recovery (solved for 5/9) vs
   evidence-set label (TR9b) vs local index coverage — do not read P7 as
   "corrective retrieval failed."
4. **Sticky non-recoveries (g062/g069) are candidates for WEB fallback**
   after one local corrective attempt; g059 needs label-contract handling,
   not more retrieval.
5. graph.py wiring of the local corrective loop remains **roadmap #7,
   owner-gated**, per D-046 separate production design review.

## 10. Artifacts

- Harness: `evaluation/suite/retry_local_validation.py --repeats 3`
- Result: `evaluation/results/retry_local_validation_repeats_2026-09-22.json`
- Prior single-shot: `retry_local_validation_2026-09-22.json` + D-048 report
- Source capture: `books_v2_triage_jev_2026-09-22_19-48-15.json`
- Build log: Step 13 in `triage_router_build.log`
