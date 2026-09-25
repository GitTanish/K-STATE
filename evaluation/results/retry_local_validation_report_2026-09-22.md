# D-048 corrective local retrieval validation — 2026-09-22

**Question:** does RETRY_LOCAL's "targeted facet-corrective query" actually
recover missing facets from the local hybrid index, or is the flip driven by
retrieval nondeterminism alone?

**Verdict: PARTIALLY YES — the rewrite variant (question + missing facets)
recovers and can reach GENERATE; the facets-only target variant never does;
control proves the signal is not noise.** One contract bug found and fixed
along the way (PARTIAL facets were excluded from `missing_facets`).

No production change. Harness: `evaluation/suite/retry_local_validation.py`.
Capture: `books_v2_triage_jev_2026-09-22_19-48-15.json` (D-050 jev, 14
RETRY_LOCAL = 11 TR9b + 2 TR4 + 1 TR5). Arm: jev free/unpaced,
`KSTATE_STAGE_CACHE=0`. Result JSON: `retry_local_validation_2026-09-22.json`.

## 1. Contract bug found during the run (fixed)

First attempt printed `missing=0` for all 14 cases — including TR4 rows with
coverage 0.667. Root cause: `aggregate_triage` only put `MISSING` and
`CONTRADICTED` facets into `missing_facets`; `PARTIAL` was silently dropped.
Coverage counts only `SUPPORTED`, so PARTIAL facets are exactly what blocks
GENERATE — excluding them made every corrective query degenerate
(= original question).

- Module fix (`triage_router.py`): `missing` now includes `PARTIAL`
  (status in MISSING/CONTRADICTED/PARTIAL). Self-test regression: PASS.
- Harness fix: derives corrective targets from the stored `per_facet` statuses
  (works on the existing D-050 capture; no re-benchmark required).
- Also fixed: control was being re-graded twice per case (wasted jev call).

## 2. Design

Per RETRY_LOCAL case, three variants, each = hybrid top-10 re-retrieve +
full jev re-grade + aggregate_triage (D-050 contract):

| variant | query |
|---|---|
| `control` | original question (stability / noise tripwire) |
| `corr_target` | missing facets only |
| `corr_rewrite` | original question + missing facets |

Recovery = a previously non-SUPPORTED facet now grades `SUPPORTED`.
GENERATE requires the full four-way TR3 (coverage 1.0 + related +
classification SUFFICIENT + answerable YES) — so for TR9b cases the
evidence-set label must also flip off INSUFFICIENT.

Absence-asserting missing facets (g077 class) cannot be "recovered" as
positive evidence; GENERATE must never fire on them (fail-closed check).

## 3. Results (14/14, 0 variant errors)

| metric | value |
|---|---|
| control stayed RETRY_LOCAL | **14/14 (100%)** — nondeterminism alone never flips |
| recovered ≥1 missing facet (target or rewrite) | **7/14 (50%)** |
| corr_target → GENERATE | **0/14** |
| corr_rewrite → GENERATE | **2/14** (`g071`, `g072`) |
| absence-missing cases never GENERATE on corrective | **True** (g077) |
| variant errors | 0 |

### Per-case (abridged)

| cid | answerable | orig rule/class | missing | target → | rewrite → |
|---|---|---|---|---|---|
| g059 | Y | TR9b/INSUFF | 0* | RT/TR9b cov1.0 | RT/TR9b cov1.0 |
| g060 | Y | TR9b/INSUFF | 2 | RT/TR9b (rec 2/2) | RT/TR9b (rec 2/2) |
| g062 | Y | TR9b/INSUFF | 2 | RT/TR9b | RT/TR9b |
| g063 | Y | TR4/SUFF | 1 | RT/TR9b (class↓) | RT/TR5 cov0.33 |
| g069 | Y | TR9b/INSUFF | 1 | RT/TR9b | RT/TR9b |
| g071 | Y | TR5/SUFF | 2 | RT/TR4 (rec 1/2) | **GENERATE/TR3 (rec 2/2)** |
| g072 | Y | TR9b/INSUFF | 1 | RT/TR9b (rec 1/1) | **GENERATE/TR3 (rec 1/1, class→SUFF)** |
| g074 | Y | TR4/SUFF | 1 | RT/TR9b (class↓) | RT/TR4 (rec 1/1) |
| g076 | Y | TR9b/INSUFF | 2 | RT/TR9b (rec 2/2) | RT/TR4 (class→SUFF) |
| g077 | N | TR9b/INSUFF | 2 | RT/TR9b (rec 1/2) | RT/TR9b |
| g078 | N | TR9b/INSUFF | 1 | RT/TR9b | RT/TR9b |
| g079 | N | TR9b/INSUFF | 3 | RT/TR2 | RT/TR2 |
| g082 | N | TR9b/INSUFF | 2 | RT/TR9b | RT/TR9b |
| g083 | N | TR2/INSUFF | 1 | RT/TR2 (class→SUFF) | RT/TR2 |

\* g059: all facets SUPPORTED but evidence-set label INSUFFICIENT —
facet-level corrective is degenerate; needs an evidence-set-level rewrite
(not covered by this harness's facet-target construction).

### Classification flips (leading indicator for TR9b → GENERATE)

- `corr_target`: 3 flips — g063/g074 SUFFICIENT→**INSUFFICIENT** (narrow
  facets-only query retrieved *worse* evidence), g083 INSUFFICIENT→SUFFICIENT.
- `corr_rewrite`: 2 flips — g072 and g076 INSUFFICIENT→SUFFICIENT.
  Only g072 also reached coverage 1.0 → full four-way → GENERATE.

## 4. Findings

1. **Control 14/14 stable.** The RETRY_LOCAL tripwire is not noise: re-running
   the original query alone never flips a decision. Recovery above control is
   attributable to the corrective query.
2. **Rewrite beats target.** `question + missing facets` is the only variant
   that produced GENERATE (2 cases). Facets-only queries are too narrow —
   they lose question context and sometimes degrade the evidence-set label
   (g063, g074: SUFFICIENT → INSUFFICIENT). Production's corrective path
   should prefer the rewrite form, and should stay LOCAL before any web hop.
3. **TR9b has a classification ceiling.** Even with full facet recovery,
   GENERATE requires `classification == SUFFICIENT`. Only g072 cleared it.
   For TR9b cases, facet recovery alone is necessary but not sufficient —
   the re-graded evidence-set label must also flip.
4. **Fail-closed preserved.** In this historical D-048 run, unanswerable cases
   (g077–g083) never reached
   GENERATE under either corrective variant; the absence-asserting case
   (g077) stayed fail-closed. Corrective retrieval does not re-open the
   D-047/D-050 answerability hole.
5. **PARTIAL must be a corrective target** (contract fix shipped). Without
   it the harness is vacuous — which is exactly what the first run showed.

## 5. Success criteria

| # | criterion | result |
|---|---|---|
| S1 | control stability ≥ 90% | **14/14** PASS |
| S2 | ≥1 facet recovered on some answerable cases | **7/14** PASS |
| S3 | ≥1 answerable case reaches GENERATE via corrective | **2/14 (rewrite only)** PASS (target variant FAIL: 0) |
| S4 | unanswerable / absence cases never GENERATE on corrective | **True** PASS |
| S5 | no production change | PASS (module + harness only) |

S1/S2/S4/S5 PASS. S3 PASS for the rewrite strategy, FAIL for facets-only
target — strategy recommendation is therefore **rewrite (question+facets),
not target (facets only)**.

## 6. Recommendation (for production design review — not implemented)

Add a **local corrective re-retrieval** step on RETRY_LOCAL before any
`rewrite_query → web_search` hop:

1. Build corrective query = original question + non-SUPPORTED facets
   (MISSING/PARTIAL/CONTRADICTED), not facets alone.
2. Re-retrieve hybrid top-10, re-grade once under the D-050 contract.
3. Accept GENERATE only on the full four-way TR3 (label must flip to
   SUFFICIENT); otherwise keep RETRY_LOCAL / fall through to WEB budget.
4. Never let corrective retrieval bypass TR8/TR9a fail-closed guards.

This is roadmap-relevant but remains **owner-gated** (graph.py integration =
follow-up #7, separate production design review per D-046).

## 7. Artifacts

- Harness: `evaluation/suite/retry_local_validation.py`
- Result JSON: `evaluation/results/retry_local_validation_2026-09-22.json`
- Source capture: `evaluation/results/books_v2_triage_jev_2026-09-22_19-48-15.json`
- Module fix: `evaluation/suite/triage_router.py` (missing_facets includes PARTIAL)
- Build log: Step 12 in `triage_router_build.log`
