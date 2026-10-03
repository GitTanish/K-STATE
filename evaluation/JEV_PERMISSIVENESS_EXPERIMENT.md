# Jev permissiveness experiment — design review

> **OUTCOME (2026-10-03): the isolation premise below is refuted, and Jev's
> actual value turned out to be somewhere this document never considered.**
>
> 1. **Per-chunk isolation does not work.** `per_chunk_isolation_probe.py`
>    measured 1.0000 → 1.0000 on the four cases in question. State dilution is
>    not the cause; the reader is. (See §"SUPERSEDED" below.)
> 2. **Jev is not usable as a per-chunk *scorer*.** D-043/D-044 already recorded
>    that: permissive, 34/43 certified CORRECT on holistic context.
> 3. **Jev IS usable as a whole-window *answerability* judge.** Reframing from
>    "is this chunk relevant?" to "can this question be answered using ONLY
>    this evidence?" gives **6/6 probes refused, 0 false accepts, 1/44
>    grader-side false abstains** across all 50 cases at INR 0.57. See
>    `EVALUATION.md` §8.12.
>
> The `max`-vs-`any` aggregation debate in §2 below is therefore moot: neither
> aggregation was the problem. Keep this file for the recorded objections — the
> warning that thresholds must not be tuned on the cases being measured is why
> Exp B reports a separation (0.35 / 0.17) instead of a chosen cut.

Status: design under review, NOT implemented. Written before any run, so the
prior objections are on record. Builds on D-043 (isolated claims: 0% false-CORRECT,
61.5% UNSUPPORTED), D-044 (10-chunk holistic: 34/43 certified, 6 false-accepts
where the gold chunk was absent from the top-10), and D-048l (per-chunk citation
exposing g069).

## SUPERSEDED — the core hypothesis is refuted (2026-09-27)

Do not run this design as written. `per_chunk_isolation_probe.py` (₹0,
deterministic, no grading calls) tested the isolation premise directly on the
four cases Jev fails on holistically:

| Held-out | Holistic | Isolated |
|---|---|---|
| g010, g055, g076, g083 | 1.0000 | 1.0000 |

**Mean 1.0000 → 1.0000.** State dilution is not the cause. Every fact on all
four cases is present in the full context, so a grader reading that context
should have found it — and did not. The failure is that the **reader** is
unreliable, not that the **view** is noisy.

Two consequences for this doc:

- The Arm A→D sweep below is measuring a mechanism that does not exist. Its
  result would be a flat curve with no actionable interpretation.
- Objection 1 (thresholds tuned on the measured cases) is now moot but its
  underlying point stands and is *strengthened*: the deterministic proxy scores
  0.9811 dataset-wide while the LLM grader scores far lower on cases where
  evidence is provably present. **Judge reliability, not judge configuration, is
  the binding constraint.** The remaining lever is a more reliable reader —
  tiering, an ensemble, or a deterministic-plus-LLM hybrid — not a different
  context shape.

The proxy also has its own failure mode, which is why it is not a shipped gate:
it misses symbolic facts (`g008` "KL(q||p) >= 0", `g072` "ln p = L(q,theta) +
KL(q||p)"), scoring 0.0 on both.

## Premise accepted

Jev's permissiveness rises with state size, and the 10-chunk ~2,500-token state
gives irrelevant sentences surface area to read as entailment. Plausible, and
consistent with our own observation that the *oracle* arm (1.70 gold chunks)
scored worst of all arms while 20 chunks scored best — the judge and the
generator both behave differently as the state grows.

## Two design problems to fix before running

### 1. The thresholds are chosen on the cases being measured

Arms A/B/C/D pick thresholds (0.82, 0.70, 0.80/0.20, 0.85/0.35) and the primary
metric is the false-accept rate on the **6 gold-absent cases**. Choosing a
threshold on the same cases you then report is fitting to the evaluation set. The
precision of the numbers is the tell: 0.80, 0.82, 0.85 are not values that arrive
from theory.

This is the same failure mode as promoting the +0.03 context effect to a finding
after seeing it. Fix:

- **Report the whole curve, not a point.** Sweep the threshold across its full
  range and plot false-accept rate against true-positive retention. The curve is
  the result; any single threshold is a policy choice read off it.
- If a single operating point is needed, pick it on a **held-out** split, and
  label the reported number as such.
- With 6 false-accept cases, a split leaves ~3 per side. Too thin to tune and
  test separately. So treat this as a **diagnostic of Jev's behaviour**, not a
  calibrated production threshold.

### 2. Arm D confounds two changes

Arm D changes the evaluation unit (1 chunk per call) *and* the aggregation
(`max` over chunks). Those push in opposite directions: state isolation should
reduce false accepts, but `max` over 10 draws is mechanically more permissive than
any single draw. If Arm D underperforms we will not know whether isolation failed
or `max` overrode it.

Split it: **D1 = isolated, accept if any chunk passes** and **D2 = isolated, accept
only if a majority pass.** The delta between them isolates the aggregation rule
from the isolation effect. `max` should be expected to lose to `any`-with-high-bar.

## Answers to the three questions

**1. Full 50-case suite, or a 6+6 pilot?**
Run the **6+6 pilot first**, and make it 8 false-accept-candidates + 8
gold-present, because 6 is too few to see a rate change. The pilot's purpose is
to answer "does state isolation move the false-accept count at all?" — a
mechanism question a 16-case pilot can answer. Only if the pilot shows movement
should the full 50 run for a usable rate. Cost is not the constraint; statistical
thinness is.

**2. Are 10 parallel chunk-level calls per query acceptable?**
Unknown in your deployment, so measure it rather than assume. But note the
experiment and the product are different questions: this is an **offline
evaluation harness**, where 10 calls per case at Jev's price is free. Arm D's
parallel-call cost is therefore acceptable *for the experiment* regardless of the
deployment answer. What the experiment must additionally report is the
**single-call cost of the winning arm**, because that is what production would
pay. If the winner is D1/D2, production inherits 10× calls, and that has to be
priced before adoption, not after.

**3. Linear difference or hard dual thresholds for Arm C?**
**Hard dual thresholds**, and record both raw probabilities so the linear score
can be computed offline afterwards. Reasons: the decision rule is a *policy*, and
policies should be expressible as bounds. A linear difference `P_pos - P_neg` is
unbounded on the negative side, so a strongly-negative `P_pos` with a weakly
positive `P_neg` can still clear a small margin — which is exactly the failure
mode we are trying to eliminate. Also, if complement symmetry does not hold
(`P(Q) + P(¬Q) ≠ 1`, as documented), a difference score silently absorbs the
asymmetry instead of exposing it. Log both, decide on bounds.

## The objection that matters most

**A stricter judge makes F2 worse.** F2 already produces 7–9 false abstains among
44 answerable cases with the current judge. Converting the 6 false-accepts into
rejections adds up to 6 more refusals — against a budget we are already over.
And §8.7 established that 73.4% of failures are generator-side, not retrieval or
coverage failures, so rejecting on weak coverage signals is not where the loss is.

So the experiment must be scored on **both** axes, and the second one is the
binding constraint:

| Metric | Meaning |
|---|---|
| False-accept rate (primary, as proposed) | does permissiveness fall? |
| **False-abstain delta vs F2's 7–9** | **what does it cost us?** |

A configuration that halves false accepts while adding 6 false abstains is a net
loss. Any operating point on the curve must be read against the false-abstain
budget, not in isolation. This also means the curve from objection 1 becomes
essential rather than nice-to-have: it is the only way to see the trade.

## Suggested run order

1. **Free, no Jev calls:** dump the per-fact `noul` scores already recorded in the
   D-044 artifact and plot the false-accept vs true-positive-retention curve
   across the full threshold range. If the curve is already flat in the region of
   interest, the thresholds are not the lever and no experiment is needed.
2. Pilot Arm D1/D2 (isolated) on the 16-case set, against the D-044 control.
3. Only then Arm A/B/C, and only for the regions the curve says matter.

Step 1 is the important one: it may show the whole exercise is unnecessary, and it
costs nothing.
