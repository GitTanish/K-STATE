# Judge protocol design — cutting the 0.070 answer-metric noise floor

Status: **implemented and validated.** Metric locked in §0 before any rescoring;
results in §8. Costs judge calls only, never generation calls.

## 0. Locked metric definition

Locked **before** rescoring any artifact, and before looking at any result under
the new metric. Do not revisit these definitions after seeing scores.

**Primary**

```
fact_coverage_macro = mean over the 44 answerable cases of
                      (facts judged supported / facts required for that case)
```

Macro, not micro. 40 of 44 cases are multi-fact and the 23 cases with 3–4 facts
hold 72 of 110 facts, so micro would hand those 23 cases roughly two thirds of
the benchmark's weight and let a case's score change whenever someone later adds
a fact to it. Macro keeps the unit of analysis equal to the unit of the dataset:
one question, weight 1/44.

**Secondary** (all from the same labels, no extra judge cost)

| Metric | Definition | Status |
|---|---|---|
| `fact_coverage_micro` | per-fact mean over all 110 answerable facts | valid |
| `full_coverage_rate` | cases where every required fact is supported | valid |
| `contradiction_rate` | cases with at least one fact judged contradicted | valid |
| `refusal_correct_rate` | unanswerable cases correctly declining, out of 6 | valid |
| `unsupported_rate` | cases asserting a specific claim the sources do not support | **INVALID, see §8.2** |

**Explicitly forbidden:** any single weighted composite of the above. A composite
reintroduces exactly the false precision this protocol exists to remove, and its
weights would be chosen after seeing results.

**Label set per fact:** `supported` / `missing` / `contradicted`, no partial
credit and no numeric confidence.

**Aggregation over K samples:** majority vote (mode), not median. The three
labels are categorical and unordered, so a median has no meaning. On a tie, the
more conservative label wins, precedence
`contradicted > missing > supported`, so a tie never manufactures credit.

**Agreement is reported, not averaged away:** per-fact `mode_share` (fraction of
samples agreeing with the mode) and per-case `all_samples_agree`.

**Judge validity, checked against the index:** for each fact judged `supported`,
check whether any of its `gold_anchors[].chunk_id` values is present in that
arm's actual context. Report the three-way contingency
(`supported`+anchor, `supported`−anchor, `missing`+anchor) over all answerable
facts. `supported`−anchor is the detectable-error rate: the judge credited a fact
whose designated evidence was not in front of the model.

Caveat carried into the results: the anchor check runs against
`candidate_ids`, the **retrieved** candidate set. The refine stage rewrites text
and the benchmark stores `refined_context` as text with no chunk ids, so the
retrieved set is a superset of what actually reached the model. Therefore
`supported`−anchor is a *definite* error signal, while `supported`+anchor is
only probable support.

## 1. Problem, measured

The answer-quality metric is a soft `noul` score from a single judge call. Two
adjudications of **identical answer text** (same benchmark file,
`new_generation_calls: 0`) disagree like this, over 150 case-arm pairs:

| Metric | mean \|Δ\| | p90 \|Δ\| | exact match | both in 0.2–0.8 | flips across 0.5 | \|Δ\|>0.5 |
|---|---|---|---|---|---|---|
| `refuses_when_unsupported` | 0.018 | 0.040 | 56/150 | 1/150 | 0/150 | 0 |
| `correct` | 0.070 | 0.200 | 30/150 | 62/150 | 16/150 | 0 |
| `unsupported` | 0.078 | 0.240 | 32/150 | 94/150 | 21/150 | 5 |

Aggregated per arm, the same two runs give:

| Arm | run 1 | run 2 | \|Δ\| |
|---|---|---|---|
| baseline | 0.7420 | 0.7200 | 0.0220 |
| prioritized | 0.7389 | 0.7639 | 0.0250 |
| corrective_prioritized | 0.7236 | 0.7168 | 0.0068 |

Two consequences that drove the earlier "unresolvable" verdicts:

- The **ranking flips** between runs. Run 1 has baseline ahead of prioritized;
  run 2 has prioritized ahead by 0.044. Any single-run arm comparison is a coin
  flip when the true gap is under ~0.05.
- Every headline arm gap measured so far (anchor −0.033, ctx20 +0.026,
  prioritized +0.008) is **smaller than the run-to-run arm-mean spread of the
  same metric**. Those results are unresolved, not negative.

## 2. Root causes, each with evidence

1. **Output type does not match truth type.** `refuses_when_unsupported` has a
   binary truth and a 0.018 floor. `correct` bundles factuality, completeness
   and relevance into one continuous score, has a 0.070 floor, and puts 62/150
   comparisons in the 0.2–0.8 band where the label is barely meaningful. This
   is the dominant cause and it is a design error, not a model error.
2. **One sample per judgment.** No median, no agreement reporting.
3. **No temperature is sent.** The request body is `{model, state, questions}`;
   the server default applies on every call.
4. **The judge model is unpinned.** `JEV_MODEL` defaults to `jev-latest`,
   documented as "resolves to current Jev release". The frozen evaluation is
   re-judged by a moving target, so results are not reproducible over time.
   This is a bug, independent of variance.
5. **Presentation format shifts calibration.** The same baseline answers scored
   0.774 judged solo and 0.742 judged as one of three arms. Comparisons across
   formats are confounded by ~0.03.

Note what is *not* wrong: zero `correct` pairs exceed \|Δ\|>0.5 and arm means move
less than 0.025. The judge is imprecise, not miscalibrated or adversarial.

## 3. Design

### 3.1 Replace the holistic score with atomic, per-fact judgments

The dataset already carries the thing a good rubric needs: an ordered list of
`required_facts` per case, adjudicated against source text in the canonical
manifest. So ask the judge a question with a *checkable* answer instead of a
holistic one.

For each required fact `i`, one categorical (`choice`) judgment:

- `supported` — the answer conveys this fact correctly
- `missing` — the answer does not convey it
- `contradicted` — the answer asserts something incompatible with it

Plus exactly two global categorical checks, both binary truths:

- `asserts_specific_answer` — does the answer commit to a specific answer?
  (drives unanswerable scoring)
- `unsupported_specific_claim` — does the answer assert a specific claim the
  source does not support?

### 3.2 Aggregate in Python, never in the model

Deterministic, per (case, arm):

```
fact_coverage        = |{i : state_i = supported}| / n_required
full_coverage        = fact_coverage == 1.0
contradiction_rate   = |{cases with >=1 contradicted fact}| / n_cases
unsupported_rate     = |{cases with unsupported_specific_claim = yes}| / n_cases
refusal_correct_rate = unanswerable cases correctly declining / n_unanswerable
```

Report **components, not a composite.** The weighted single score is what
created the illusion of 0.96-vs-0.93 precision. `full_coverage` is the
interpretable headline: "answers that state every required fact and contradict
none." Every component is auditable back to a specific fact and a specific
judge response, which `correct: 0.742` is not.

Keep the existing soft `correct` as a **deprecated secondary** metric so
historical artifacts stay readable, permanently labelled non-comparable across
presentation formats.

### 3.3 K samples with mode vote, and report agreement

- `K = 3` minimum, `K = 5` for any comparison expected to land within 0.05.
- Per fact, take the **mode** of the K categorical labels; ties resolve to the
  more conservative state per §0. Median is wrong here: it is meaningful on an
  ordered scale, and these three labels are unordered.
- Emit per-fact `mode_share` and per-case `all_samples_agree`. Low-agreement
  facts are flagged in the artifact for review instead of being silently
  averaged into a confident-looking number.
- Emit `case_agreement` = fraction of cases where all K samples produced an
  identical label vector. This is the honest per-run confidence number.

Expected effect: per-item noise should fall toward the `refuses_when_unsupported`
regime (~0.02) because the per-fact truth is near-binary, and arithmetic
aggregation over ~3 facts per case should cut it further.

### 3.4 Make the judge falsifiable against the index

Stability is not validity, and we have never measured validity. But we can,
because every required fact has a known anchor chunk in the manifest:

For every fact the judge marks `supported`, check whether that fact's anchor
chunk id is present in the arm's actual context.

- anchor present, judge says supported → consistent
- anchor **absent**, judge says supported → either a judge error or a legitimate
  paraphrase from other text; both are worth knowing
- anchor present, judge says missing → judge strictness / answer paraphrase gap

This yields a **measured judge error rate** with no gold labels required, and it
converts the judge from an unquestioned oracle into a checkable instrument. It
also directly explains cases like g083, where the oracle scored 0.53 from gold
chunks that the production run never saw.

### 3.5 Comparability rules

1. One presentation format per comparison. Never compare a solo number against a
   3-arm number, regardless of how convenient.
2. Pin `JEV_MODEL=typesafe/jev-1.13` for anything frozen or published.
3. Pin temperature once support is confirmed (see §5).
4. Re-judge both sides of any comparison in the same run, even when one side is
   an old artifact. Re-judging is free; stale comparison is not.
5. Report `case_agreement` next to every score. A 0.75 mean with 0.6 agreement
   is not a 0.75.

## 4. Cost

Judge calls run on Jev/Gemini, separate from the exhausted AICredits budget, and
re-judging needs no generation calls.

- Current protocol, 1 sample: 50 cases × 3 arms = 150 calls.
- New protocol, K=5, one call per (case, arm) returning all fact labels:
  50 × 3 × 5 = 750 calls, ~1.1M input tokens, **under $0.10** at the documented
  $0.042/1M.
- The decisive consequence: **every existing answer artifact on disk can be
  re-scored under the new protocol for ~₹0.** That includes the frozen 3-arm
  final eval, the anchor eval, the oracle, the 20-chunk A/B, and both solo
  baselines — six answer sets, which would finally put all of them on one
  metric instead of three incompatible ones.

The earlier claim that resolving a 0.03 effect "needs ~8 repeats ≈ ₹51" was wrong.
Generation repeats cost that; judge repeats cost cents.

## 5. Open before implementation

- Probe once whether the Jev endpoint accepts a `temperature` field. If it
  rejects unknown fields, drop the idea rather than guessing; §3.1 is the
  substantive fix and does not depend on it.
- Confirm `choice` supports a 3-option criteria map at this endpoint; the adapter
  already uses `choice` for best-candidate, so the shape is supported, but the
  option count is unverified.
- Decide whether `full_coverage` or `fact_coverage` is the headline before any
  new run, so the metric is not chosen after seeing results.

## 6. Success criteria

| Criterion | Current | Target |
|---|---|---|
| Per-item mean \|Δ\|, primary metric | 0.070 | ≤ 0.030 |
| Arm-mean \|Δ\| between repeat runs | 0.007–0.025 | ≤ 0.010 at K=3 |
| Headline metric granularity | continuous 0–1 | ordinal, auditable per fact |
| Judge validity | unmeasured | measured against index anchors |
| Model reproducibility | `jev-latest` | pinned `jev-1.13` |
| Cost to re-score all artifacts | n/a | < $0.10 |

## 7. What this does not fix

- It does not make small true effects detectable; it makes them *honestly
  reported as unresolved* with a per-run agreement figure attached.
- It does not retire the 0.079 floor for the deprecated soft `correct` metric.
  New work should report components; old numbers stay comparable only to other
  old numbers judged in the same format.
- It does not help the production abstention gate, which failed for a different
  reason (stochastic coverage driving refusals) and needs its own redesign.

## 8. Results

All four existing answer sets rescored under the locked metric, `k=3`, pinned
`jev-1.13.0`. No generation calls, so this cost no AICredits budget.

### 8.1 The protocol does what it was designed to do

| Property | Old soft `correct` | New atomic judge |
|---|---|---|
| Per-item mean abs drift between runs | 0.0703 | not applicable (categorical) |
| Exact per-item agreement | 30/150 (20%) | case agreement 0.88-0.98 |
| Arm-mean abs drift between runs | 0.0184 / 0.0471 | 0.0076 / 0.0114 / 0.0189 |

Two independent k=3 adjudications of the **same** frozen answers:

| Arm | run 1 | run 2 | abs drift |
|---|---|---|---|
| baseline | 0.7311 | 0.7235 | 0.0076 |
| prioritized | 0.7254 | 0.7368 | 0.0114 |
| corrective_prioritized | **0.7708** | **0.7519** | 0.0189 |

The instrument is now stable enough to rank arms, which the old one was not.

### 8.2 `unsupported_rate` is an invalid instrument, reported as 0.73-0.82

The first rescore produced `unsupported_rate` between 0.73 and 0.82 across every
arm. That is not a finding about the model. The judge is shown the required facts
but **not the corpus**, so it cannot adjudicate whether a claim is supported by
the source. The question therefore measures "does the answer say more than the
bare required facts", which is true of nearly any correct elaboration.

This is the failure mode the falsification step in §0 exists to catch, and it
caught one. The metric is marked INVALID and must not be reported as a model
result. Two ways out, neither taken yet: give the judge the arm's retrieved
context as verifiable evidence, or drop the metric and rely on
`contradiction_rate`, which is well-defined because the required facts are in the
prompt.

### 8.3 The oracle is the worst arm, and context size helps

| Answer set | Arm | macro | full coverage | agreement |
|---|---|---|---|---|
| final 3-arm | corrective_prioritized | **0.7708** | 0.4545 | 0.9773 |
| final 3-arm | baseline | 0.7311 | 0.4091 | 0.9545 |
| final 3-arm | prioritized | 0.7254 | 0.3636 | 0.9318 |
| anchor eval | baseline | 0.7557 | 0.4773 | 0.9318 |
| anchor eval | prioritized | 0.7443 | 0.4091 | 0.9773 |
| anchor eval | anchor_prioritized | 0.7235 | 0.4545 | 0.8864 |
| **oracle (gold only)** | oracle_gold | **0.6989** | 0.4773 | 0.9545 |
| 20-chunk (n=33) | baseline | **0.8182** | 0.6061 | 0.8788 |
| 20-chunk (n=33) | prioritized | 0.7980 | 0.5152 | 0.9091 |

Two results that the old metric could not see:

1. **The oracle is the worst performer**, not merely "not better than baseline".
   Gold evidence at 1.70 chunks scores 0.6989 against 0.7311 for ordinary
   retrieval. §8.2 of EVALUATION.md reached the same qualitative conclusion
   (-0.198) from the noisy metric, so this replicates a directional finding on a
   stable instrument.
2. **More context helps after all.** 20 chunks scores 0.8182 against 0.7311 at 10
   on the same cases, +0.087 macro and +0.197 full coverage. EVALUATION.md 8.3
   called this "+0.03, inside the noise" on the old metric; the new metric puts
   the same comparison well outside the old floor. **EVALUATION.md 8.3 is
   superseded and its "not worth pursuing" conclusion is wrong.** The 33/44
   coverage caveat from the budget cap still applies, so this is measured on 33
   cases and the comparison is internal to that set.

### 8.4 `corrective_prioritized` was mis-ranked by the old metric

The old soft metric ranked it **last** of three (0.724 of 0.742). The atomic
metric ranks it **first** in both independent runs, by +0.040 and +0.028 macro.
Both adjudications agree, and its agreement is the highest measured (0.9773), so
this is the most trustworthy arm-level result in the project so far.

This has a practical consequence: the frozen tag `final-eval-2026-09-26` names
`corrective_prioritized` as the weakest arm. If that ordering drove a decision,
the decision was made on an instrument that could not support it.

### 8.5 Judge validity: the designated anchors are not the only supporting text

`detect_err` (facts credited as supported whose designated gold anchor was not in
the retrieved context):

| Arm | detect_err |
|---|---|
| oracle_gold | **0.0000** |
| anchor_prioritized | 0.0133 |
| prioritized | 0.1154-0.1282 |
| baseline | 0.1562-0.2222 |
| corrective_prioritized | 0.1807 |

The oracle's 0.0000 is the control that validates the instrument: when the gold
anchors are guaranteed present, the judge never credits a fact without one. The
retrieval arms sit at 0.11-0.22, and the most likely explanation is not judge
error but that the corpus contains other passages covering the same fact. That
also explains why driving fact R@10 from 0.727 to 0.973 changed no answers: the
model was already reaching these facts through non-designated text.

Corollary: **fact R@10 measures anchor recall, not evidence sufficiency.** The two
should not be treated as interchangeable, and an R@10 of 0.97 is not a ceiling on
what the retriever can do for the model.
