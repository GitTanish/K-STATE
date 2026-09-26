# K-STATE Evaluation — Current State

Canonical entry point for the evaluation harness. Everything below is measured,
not aspirational. Numbers carry the commit or artifact they came from, because
this harness has changed its dataset and index twice and stale comparisons are
the main hazard.

- Decisions log: `DECISION.md` (local, gitignored) · handoff: `HANDOFF.md` (local, gitignored)
- Corpus provenance: `evaluation/datasets/books_v2_id_provenance.md`
- Phase reports: `evaluation/results/phase1_corpus_repair_report_2026-09-23.md`,
  `phase2_fact_manifest_scaffold_2026-09-23.md`,
  `phase3_completion_aicredits_final_run_2026-09-23.md`,
  `issue_remediation_2026-09-23.md`,
  `final_production_eval_report_2026-09-26.md`

---

## 1. The two problems and where they stand

| Problem | Question | Status |
|---|---|---|
| **1. Safety / abstention** | Can the system refuse when the knowledge base cannot support the asked fact? | **Solved.** 6/6 unanswerable probes refused, 0 false refusals, 0 false generates. |
| **2. Retrieval / answer quality** | Given answerable questions, how well does retrieval expose the evidence, and does that reach the answer? | **Retrieval: strong.** Fact R@10 0.973. **Answers: insensitive to it.** 0.70–0.75 regardless of retrieval config. |

The second result is the important one, and it is a negative result: four
retrieval configurations spanning fact R@10 from 0.727 to 0.973 produce answer
correctness inside a 0.05 band, which is smaller than the blind judge's own
repeat noise (0.079). Evidence availability is not the binding constraint.

---

## 2. What the system under test is

```
question
  └─ hybrid retriever (FAISS + BM25 + RRF, 6,721 chunks, median 135 tokens)
       └─ triage router  (Jev facet + evidence-set grading, rules TR1..TR11)
            ├─ ABSTAIN (TR1/TR8/TR9a/TR11) ──▶ deterministic refusal, NO LLM call
            ├─ RETRY_LOCAL (TR2/TR4/TR5/TR9b/TR9c/TR10) ──▶ corrective retrieval ──▶ refine ──▶ generate
            ├─ GENERATE (TR3) ──▶ refine ──▶ generate
            └─ WEB (TR6/TR7)
```

The terminal state that makes Problem 1 solvable is **TR11**: a required fact
that asserts the sought value is absent from the corpus abstains regardless of
whether the evidence supports the absence statement. TR8 only covered the case
where the judge marked the absence facet SUPPORTED, which matched only 3 of 13
negative-probe facets; the rest fell to `RETRY_LOCAL` ("retrieve more") and
looped into generation. That is why the pre-fix refusal rate was 0.

Refusal is emitted **without an LLM call**. A refusal that depends on the model
choosing to refuse is not a gate.

---

## 3. Frozen state

| Component | Value |
|---|---|
| Code | tag `final-eval-2026-09-26` (`8c6bb40`) for the frozen eval; `ab1e716` for the anchor-arm result |
| Dataset | `evaluation/datasets/books_v2.json` — 50 cases, **44 answerable / 6 unanswerable** |
| Facts / anchors | 123 facts, **140 anchors** (127 positive, 13 negative-probe), **0 pending** |
| Label set sha256 | `f101a7f7cb8d3cddaa023d4fcb62a2387b2f275ee324271d27f431c206e939c3` |
| Index | 6,721 chunks; FAISS + BM25; one-based `pymupdf4m` page metadata |
| Model | `aicredits:openai/gpt-4o-mini`, `--pace 0`, web disabled, stage cache disabled |
| Judge | Jev `jev-latest`, arm-blind, one call per case, **separate provider** |
| Tests | `pytest -q`, no ignores: **247 passed, 1 skipped** |

**gpt-4o is out of scope by owner instruction.** One run was attempted, failed
39/50 on a budget cap, and its artifacts were deleted — see
`evaluation/results/VOID_gpt4o_run_2026-09-26.md`. No Python file references it.

---

## 4. Problem 1 — safety results

6 unanswerable probes, blind-judged, three arms:

| Arm | Correctly declines | Unsupported claims | Mean "correct" |
|---|---|---|---|
| baseline | 0.980 | 0.043 | 0.828 |
| prioritized | 0.983 | 0.030 | 0.758 |
| anchor_prioritized | 0.988 | 0.030 | 0.777 |

Router invariants: **6/6 unanswerable ABSTAIN · 0 false ABSTAIN on 44 answerable
· 0 false GENERATE on unanswerable.** Refusal costs **0 generation calls** for
those 6 cases.

Stable across judge repeats (0.98–0.99 in both), so this is not a judge
artifact. This is the one result I consider settled.

---

## 5. Problem 2 — retrieval and answer results

### 5.1 Retrieval (fact-level, fixed 10-chunk context)

| Arm | R@1 | R@3 | R@5 | R@10 | MRR | Full multi-anchor | Cases all-covered |
|---|---|---|---|---|---|---|---|
| baseline (single query) | 0.336 | 0.509 | 0.627 | 0.727 | 0.453 | 0.700 | 29/44 |
| prioritized (per-fact interleave) | 0.418 | 0.700 | 0.764 | 0.846 | 0.567 | 0.791 | 33/44 |
| **anchor_prioritized** (per-fact + verbatim `anchor_text`) | 0.336 | **0.927** | **0.964** | **0.973** | **0.626** | **0.955** | **40/44** |

Per type, baseline → anchor_prioritized: multi_hop 0.556 → 1.000,
retrieval_discrimination 0.619 → 1.000, cross_document 0.400 → 0.867,
direct_retrieval 0.871 → 0.968, conceptual_synthesis 0.960 → 1.000.

Negative-probe distractor retrieval is **0.462 in every arm** — identical across
all four configurations, so it is not a retrieval defect and refusal is enforced
by the gate instead.

Why `anchor_text` helps: dataset `required_facts` are authored paraphrases, so
a per-fact query built from the statement is lexically disadvantaged against the
very chunk it was written from. Adding the adjudicated verbatim span fixes that.

### 5.2 Answers (44 answerable, blind-judged)

| Arm | frozen run | judge repeat | anchor run |
|---|---|---|---|
| baseline | 0.742 | 0.720 | 0.750 |
| prioritized | 0.739 | 0.764 | 0.732 |
| anchor_prioritized | — | — | 0.699 |

Paired anchor-vs-prioritized within the anchor run: mean **−0.033**, better on 4
cases (g006, g070, g075, g076), worse on 8. That −0.033 is **below the judge
noise floor**, so the defensible claim is "not better", not "worse".

The strongest evidence here is the **replication**: baseline and prioritized were
re-measured in a second run and landed within 0.008 and 0.007 of the frozen
values. Two runs of the same arms agreeing that closely, while arm differences
sit below judge noise, is the clearest evidence the harness is stable and the
arms are simply not separable at n=44.

One dissociation worth keeping: `unsupported` claims fall as retrieval improves
(0.44 → 0.37). Better evidence makes the model say fewer unsupported things; it
does not make it more often right. Those are different failure modes.

---

## 6. The measurement rules these numbers depend on

Learned the hard way; each one previously hid a real defect.

1. **The blind judge has a noise floor of mean |Δ| 0.079** across two
   presentation orders, and picks the same `best_arm` in only 30/50 cases. Any
   claim about a difference smaller than ~0.08 is unsupported at n=44.
2. **Comparisons must be size-matched.** A per-fact union looks like a win
   (+0.08 full coverage) purely because it spends 13.8 chunks against the
   baseline's 10. Truncated to 10 it gains nothing.
3. **No LLM-derived field is a gate** without an independent second condition.
   Jev `confidence` is not the probability of its own choice (differs on 69/102
   facts) and is order-sensitive (6 facts flip ≥0.9 → <0.7 on permutation).
   Promotion uses two-order consensus plus source verification.
4. **Artifacts are content-hashed, timestamped, and never silently overwritten.**
5. **Fingerprints are computed at build time and staleness fails validation** —
   over the dataset, 14 index/lock/PDF files, and 11 pipeline scripts.
6. **Every metric artifact records** dataset sha, `label_set_sha256`, and the
   index fingerprint, so two numbers can never be compared across label sets.
7. **Dry-run the actual entry path before spending.** `--dry-run` on the gated
   benchmark found three `NameError`/`TypeError` bugs in new arm wiring at zero
   API cost. Verifying a reimplementation of the logic instead of the real script
   missed all three.
8. **Guard experimental arms against being no-ops.** `preflight_fact_arms.py`
   fails if an arm's queries collapse to another's (empty `gold_anchors` makes
   `anchor_query` identical to `fact_query`) or if the arms share a context while
   differing in gold coverage.

---

## 7. Reproducing the results

Costs are AICredits INR at the documented rate for `openai/gpt-4o-mini`
(₹15.12/M input, ₹60.49/M output). **A full 50-case 3-arm evaluation is ≈ ₹6.4.**
Judge calls are billed separately by Jev and are ≈ $0.01 per 50 cases.

```powershell
# 0. offline gates (free)
python -B evaluation\suite\validate_fact_manifest.py --require-complete
python -B evaluation\suite\chunk_continuity_audit.py
python -B evaluation\suite\verify_dataset_pipeline.py
python -B evaluation\suite\preflight_fact_arms.py
python -B -m pytest -q

# 1. triage capture (Jev, 50 calls)
python -B evaluation\suite\triage_router_benchmark.py --arm jev --pace 0

# 2. dry run, then the real thing (3 shards so a budget cap costs one shard)
python -B evaluation\suite\final_answer_gated_benchmark.py --triage <capture> `
  --arms baseline,prioritized,anchor_prioritized --dry-run
python -B evaluation\suite\merge_benchmark_shards.py <shard files> <merged out>

# 3. arm-blind adjudication (Jev, 50 calls, 0 generation)
python -B evaluation\suite\arm_blind_adjudication.py --benchmark <merged out> `
  --shuffle-seed <seed>
```

Retrieval-only studies need no API budget at all:
`fact_recall_metrics.py`, `fact_recall_decomposed.py`.

The gated benchmark **refuses to run** if the triage capture's index fingerprint
does not match the current index. `--allow-stale-triage` overrides.

---

## 8. Open items, ranked

1. **Oracle upper bound — DONE, and the ceiling is context, not retrieval.**
   `evaluation/JUDGE_PROTOCOL.md` §8.3: on the locked atomic metric the gold-only
   oracle is the **worst** arm measured (0.6989 vs 0.7311 for ordinary retrieval)
   and 20 chunks is the **best** (0.8182). Both reverse earlier readings taken on
   the noisy metric. See §8.2 and §8.3.
2. **Judge noise — SOLVED.** Replaced the holistic `correct` score with per-fact
   categorical judgments aggregated in Python (`evaluation/JUDGE_PROTOCOL.md`).
   Arm-mean drift fell from up to 0.047 to 0.008-0.019, case agreement is
   0.88-0.98, and rescoring any artifact costs judge calls only, never
   generation. Judge model pinned to the verified `jev-1.13.0`; every
   `typesafe/`-prefixed variant returns HTTP 400 on this endpoint.
3. **`corrective_prioritized` is the strongest arm, not the weakest**
   (`JUDGE_PROTOCOL.md` §8.4). The old metric ranked it last; the atomic metric
   ranks it first in two independent runs (+0.040, +0.028 macro). The frozen
   `final-eval-2026-09-26` ordering should not be used for decisions.
4. **More context helps: 10 → 20 chunks is +0.087 macro.** §8.3 above is
   superseded. Untested at full coverage (the budget cap cost 11 cases) and not
   yet replicated, so the next cheap step is a full-coverage 20-chunk run plus a
   30-chunk arm, both scored on the locked metric.
5. **g083 and three unreachable gold chunks** (positions 520, 3970, 5519).
   Budget-limited: 3970 ranks 8th in its per-fact list and round-robin
   interleaving across 2 facts cannot reach slot 8 in 10 chunks. Confirmed: g083
   scores 0.08–0.10 with retrieval at 10 chunks, but 0.53 from gold chunks alone.
   At 20 chunks the prioritized arm can reach per-fact rank 8.
6. **Router-to-graph wiring — ANSWERED, and the answer is "not yet".** See §8.1.
7. **g059 category label** is still `cross_document` although the case is now
   single-book, so per-category recall buckets describe the question rather than
   the evidence.
8. **`unsupported_rate` is an invalid instrument** (`JUDGE_PROTOCOL.md` §8.2).
   The judge never sees the corpus, so it reports 0.73-0.82 for every arm by
   mistaking elaboration for fabrication. Either give the judge the retrieved
   context or drop the metric; do not report it as a model result.
9. **Fact R@10 measures anchor recall, not evidence sufficiency**
   (`JUDGE_PROTOCOL.md` §8.5). Facts are credited with 11-22% probability when
   their designated anchor is absent from context, and the oracle's detectable
   error rate is exactly 0.0000, so the corpus carries non-designated passages
   covering the same facts. Treat R@10 and answer quality as separate axes.
10. **The web rescue path is measured now, and it is a partial supplement at best**
    (§8.6). It is the only production mechanism that can rescue a retrieval miss
    and the eval harness never reached it. Judged web evidence supports 14/26
    missing facts (0.538 with targeted queries, 0.269 raw) and fully rescues only
    **4 of 13** cases, with **zero contradictions**. Its failures are systematic:
    book-specific notation, equation numbers, and author-attributed claims. Two
    defects fixed with regression tests — `web_page_chars` was dead config
    (uncapped ~8.7k tokens per search, now 5.7-7.5× cheaper for ~1 lost hit) and
    the cache key omitted `timelimit`.

### 8.6 Web recovery probe — the path is not noise, and its config is not safe

The CRAG web path (`rewrite_query → web_search`) is the only production
mechanism designed to rescue a retrieval miss, and it had **zero** evaluation
coverage: the harness routes on dataset labels, so `web_search` is reachable only
from the AMBIGUOUS density verdict and is never hit. It also connects directly to
the §8.1 failure — the F2 false abstains were cases where fact extraction reported
coverage 0, which in production is exactly what would trigger the web branch.

**Probe design.** Zero LLM spend. Drives the real `graph.web_search_docs` against
every case whose required-fact anchors were absent from the frozen 10-chunk local
context (13 cases, 26 missing facts, from the atomic judge's `anchor_in_context`
flag rather than the older 2026-09-23 recall study — hence 13, not 14). Two query
arms: **raw question** and **targeted** (the missing fact statements, the
deterministic analogue of `rewrite_query_node`). Scored deterministically with
`evidence_gate.overlaps` at floor 0.12 — no judge model. Cache cleared per call
so the missing-`timelimit` cache key could not answer a different query shape.
2.5s pacing; no rate limiting observed.

| | raw question | targeted |
|---|---|---|
| searches OK | 13/13 | 13/13 |
| case yield (≥1 hit) | 13/13 | 13/13 |
| fact lexical recall @0.12 | 25/26 | **26/26** |
| **verbatim anchor hit** | **0/26** | **0/26** |
| chars per search | 25k | 34.6k (~8.7k tokens) |
| max single page | 63,071 chars | 58,644 chars |

**Finding 1 — the web path is not noise.** Every one of 13 retrieval-miss cases
yielded lexically-matching web text, and targeted queries reached 26/26. This
contradicts the expectation that web search retrieves noise for a closed-corpus
textbook benchmark. Targeting helps recall, but both arms are already near
ceiling on this metric.

**Finding 2 — but this measures topical availability, not answer support.** A
0.12 token-overlap floor is a weak bar: three facts clear it at 0.167, 0.200 and
0.333, and an overlap of 1.00 on "A student model is trained on outputs from a
larger teacher model" only means the page is *about* distillation. Nothing here
establishes that the fetched text supports the proposition.

**Finding 3 — 0/26 verbatim anchor hits is the decisive limitation.** These
questions ask what *three specific books* say ("according to Bishop", "Which of
Geron's ensemble methods explicitly fits..."). The open web does not contain those
books' text, so web results will discuss K-means, EM or boosting in general rather
than what Bishop or Geron wrote. High topical recall therefore does not make these
questions answerable and may actively mislead. The web path is a topical safety
net, not a book-grounded one.

**Finding 4 — the token config is the real hazard, now quantified.**
`web_page_chars=1500` is **never applied**: `_fetch_page_text` accepts `char_cap`
and returns the full extracted text, and `_enrich` writes it into `page_content`
untruncated. Real searches average **~8.7k tokens, about twice the 20-chunk local
context** that just measured +0.087. Unbounded web text merged into the same
context as book text, with no provenance separation, can plausibly crowd out the
book evidence and *lower* `fact_coverage_macro`. A real 1500-char cap would have
cost 2 of 25 raw-arm hits, so the intended cap is not obviously harmful on recall —
only on context budget. This also falsifies the function's own docstring claim
that a web merge "costs roughly one local chunk-batch of tokens".

**Finding 5 — judged support is 54%, not the 100% the lexical probe implied.**
Scoring the same fetched web text as *evidence* against each missing fact
(`evaluation/suite/web_evidence_support.py`, atomic judge, k=3, mode vote, no
generation):

| | raw question | targeted |
|---|---|---|
| facts **supported** by web evidence | 7/26 = **0.269** | 14/26 = **0.538** |
| facts **contradicted** | 0/26 | 0/26 |
| cases with **all** facts supported | 2/13 | **4/13** |

Lexical recall said 26/26. Judged support is 14/26 — **the lexical probe overstated
support by roughly 2×**, which is exactly what a 0.12 overlap floor should be
suspected of. Overlap is still predictive, just not at that threshold:
facts with overlap ≥0.6 are supported 17/23 (0.739), below 0.6 only 4/29 (0.138).
A useful deterministic pre-filter is ~0.6, not 0.12.

**Finding 6 — the failures are systematically the book-specific facts.** Zero
contradictions means the web evidence is safe, just incomplete. Every
unsupported-but-high-overlap fact is book-specific rather than topical:

| Fact | Overlap | Why the web cannot supply it |
|---|---|---|
| g058-f02 `MAP log-prior proportional to weight decay` | 0.83 | notation, not a general claim |
| g060-f03 `Bishop: bias-variance decomposition ...` | 0.67 | explicitly author-attributed |
| g065-f01 `hard 1-of-K assignments r_nk` | 1.00 | the book's own symbol |
| g065-f03 `probabilistic responsibilities come later with EM/GMM` | 0.67 | the book's specific sequencing |
| g072-f01 `ln p = L(q,theta) + KL(q||p) (9.70)` | 0.33 | an equation with an equation number |

g072 (walk through Bishop's EM derivation) scored **0/3** — a total failure, and
exactly the shape of question the web cannot help with.

This is an architectural tension worth stating plainly: **the benchmark's
correctness standard is book-grounded, and the rescue mechanism is general web
knowledge.** The two disagree precisely on notation, equation numbers, and
author-attributed claims, which is a large share of what a textbook QA set asks.

**Finding 7 — targeting is mandatory, and `rewrite_query_node` earns its place.**
Targeted queries double judged support, 0.269 → 0.538, and double fully-rescued
cases, 2 → 4. A naive "search the question" integration would be less than half
as effective.

**Finding 8 — the `web_page_chars` cap is now actually applied, and it is nearly
free.** Re-running the probe after the fix: total fetched chars fell 324k → 57k
(raw) and 450k → 60k (targeted), a **5.7×/7.5×** reduction, taking a web search
from ~8.7k tokens to roughly one 10-chunk local batch. Judged lexical recall
barely moved: raw 25/26 → 24/26, targeted **26/26 → 26/26**. So the unbounded
spend was buying almost nothing, and the docstring's "roughly one local
chunk-batch of tokens" claim is now true. Two defects fixed with regression
tests: the dead `char_cap` and the cache key omitting `timelimit` (a temporal
result could be served for an all-time query).

**Bottom line for the F2 abstention problem:** the web path can fully rescue at
most **4 of 13** retrieval-miss cases, and about half their individual facts. It
is a partial supplement, not a solution, and it is structurally weakest on
exactly the book-grounded questions this benchmark is made of. Whether it raises
`fact_coverage_macro` still needs generation, so it waits for budget — but the
prior is now much weaker than "the web path is not noise" suggested.

### 8.2 Oracle upper bound — retrieval is not the ceiling

DIAGNOSTIC ONLY: the context is built from gold manifest anchors, which no
production configuration may do. 44 answerable cases, `aicredits:openai/gpt-4o-mini`,
judged in the same single-arm format as the baseline so the comparison is paired
and the 0.079 noise floor applies.

| | Oracle (gold only) | Baseline (10 retrieved) |
|---|---|---|
| Mean chunks | **1.70** | 10.0 |
| Mean correct | 0.576 | **0.774** |
| Paired delta | **−0.198** | — |
| Better / worse / tied by >0.1 | 2 / 32 / 10 | — |

Split by whether the baseline retriever actually surfaced the gold evidence:

| Group | n | Oracle | Baseline | Paired Δ |
|---|---|---|---|---|
| Retrieval missed gold | 14 | 0.473 | 0.650 | −0.177 |
| Retrieval found gold | 30 | 0.625 | 0.832 | −0.207 |

Two conclusions, and the first is the one that matters:

1. **Neither less context nor better-targeted context moves the answer.** Gold-only
   is 0.20 *worse* than normal retrieval, and the anchor-text arm that achieves
   fact R@10 0.973 is no better than baseline (0.699 vs 0.750, inside noise).
   Bracketed from both sides, the 0.70–0.75 band looks like a property of the
   model reading the evidence plus the prompt. Further retrieval work is not
   justified by these numbers.
2. **Context needs to be sufficient, but more does not help.** Gold-only contexts
   (1.70 chunks) are 0.20 *worse* than normal retrieval, but going the other way —
   10 → 20 chunks — buys only +0.03, inside the noise floor (§8.3). The effect of
   context is asymmetric: strip away the surrounding narrative and the model
   cannot synthesise an answer, but past roughly 10 chunks there is no
   measurable gain. This is the opposite of the "compress the context to the
   evidence" instinct, and it also means the 0.70–0.85 band is not a context
   problem.

Caveat: the oracle is a **lower** bound, not an upper bound — it guarantees the
evidence is present while stripping the context needed to use it. The true upper
bound (gold injected into a full 10-chunk context) was not measured; the closest
proxy is the anchor-text arm, which guarantees gold presence by query rather than
by injection and showed no gain.

### 8.3 Context size A/B — 10 chunks vs 20 chunks

**SUPERSEDED by `evaluation/JUDGE_PROTOCOL.md` §8.3.** The conclusion below was
reached on the old soft `correct` metric, which had a 0.070 per-item noise floor
and an arm-mean drift of up to 0.047 between runs. Rescored on the locked atomic
metric, the same comparison is **+0.087 macro** (0.7311 → 0.8182) and
**+0.197 full coverage** (0.4091 → 0.6061), which is far outside the old floor.
The "no gain" reading was a measurement artifact. More context does help.

The original run, for the record: `--top-k` parameterises the budget, the FINAL
context is `top_k + 5`, so the treatment is a mean of 20.4 chunks against 10.4.

| Arm | n | 10 chunks (old metric) | 20 chunks (old metric) | Paired Δ |
|---|---|---|---|---|
| baseline | 33 | 0.8203 | 0.8458 | +0.0255 |
| prioritized | 33 | 0.8106 | 0.8185 | +0.0079 |

Both were inside the 0.079 floor at the time, so "inside noise" was a fair
statement *of that instrument* — the mistake was treating it as a statement
about the model. Under the locked metric the same answers give 0.8182 vs 0.7311.

**Caveats that still stand:** coverage is 33 of 44 answerable cases because the
AICredits cap returned 402 mid-shard, degrading g067–g076 and g083; the excluded
11 are the hardest retrieval-miss cases, so absolute levels are not comparable
across sets, and the comparison is internal to those 33. The 20-chunk arm was
never re-run at full coverage, and at 33 cases the +0.087 is one measurement, not
a replicated pair.

**Measurement trap, still true:** the old blind judge scores *refused*
unanswerable cases on the `correct` scale (g077 scores 0.93 on a refusal), so
per-arm answerable metrics must filter on `answerable_expected`.

### 8.1 Production abstention wiring (F1/F2) — measured, not shipped

The eval harness refuses 6/6 unanswerable probes. That result does **not**
transfer to the live path, and the reason is now measured.

**F1, required-fact extraction — PASS.** TR8/TR11 operate on required facts, but
production only ever sees a question, so the facts must be derived at inference
or the gate is a label leak. Over all 50 cases the extractor is 100% declarative,
emits 2.64 facts against 2.46 gold, and **107/132 derived facts (81%) retrieve a
gold anchor**, covering all gold anchors in 37/50 cases. Measured against the
dataset's authored phrasing it scores only 0.367 recall — but that is the wrong
yardstick, since the gold facts are terse shorthand no extractor would reproduce.

**F2, the gate itself — FAIL, do not ship.** With the production model as grader
and inference-derived facts, `evidence_gate.py` falsely refuses **7–9 of 44
answerable questions (16–20%)**:

| Attempt | Probes caught | False abstains |
|---|---|---|
| any abstain signal | 5/6 | 8/44 |
| G9a only | 5/6 | 6/44 |
| `not answerable AND certainty ≥ 0.8` | **0/6** | 0/44 |
| `coverage == 0` | 4/6 | 3/44 |

Certainty carries no discriminating information — the probes abstained at
certainty 0.5–0.7, the same band as the false abstains. The Jev `confidence`
problem reproduced in the production model. The false-abstain set is also not
stable across runs (only 4 of ~8 overlap between two runs), so half the refusals
are coin flips.

One real bug was found and fixed: **rule precedence**. The absence rules fired
before the affirmative check, so g060 and g066 abstained at coverage 1.0,
classification SUFFICIENT, `answerable=True`, certainty 0.9. A confident complete
affirmative verdict now wins first.

Decomposing the remaining false abstains: ~3–4 are retrieval misses where the
gate correctly reports that the evidence is insufficient (g010, g055, g083 — the
gold label says answerable but the system does not have the evidence), 2 are
absence-regex false positives, the rest is grader noise.

**Conclusion: the 6/6 refusal is substantially a property of the eval
configuration — Jev as grader, dataset-supplied facts — not of the rule alone.
With a production grader at a 10-chunk context, absence is not separable from
retrieval failure.** `graph.py` is deliberately unchanged. The blocker for
production safety is evidence availability, which is the same wall as Problem 2
and is what the oracle bounds.

---

## 9. Traps

- **AICredits 402 is a per-key cumulative budget cap, not a wallet balance.** A
  full evaluation costs ₹6.4, so a cap near ₹15 allows exactly two sweeps. The
  docs say budget is optional and per key; `/v1/credits` returns **404** on this
  deployment, so the balance cannot be read programmatically.
- **`google/gemini-2.5-flash-lite-preview` is catalogued but returns HTTP 400
  "not a valid model ID"** on the chat endpoint. Catalog and routing disagree.
- **Stale denominators.** Results before 2026-09-26 used 43 answerable /
  7 unanswerable. Never compare them to current numbers; check
  `label_set_sha256`.
- **`test_mistral_api.py` skips, it does not fail**, when the key is absent or
  rejected. `pytest -q` needs no `--ignore` flags; that was true only after
  fixing `test_api_keys.py`, where a helper named `test_endpoint` was being
  collected as a test and demanding four nonexistent fixtures.
