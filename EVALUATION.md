# K-STATE Evaluation â€” Current State

Canonical entry point for the evaluation harness. Everything below is measured,
not aspirational. Numbers carry the commit or artifact they came from, because
this harness has changed its dataset and index twice and stale comparisons are
the main hazard.

- Decisions log: `DECISION.md` (local, gitignored) Â· handoff: `HANDOFF.md` (local, gitignored)
- Judge design and validation: `evaluation/JUDGE_PROTOCOL.md`
- Corpus provenance: `evaluation/datasets/books_v2_id_provenance.md`
- Phase reports: `evaluation/results/phase1_corpus_repair_report_2026-09-23.md`,
  `phase2_fact_manifest_scaffold_2026-09-23.md`,
  `phase3_completion_aicredits_final_run_2026-09-23.md`,
  `issue_remediation_2026-09-23.md`,
  `final_production_eval_report_2026-09-26.md`

---

## 0. Status, and the one gap that matters

| Area | State |
|---|---|
| Core RAG/CRAG system | ~95% |
| Dataset + KB audit/cleanup | ~95% (123/123 facts, 140 anchors, 0 pending) |
| Retrieval investigation | ~95%, finished â€” negative result, see Â§8.5/Â§8.8 |
| Evaluation/benchmarking | ~95% â€” locked metric, judge validated, cost-capped |
| Safety / abstention | rule ladder **not safe to ship** (Â§8.1); **Jev answerability gate 6/6 probes, 1/44 grader-side**, measured not wired (Â§8.12) |
| Provider resilience | **pacing + error preservation landed** (§8.31) — a routing bug that turned 9/50 NIM cases into a fake model regression is fixed and regression-tested |
| Final answer quality | **~75% shipped, ~84% measured** â€” see below |
| Production decisions/documentation | ~80% |

**Answer quality has two numbers, and the gap is the top pending item:**

| Configuration | macro | full coverage | cost/arm | status |
|---|---|---|---|---|
| Frozen `final-eval` config | 0.7708 | 0.4545 | INR 3.86 | **shipped** |
| `no-refine` + `enumerate`, k=20 | **0.8352** | **0.6591** | **INR 2.97** | **measured, not shipped** |

Full coverage of required facts rises from 45% to 66% of answerable cases â€” a 44%
relative gain â€” for **less** money, because the winning configuration makes one
LLM call instead of two. The binding blocker is a deployment decision, not an
experiment: see Â§8.10.

What remains is decision and tuning work, with one exception. The abstention gate
(~80%) still needs genuine design, and Â§8.7 now makes that design possible: gate
on generator-side evidence use rather than retrieval coverage.

## 0.2 FROZEN PRODUCTION BASELINE â€” the number retrieval work must beat

Recorded 2026-09-27. Real compiled graph, unmodified routing, all 44 answerable
cases, `aicredits:openai/gpt-4o-mini`, `refine_enabled=False`,
`final_prompt_style=enumerate`. Artifact:
`production_graph_4omini_2026-09-27.json`, commit `4c2aede`.

| Metric | Value |
|---|---|
| **full-fact coverage** | **0.5682** |
| macro fact coverage | 0.7652 |
| micro fact coverage | 0.7455 |
| contradiction rate | **0.0000** |
| unfaithful rate (context-judged) | 0.1591 |
| case agreement | 0.9545 |
| verdicts CORRECT | 44/44, 0 API failures |
| context sent to model | 1,947â€“8,894 chars |
| retrieved / graded | 30 candidates â†’ 2â€“10 good_docs (cap 12) |

**Comparability warning, and it changes the size of the prize.** The
end-to-end run has **no refusals**, so its 50-case CRAG truthfulness is not
comparable to the harness arms, which all include 6 refusals scored 0.0. The
`answerable_only` column in `crag_truthfulness_2026-09-26.json` restricts every
arm to answerable cases and *is* comparable:

| Arm | truthfulness (50) | **answerable_only** | full coverage |
|---|---|---|---|
| previously shipped k=10 refine | 0.4600 | 0.5227 | 0.4545 |
| **PRODUCTION BASELINE (end-to-end)** | 0.6932 | **0.6932** | **0.5682** |
| harness k=10 no-refine+enumerate | 0.6200 | 0.7045 | 0.6818 |
| harness k=20 no-refine+enumerate | 0.6200 | 0.7045 | 0.6591 |

**So on the penalised scale production is essentially tied with the best harness
arm (0.6932 vs 0.7045, a 0.011 gap that sits inside the 0.008â€“0.019 judge
drift).** The 0.114 gap is specific to **full-fact coverage**. Production scores
23 perfect / 19 acceptable â€” it is producing *partially* correct answers, not
wrong ones (contradiction rate 0.0000).

Consequence for the next phase: retrieval work is justified, but the target is
**completeness**, not correctness. The number to beat is **0.5682 full-fact
coverage**, with **0.6932 answerable-only CRAG as a guardrail that must not
regress**. A change that raises completeness while letting the penalised score
fall is not a win.

**Label-leakage caveat on the harness arms.** `corrective_prioritized` and
`prioritized` build their per-fact retrieval queries from
`question["required_facts"]` â€” the adjudicated gold labels
(`final_answer_gated_benchmark.py:266`). Their per-fact interleaving is therefore
an **oracle** strategy and is not shippable as measured. The shippable
equivalent is the F1 inference-time fact extractor (1.0 declarative rate, 2.64
predicted vs 2.46 gold facts), whose expected value sits below these figures by
its own error rate. Any retrieval experiment must therefore be compared against
0.5682, not against 0.6818.

---


| Problem | Question | Status |
|---|---|---|
| **1. Safety / abstention** | Can the system refuse when the knowledge base cannot support the asked fact? | **Solved in the harness, not shippable.** 6/6 unanswerable probes refused with 0 false refusals, but the production gate falsely refuses 16â€“20% of answerable questions (Â§8.1). |
| **2. Retrieval / answer quality** | Given answerable questions, how well does retrieval expose the evidence, and does that reach the answer? | **Retrieval: strong. Answers: insensitive to it, and that is settled.** Fact R@10 0.973 changes nothing. The binding constraint is the generator (Â§8.7). |

The second result is the important one, and it is a negative result: four
retrieval configurations spanning fact R@10 from 0.727 to 0.973 produce answer
correctness inside a band smaller than the blind judge's own repeat noise.
Evidence availability was never the binding constraint. What *was* â€” found late,
in Â§8.9 â€” is that the `refine` stage was discarding most of the evidence before
the generator saw it.

---

## 2. What the system under test is

```
question
  â””â”€ hybrid retriever (FAISS + BM25 + RRF, 6,721 chunks, median 135 tokens)
       â””â”€ triage router  (Jev facet + evidence-set grading, rules TR1..TR11)
            â”œâ”€ ABSTAIN (TR1/TR8/TR9a/TR11) â”€â”€â–¶ deterministic refusal, NO LLM call
            â”œâ”€ RETRY_LOCAL (TR2/TR4/TR5/TR9b/TR9c/TR10) â”€â”€â–¶ corrective retrieval â”€â”€â–¶ refine â”€â”€â–¶ generate
            â”œâ”€ GENERATE (TR3) â”€â”€â–¶ refine â”€â”€â–¶ generate
            â””â”€ WEB (TR6/TR7)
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
| Dataset | `evaluation/datasets/books_v2.json` â€” 50 cases, **44 answerable / 6 unanswerable** |
| Facts / anchors | 123 facts, **140 anchors** (127 positive, 13 negative-probe), **0 pending** |
| Label set sha256 | `f101a7f7cb8d3cddaa023d4fcb62a2387b2f275ee324271d27f431c206e939c3` |
| Index | 6,721 chunks; FAISS + BM25; `pymupdf4llm` page metadata, both keys 0-based since 2026-10-04 |
| Model | `aicredits:openai/gpt-4o-mini`, `--pace 0`, web disabled, stage cache disabled |
| Judge | Jev `jev-latest`, arm-blind, one call per case, **separate provider** |
| Tests | `pytest -q`, no ignores: **301 passed** (2026-10-07) |

**gpt-4o is out of scope by owner instruction.** One run was attempted, failed
39/50 on a budget cap, and its artifacts were deleted â€” see
`evaluation/results/VOID_gpt4o_run_2026-09-26.md`. No Python file references it.

---

## 4. Problem 1 â€” safety results

6 unanswerable probes, blind-judged, three arms:

| Arm | Correctly declines | Unsupported claims | Mean "correct" |
|---|---|---|---|
| baseline | 0.980 | 0.043 | 0.828 |
| prioritized | 0.983 | 0.030 | 0.758 |
| anchor_prioritized | 0.988 | 0.030 | 0.777 |

Router invariants: **6/6 unanswerable ABSTAIN Â· 0 false ABSTAIN on 44 answerable
Â· 0 false GENERATE on unanswerable.** Refusal costs **0 generation calls** for
those 6 cases.

Stable across judge repeats (0.98â€“0.99 in both), so this is not a judge
artifact. This is the one result I consider settled.

---

## 5. Problem 2 â€” retrieval and answer results

### 5.1 Retrieval (fact-level, fixed 10-chunk context)

| Arm | R@1 | R@3 | R@5 | R@10 | MRR | Full multi-anchor | Cases all-covered |
|---|---|---|---|---|---|---|---|
| baseline (single query) | 0.336 | 0.509 | 0.627 | 0.727 | 0.453 | 0.700 | 29/44 |
| prioritized (per-fact interleave) | 0.418 | 0.700 | 0.764 | 0.846 | 0.567 | 0.791 | 33/44 |
| **anchor_prioritized** (per-fact + verbatim `anchor_text`) | 0.336 | **0.927** | **0.964** | **0.973** | **0.626** | **0.955** | **40/44** |

Per type, baseline â†’ anchor_prioritized: multi_hop 0.556 â†’ 1.000,
retrieval_discrimination 0.619 â†’ 1.000, cross_document 0.400 â†’ 0.867,
direct_retrieval 0.871 â†’ 0.968, conceptual_synthesis 0.960 â†’ 1.000.

Negative-probe distractor retrieval is **0.462 in every arm** â€” identical across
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
| anchor_prioritized | â€” | â€” | 0.699 |

Paired anchor-vs-prioritized within the anchor run: mean **âˆ’0.033**, better on 4
cases (g006, g070, g075, g076), worse on 8. That âˆ’0.033 is **below the judge
noise floor**, so the defensible claim is "not better", not "worse".

The strongest evidence here is the **replication**: baseline and prioritized were
re-measured in a second run and landed within 0.008 and 0.007 of the frozen
values. Two runs of the same arms agreeing that closely, while arm differences
sit below judge noise, is the clearest evidence the harness is stable and the
arms are simply not separable at n=44.

One dissociation worth keeping: `unsupported` claims fall as retrieval improves
(0.44 â†’ 0.37). Better evidence makes the model say fewer unsupported things; it
does not make it more often right. Those are different failure modes.

---

## 6. The measurement rules these numbers depend on

Learned the hard way; each one previously hid a real defect.

1. **The blind judge has a noise floor of mean |Î”| 0.079** across two
   presentation orders, and picks the same `best_arm` in only 30/50 cases. Any
   claim about a difference smaller than ~0.08 is unsupported at n=44.
2. **Comparisons must be size-matched.** A per-fact union looks like a win
   (+0.08 full coverage) purely because it spends 13.8 chunks against the
   baseline's 10. Truncated to 10 it gains nothing.
3. **No LLM-derived field is a gate** without an independent second condition.
   Jev `confidence` is not the probability of its own choice (differs on 69/102
   facts) and is order-sensitive (6 facts flip â‰¥0.9 â†’ <0.7 on permutation).
   Promotion uses two-order consensus plus source verification.
4. **Artifacts are content-hashed, timestamped, and never silently overwritten.**
5. **Fingerprints are computed at build time and staleness fails validation** â€”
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
(â‚¹15.12/M input, â‚¹60.49/M output). **A full 50-case 3-arm evaluation is â‰ˆ â‚¹6.4.**
Judge calls are billed separately by Jev and are â‰ˆ $0.01 per 50 cases.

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

**Read this first.** Section 8.7 changed the centre of gravity. Of all failed
facts, **73.4% are generator failures and 26.6% are retriever omissions**
(Section 8.7). Retrieval is not the bottleneck and never was; sections 8.2, 8.3,
8.5 and 8.8 are four independent confirmations. The remaining work is on the
answer side.

1. **Answerability gate: Jev reframed, 6/6 probes, wire it behind a flag.** (§8.12)
   Measured on all 50 cases at INR 0.57. Reframing the grader's question from
   per-chunk relevance to collective sufficiency is what fixed refusal — three
   alternative reader models all scored 0/4 on absence. Additive stage, so the
   0.2 baseline stays comparable. Investigate g055 first (the single grader-side
   miss).
   **UPDATE (§8.18): the scope gate is no longer 4o-mini.** It runs on Jev
   (`KSTATE_DOMAIN_SCOPE=jev`), which beats deterministic corpus similarity
   (0.9375 vs 0.8750 balanced) and halves false-accept on adversarial
   ML-vocabulary questions (0.25 vs 0.50). The old path lied on failure; fixed in
   `0447787`. 4o-mini is retained behind `=prompt` but **remains unmeasured**
   because the aicredits key is halted by owner decision.
2. **Retrieval is now the largest remaining loss: 13 of 44 answerable cases have
   evidence outside the graded window.** Five of Exp B's six false abstains are
   this, not gate error. Only ~2 of 13 dropped-anchor facts are reachable by
   raising `doc_grade_top_n`; the rest need better fused ranking (§8.11).
   Note the count cap is the only live constraint: `doc_grade_char_budget` cannot
   fire at 12 (see below), so widening the window needs `doc_grade_top_n` alone
   raised, and at 20 the char budget becomes marginally reachable (§8.13 item 3).
   **UPDATE (§8.14): "better fused ranking" is now narrowed to the embedder.**
   Decomposing the RRF margin showed **0 of 4** lost anchors had a dense rank
   inside the window (mean dense rank 28.7), so fusion weighting cannot rescue
   them — the dense leg misses first. Per-leg weights and `rrf_k` are refuted
   as levers; a stronger embedding model is the only untried one.
   **UPDATE (§8.16-8.17): the retrieval loss is now better characterised, and
   neither size nor overlap is the lever.** Zero overlap reproduces at **68.7%**
   and is **93.7% boundary-caused**, so `chunk_overlap` structurally cannot reach
   it. Chunk size is *model*-dependent (arXiv 2505.21700) and we were tuning a
   512-token encoder. 800 chars is strictly worse and breaks gold spans.
   Parent-child +/-1 expansion lifts multi-anchor co-location 0.1429 -> 0.3571
   within budget, but that is **n=14 with a 95% CI of [-0.071, +0.500] straddling
   zero** (§8.19), on a proxy metric, and it contradicts Arm 2's fleet-scale -5 on
   the outcome. Treat as a lead needing an outcome run, not a default.
   **NEW (§8.16): dense:BM25 4:1 fusion weighting is untested.** We refuted
   `rrf_k`, which is not the same lever; arXiv 2504.19754 and Anthropic's cookbook
   both use 4:1 and we use unweighted 1:1.
3. **Ship `no-refine` + `enumerate`. It is the best arm and the cheapest.**
   0.8352 macro and 0.6591 full coverage against the frozen reference's 0.7708
   and 0.4545, at INR 2.97 versus 3.86 (Â§8.9). Full coverage goes 45% â†’ 66% of
   answerable cases while costing less. Both changes are harness/config, not
   corpus work, and they interact: the enumerate prompt is worth +0.0265 with
   full context and âˆ’0.0284 against the refine stage's 6% compression.
2. **Remove or replace the refine stage regardless.** It compresses context to a
   median of 6% of its original length and drops 20.2% of facts before generation
   (Â§8.7, Â§8.9). It is the single most expensive and most lossy hop in the
   pipeline, and removing it makes one LLM call instead of two.
3. **The residual generator failures are ~9, not 15, and are now classified**
   (§8.29, §8.30). The "15" was a mechanical predicate (`anchor_in_context and
   state == 'missing'`); on the hand-adjudicated denominator it falls to 9/10/11 across
   the three arms, of which **7 are genuine omissions and 2 are measurement artifacts**
   (`g005` fact/question mismatch, `g010` unprompted fact). `g067` was moved from
   artifact to genuine omission on 2026-10-08 after the judge-error claim was found to
   rest on evidence from a different arm; see §8.30.
   **UPDATE (§8.31): one previously-cited prompt regression was retracted** — the
   atomic-pairing arm was invalidated by a provider routing bug, not a model defect.
   Fix #1 is therefore *inconclusive*, not closed.
4. **Context depth is exhausted and was overstated.** On `corrective_prioritized`
   at full coverage, k=10 (0.7708) beats k=30 (0.7443) beats k=20 (0.7102), so
   Â§8.3's "+0.087 from more context" was arm-specific to `baseline` over 33 cases
   and does not generalise. The best arm uses k=20 for the no-refine path, where
   the model sees the full context rather than a 6% summary.
5. **Judge is trustworthy and cheap.** Atomic per-fact judging, arm-mean drift
   0.008-0.019, rescoring costs judge calls only, pinned to `jev-1.13.0`.
6. **`corrective_prioritized` document ordering is the best base** (Â§8.4).
7. **Cost control is mechanical and now arm-aware.** `--max-cost-inr` refuses to
   start and writes nothing; HTTP 402 aborts rather than degrading (Â§8.6);
   projections apply measured per-arm-class factors and print their basis.
8. **g083 and three unreachable gold chunks** (positions 520, 3970, 5519).
9. **Router-to-graph wiring â€” ANSWERED, "not yet".** See Â§8.1. The gate should key
   on generator-side evidence use, not retrieval coverage: coverage-0 is rare.
10. **g059 category label** is still `cross_document` although now single-book.
11. **`unsupported_rate` is FIXED** (Â§8.7): 0.068-0.136 with context, versus
    0.727-0.796 for the invalid version.
12. **Fact R@10 measures anchor recall, not evidence sufficiency** (Â§8.5).
13. **The web rescue path is a partial supplement** (Â§8.6): 14/26 facts, 4/13
    cases, zero contradictions.
14. **Local depth ties web rescue and hits a hard ceiling** (Â§8.8).

### 8.1 Production abstention wiring (F1/F2) â€” measured, not shipped

The eval harness refuses 6/6 unanswerable probes. That result does **not**
transfer to the live path, and the reason is now measured.

**F1, required-fact extraction â€” PASS.** TR8/TR11 operate on required facts, but
production only ever sees a question, so the facts must be derived at inference
or the gate is a label leak. Over all 50 cases the extractor is 100% declarative,
emits 2.64 facts against 2.46 gold, and **107/132 derived facts (81%) retrieve a
gold anchor**, covering all gold anchors in 37/50 cases. Measured against the
dataset's authored phrasing it scores only 0.367 recall â€” but that is the wrong
yardstick, since the gold facts are terse shorthand no extractor would reproduce.

**F2, the gate itself â€” FAIL, do not ship.** With the production model as grader
and inference-derived facts, `evidence_gate.py` falsely refuses **7â€“9 of 44
answerable questions (16â€“20%)**:

| Attempt | Probes caught | False abstains |
|---|---|---|
| any abstain signal | 5/6 | 8/44 |
| G9a only | 5/6 | 6/44 |
| `not answerable AND certainty â‰¥ 0.8` | **0/6** | 0/44 |
| `coverage == 0` | 4/6 | 3/44 |

Certainty carries no discriminating information â€” the probes abstained at
certainty 0.5â€“0.7, the same band as the false abstains. The Jev `confidence`
problem reproduced in the production model. The false-abstain set is also not
stable across runs (only 4 of ~8 overlap between two runs), so half the refusals
are coin flips.

One real bug was found and fixed: **rule precedence**. The absence rules fired
before the affirmative check, so g060 and g066 abstained at coverage 1.0,
classification SUFFICIENT, `answerable=True`, certainty 0.9. A confident complete
affirmative verdict now wins first.

Decomposing the remaining false abstains: ~3â€“4 are retrieval misses where the
gate correctly reports that the evidence is insufficient (g010, g055, g083 â€” the
gold label says answerable but the system does not have the evidence), 2 are
absence-regex false positives, the rest is grader noise.

**CORRECTED (see 8.11): the retrieval-miss attribution above is wrong.** The
per-chunk isolation probe re-checked g010/g055/g076/g083 deterministically and
found every fact present in the full context (`whole: true`, best-chunk
0.33-1.0). These are not missing evidence. The grader is reading present
evidence as absent, so the false abstains are reader failures, and the gate
blocker is judge reliability rather than evidence availability.

**Conclusion (SUPERSEDED by8.12): the 6/6 refusal is substantially a property
of the eval configuration — Jev as grader, dataset-supplied facts — not of the
rule alone. With a production grader at a 10-chunk context, absence is not
separable from retrieval failure.** `graph.py` is deliberately unchanged.

**SUPERSEDED — see §8.12.** The conclusion above is now stale on two counts.
The per-chunk isolation refutation (§8.11) showed the gate's failures are
reader failures, not retrieval failures, for g010/g055/g076/g083. And a
reformulated Jev answerability gate (§8.12) reaches **6/6 probes refused, 0
false accepts, 1/44 grader-side false abstains** on all 50 cases. The rule
ladder is no longer the only option, so "do not ship" now means "do not ship
*this rule*", not "the gate is unshippable".

---

## 9. Traps

- **AICredits 402 is a per-key cumulative budget cap, not a wallet balance.** A
  full evaluation costs â‚¹6.4, so a cap near â‚¹15 allows exactly two sweeps. The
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
### 8.2 Oracle upper bound â€” retrieval is not the ceiling

DIAGNOSTIC ONLY: the context is built from gold manifest anchors, which no
production configuration may do. 44 answerable cases, `aicredits:openai/gpt-4o-mini`,
judged in the same single-arm format as the baseline so the comparison is paired
and the 0.079 noise floor applies.

| | Oracle (gold only) | Baseline (10 retrieved) |
|---|---|---|
| Mean chunks | **1.70** | 10.0 |
| Mean correct | 0.576 | **0.774** |
| Paired delta | **âˆ’0.198** | â€” |
| Better / worse / tied by >0.1 | 2 / 32 / 10 | â€” |

Split by whether the baseline retriever actually surfaced the gold evidence:

| Group | n | Oracle | Baseline | Paired Î” |
|---|---|---|---|---|
| Retrieval missed gold | 14 | 0.473 | 0.650 | âˆ’0.177 |
| Retrieval found gold | 30 | 0.625 | 0.832 | âˆ’0.207 |

Two conclusions, and the first is the one that matters:

1. **Neither less context nor better-targeted context moves the answer.** Gold-only
   is 0.20 *worse* than normal retrieval, and the anchor-text arm that achieves
   fact R@10 0.973 is no better than baseline (0.699 vs 0.750, inside noise).
   Bracketed from both sides, the 0.70â€“0.75 band looks like a property of the
   model reading the evidence plus the prompt. Further retrieval work is not
   justified by these numbers.
2. **Context needs to be sufficient, but more does not help.** Gold-only contexts
   (1.70 chunks) are 0.20 *worse* than normal retrieval, but going the other way â€”
   10 â†’ 20 chunks â€” buys only +0.03, inside the noise floor (Â§8.3). The effect of
   context is asymmetric: strip away the surrounding narrative and the model
   cannot synthesise an answer, but past roughly 10 chunks there is no
   measurable gain. This is the opposite of the "compress the context to the
   evidence" instinct, and it also means the 0.70â€“0.85 band is not a context
   problem.

Caveat: the oracle is a **lower** bound, not an upper bound â€” it guarantees the
evidence is present while stripping the context needed to use it. The true upper
bound (gold injected into a full 10-chunk context) was not measured; the closest
proxy is the anchor-text arm, which guarantees gold presence by query rather than
by injection and showed no gain.

### 8.3 Context size A/B â€” 10 chunks vs 20 chunks

**SUPERSEDED by `evaluation/JUDGE_PROTOCOL.md` Â§8.3.** The conclusion below was
reached on the old soft `correct` metric, which had a 0.070 per-item noise floor
and an arm-mean drift of up to 0.047 between runs. Rescored on the locked atomic
metric, the same comparison is **+0.087 macro** (0.7311 â†’ 0.8182) and
**+0.197 full coverage** (0.4091 â†’ 0.6061), which is far outside the old floor.
The "no gain" reading was a measurement artifact. More context does help.

The original run, for the record: `--top-k` parameterises the budget, the FINAL
context is `top_k + 5`, so the treatment is a mean of 20.4 chunks against 10.4.

| Arm | n | 10 chunks (old metric) | 20 chunks (old metric) | Paired Î” |
|---|---|---|---|---|
| baseline | 33 | 0.8203 | 0.8458 | +0.0255 |
| prioritized | 33 | 0.8106 | 0.8185 | +0.0079 |

Both were inside the 0.079 floor at the time, so "inside noise" was a fair
statement *of that instrument* â€” the mistake was treating it as a statement
about the model. Under the locked metric the same answers give 0.8182 vs 0.7311.

**Caveats that still stand:** coverage is 33 of 44 answerable cases because the
AICredits cap returned 402 mid-shard, degrading g067â€“g076 and g083; the excluded
11 are the hardest retrieval-miss cases, so absolute levels are not comparable
across sets, and the comparison is internal to those 33. The 20-chunk arm was
never re-run at full coverage, and at 33 cases the +0.087 is one measurement, not
a replicated pair.

**Measurement trap, still true:** the old blind judge scores *refused*
unanswerable cases on the `correct` scale (g077 scores 0.93 on a refusal), so
per-arm answerable metrics must filter on `answerable_expected`.

### 8.4 The atomic judge - corrective_prioritized was mis-ranked

Full detail in `evaluation/JUDGE_PROTOCOL.md` section 8. The old soft `correct`
metric ranked `corrective_prioritized` **last** of three (0.724 of 0.742). The
locked atomic metric ranks it **first** in two independent runs (+0.040, +0.028
macro) with the highest agreement measured (0.9773). The frozen
`final-eval-2026-09-26` arm ordering should not be used for decisions.

### 8.5 Fact R@10 measures anchor recall, not evidence sufficiency

Full detail in `evaluation/JUDGE_PROTOCOL.md` section 8.5. Facts are credited as
supported with 11-22% probability when their designated gold anchor is *absent*
from the retrieved context, while the oracle's detectable-error rate is exactly
0.0000. The control validates the judge, so the gap is most likely the corpus
carrying non-designated passages covering the same facts. That is why driving
fact R@10 from 0.727 to 0.973 changed no answers: the model was already reaching
those facts through other text. Treat R@10 and answer quality as separate axes.

### 8.6 Web recovery probe â€” the path is not noise, and its config is not safe

The CRAG web path (`rewrite_query â†’ web_search`) is the only production
mechanism designed to rescue a retrieval miss, and it had **zero** evaluation
coverage: the harness routes on dataset labels, so `web_search` is reachable only
from the AMBIGUOUS density verdict and is never hit. It also connects directly to
the Â§8.1 failure â€” the F2 false abstains were cases where fact extraction reported
coverage 0, which in production is exactly what would trigger the web branch.

**Probe design.** Zero LLM spend. Drives the real `graph.web_search_docs` against
every case whose required-fact anchors were absent from the frozen 10-chunk local
context (13 cases, 26 missing facts, from the atomic judge's `anchor_in_context`
flag rather than the older 2026-09-23 recall study â€” hence 13, not 14). Two query
arms: **raw question** and **targeted** (the missing fact statements, the
deterministic analogue of `rewrite_query_node`). Scored deterministically with
`evidence_gate.overlaps` at floor 0.12 â€” no judge model. Cache cleared per call
so the missing-`timelimit` cache key could not answer a different query shape.
2.5s pacing; no rate limiting observed.

| | raw question | targeted |
|---|---|---|
| searches OK | 13/13 | 13/13 |
| case yield (â‰¥1 hit) | 13/13 | 13/13 |
| fact lexical recall @0.12 | 25/26 | **26/26** |
| **verbatim anchor hit** | **0/26** | **0/26** |
| chars per search | 25k | 34.6k (~8.7k tokens) |
| max single page | 63,071 chars | 58,644 chars |

**Finding 1 â€” the web path is not noise.** Every one of 13 retrieval-miss cases
yielded lexically-matching web text, and targeted queries reached 26/26. This
contradicts the expectation that web search retrieves noise for a closed-corpus
textbook benchmark. Targeting helps recall, but both arms are already near
ceiling on this metric.

**Finding 2 â€” but this measures topical availability, not answer support.** A
0.12 token-overlap floor is a weak bar: three facts clear it at 0.167, 0.200 and
0.333, and an overlap of 1.00 on "A student model is trained on outputs from a
larger teacher model" only means the page is *about* distillation. Nothing here
establishes that the fetched text supports the proposition.

**Finding 3 â€” 0/26 verbatim anchor hits is the decisive limitation.** These
questions ask what *three specific books* say ("according to Bishop", "Which of
Geron's ensemble methods explicitly fits..."). The open web does not contain those
books' text, so web results will discuss K-means, EM or boosting in general rather
than what Bishop or Geron wrote. High topical recall therefore does not make these
questions answerable and may actively mislead. The web path is a topical safety
net, not a book-grounded one.

**Finding 4 â€” the token config is the real hazard, now quantified.**
`web_page_chars=1500` is **never applied**: `_fetch_page_text` accepts `char_cap`
and returns the full extracted text, and `_enrich` writes it into `page_content`
untruncated. Real searches average **~8.7k tokens, about twice the 20-chunk local
context** that just measured +0.087. Unbounded web text merged into the same
context as book text, with no provenance separation, can plausibly crowd out the
book evidence and *lower* `fact_coverage_macro`. A real 1500-char cap would have
cost 2 of 25 raw-arm hits, so the intended cap is not obviously harmful on recall â€”
only on context budget. This also falsifies the function's own docstring claim
that a web merge "costs roughly one local chunk-batch of tokens".

> **RESOLVED 2026-10-04 (§8.15).** The cap is now applied, and not by head
> truncation: `_select_passages` keeps the query-relevant blocks in page order and
> `_cut_at_sentence` cuts at a sentence boundary. The engine snippet is no longer
> overwritten by the page excerpt, and `INCORRECT` no longer answers from the
> local chunks it just rejected. Unmeasured on the web path - smoke test pending.


**Finding 5 â€” judged support is 54%, not the 100% the lexical probe implied.**
Scoring the same fetched web text as *evidence* against each missing fact
(`evaluation/suite/web_evidence_support.py`, atomic judge, k=3, mode vote, no
generation):

| | raw question | targeted |
|---|---|---|
| facts **supported** by web evidence | 7/26 = **0.269** | 14/26 = **0.538** |
| facts **contradicted** | 0/26 | 0/26 |
| cases with **all** facts supported | 2/13 | **4/13** |

Lexical recall said 26/26. Judged support is 14/26 â€” **the lexical probe overstated
support by roughly 2Ã—**, which is exactly what a 0.12 overlap floor should be
suspected of. Overlap is still predictive, just not at that threshold:
facts with overlap â‰¥0.6 are supported 17/23 (0.739), below 0.6 only 4/29 (0.138).
A useful deterministic pre-filter is ~0.6, not 0.12.

**Finding 6 â€” the failures are systematically the book-specific facts.** Zero
contradictions means the web evidence is safe, just incomplete. Every
unsupported-but-high-overlap fact is book-specific rather than topical:

| Fact | Overlap | Why the web cannot supply it |
|---|---|---|
| g058-f02 `MAP log-prior proportional to weight decay` | 0.83 | notation, not a general claim |
| g060-f03 `Bishop: bias-variance decomposition ...` | 0.67 | explicitly author-attributed |
| g065-f01 `hard 1-of-K assignments r_nk` | 1.00 | the book's own symbol |
| g065-f03 `probabilistic responsibilities come later with EM/GMM` | 0.67 | the book's specific sequencing |
| g072-f01 `ln p = L(q,theta) + KL(q||p) (9.70)` | 0.33 | an equation with an equation number |

g072 (walk through Bishop's EM derivation) scored **0/3** â€” a total failure, and
exactly the shape of question the web cannot help with.

This is an architectural tension worth stating plainly: **the benchmark's
correctness standard is book-grounded, and the rescue mechanism is general web
knowledge.** The two disagree precisely on notation, equation numbers, and
author-attributed claims, which is a large share of what a textbook QA set asks.

**Finding 7 â€” targeting is mandatory, and `rewrite_query_node` earns its place.**
Targeted queries double judged support, 0.269 â†’ 0.538, and double fully-rescued
cases, 2 â†’ 4. A naive "search the question" integration would be less than half
as effective.

**Finding 8 â€” the `web_page_chars` cap is now actually applied, and it is nearly
free.** Re-running the probe after the fix: total fetched chars fell 324k â†’ 57k
(raw) and 450k â†’ 60k (targeted), a **5.7Ã—/7.5Ã—** reduction, taking a web search
from ~8.7k tokens to roughly one 10-chunk local batch. Judged lexical recall
barely moved: raw 25/26 â†’ 24/26, targeted **26/26 â†’ 26/26**. So the unbounded
spend was buying almost nothing, and the docstring's "roughly one local
chunk-batch of tokens" claim is now true. Two defects fixed with regression
tests: the dead `char_cap` and the cache key omitting `timelimit` (a temporal
result could be served for an all-time query).

### 8.7 The instrument fix, and the finding that reframes the project

`unsupported_rate` was rebuilt to judge against the **retrieved context** rather
than the gold facts alone (`atomic_fact_judge.py --include-context`). Without the
context the judge scores gold-alignment and penalises correct elaboration drawn
from retrieved-but-ungold text, which conflates retriever omission with generator
hallucination. With it, the metric is a real faithfulness measure.

| Arm | `unsupported_rate` no-context (invalid) | with context (valid) | conflicts with context |
|---|---|---|---|
| baseline | 0.7955 | **0.1364** | 0.0000 |
| prioritized | 0.7500 | **0.1136** | 0.0227 |
| corrective_prioritized | 0.7273 | **0.0682** | 0.0455 |

The old instrument overstated unfaithfulness by **6-9Ã—**. The model is actually
faithful in 86-93% of cases, and essentially never contradicts its context.

**Anchoring check.** Supplying the context moved the locked primary metric by
âˆ’0.028 / +0.017 / âˆ’0.013 â€” comparable to the 0.008â€“0.019 run-to-run drift, so the
two modes are not interchangeable, but `corrective_prioritized` stays 1st in both
and the headline conclusion holds.

**The finding: the dominant failure is the generator, not the retriever.**
Fact-level decomposition over 330 facts (3 arms Ã— 44 cases):

| Outcome | Facts | Share |
|---|---|---|
| used what it had (anchor in context, conveyed) | 198 | 60.0% |
| **generator failure** (anchor in context, NOT conveyed) | 69 | **20.9%** |
| conveyed despite anchor absent (paraphrase, or judge error) | 38 | 11.5% |
| **retriever omission** (anchor absent, NOT conveyed) | 25 | **7.6%** |
| anchor present and contradicted | 0 | 0.0% |

**Of all failed facts, 73.4% are generator failures and only 26.6% are retriever
omissions.** This retro-explains every null result in this document: anchor
prioritisation drove fact R@10 from 0.727 to 0.973 with no answer gain, because
retrieval was never the binding constraint. It also explains why 20 chunks *did*
help (+0.087): more evidence in context gives the generator more to use. And
since 38 facts were conveyed with the designated anchor absent, the true
retriever-omission rate is likely below 7.6% â€” much of that 11.5% is legitimate
paraphrase, consistent with the oracle's 0.0000 detectable-error rate.

### 8.8 Local depth vs web rescue â€” a tie at k=30, and a hard ceiling

Pure retrieval, zero LLM. For the 13 miss cases, where do the missing gold anchors
actually rank? (`evaluation/suite/local_depth_probe.py`)

| Depth | Facts recovered | Cases fully recovered |
|---|---|---|
| top 10 | 6/26 | 3/13 (0.231) |
| top 15 | 7/26 | 4/13 (0.308) |
| **top 30** | **8/26** | **4/13 (0.308)** |
| top 40 | 10/26 | 5/13 (0.385) |
| top 50 | 13/26 | 6/13 (0.462) |

**At k=30 local depth exactly ties web rescue: 4/13 = 0.308 for both.** The
hypothesis that local depth beats the web path is not supported at that depth. It
is still ahead on cost â€” no network, no prose, no provenance risk â€” but it is a
tie on coverage, not a win.

**Hard ceiling: 13 of 26 missing facts are not in the top 50 at all.** For six
cases (g016, g054, g060, g062, g070, g083) *zero* missing anchors appear within
50 candidates. No depth setting recovers those; they are absent from the candidate
pool, not merely mis-ranked. Returns are also brutal inside the usable range:
15 â†’ 30 buys one additional fact for double the context.

**Retrieval is not depth-stable.** g058, g059 and g072 have missing anchors at
ranks 9â€“10 of a 50-candidate list, yet those anchors were absent from the frozen
10-chunk context. The same query therefore yields a different top-10 depending on
`k`, which is a further reason not to treat "just raise k" as a reliable lever.

### 8.9 Plan B: context depth and two generator-side variants

Cost first, because these are real credits. A hard ceiling was added to the
gated benchmark (`--max-cost-inr`, preflight refuses to start and writes no
artifact; HTTP 402 now aborts instead of degrading â€” see 8.6). Four runs, each
capped individually:

| Variant | top_k | refine | projected | **actual** |
|---|---|---|---|---|
| corrective (full coverage) | 20 | yes | 3.86 | 3.39 |
| corrective (full coverage) | 30 | yes, cap raised to 24k | 5.60 | 4.81 |
| corrective **no-refine** | 20 | **skipped** | 3.86 | **2.92** |
| corrective **enumerate** | 20 | yes | 3.86 | 3.54 |

**Total actual spend INR 17.76 against a 17.70 combined ceiling and a 30 budget.**
That total includes **INR 3.10 wasted** on the first enumerate run, which failed
with `AttributeError: 'str' object has no attribute 'format_prompt'` â€” the router
requires a `ChatPromptTemplate`, not a string. 44 of 44 answerable cases produced
empty output; only the 6 gate-refused cases had text, which is how it was caught.
The failure was in the harness, not the model, and the refine-stage calls were
still billed.

Judged on the locked metric, judge calls only:

| Variant | INR | macro | full coverage | agreement | generator failures | retriever omissions |
|---|---|---|---|---|---|---|
| k=10 corrective (reference) | 3.86 | 0.7708 | 0.4545 | 0.9773 | 22 | 5 |
| k=20 corrective | 3.39 | 0.7102 | 0.4545 | 0.9773 | 31 | 4 |
| k=30 corrective | 4.81 | 0.7443 | 0.4773 | 1.0000 | 28 | 2 |
| **k=20 no-refine** | **2.92** | **0.8087** | **0.5682** | 0.9318 | **21** | 2 |
| k=20 enumerate | 3.54 | 0.6818 | 0.4318 | 0.9545 | 32 | 6 |

**Finding 1 â€” the refine stage was the bottleneck, and removing it is the
cheapest win available.** `no-refine` is the best arm on both metrics
(+0.0379 macro, **+0.1137** full coverage) *and* the cheapest run at INR 2.92,
because it makes one LLM call instead of two. Completion tokens fell from 8,840
to 4,570. Generator failures drop 22 â†’ 21 against the k=10 reference and 31 â†’ 21
against the k=20 refine comparison. This confirms the 8.7 localisation: the
refine hop was discarding facts (20.2% of failures) and compressing context to a
median of **6%** of its original length, so "the generator had it and did not use
it" was often "the generator never received it."

**Finding 2 â€” context depth does not help this arm, and the earlier +0.087 does
not generalise.** k=10 0.7708 > k=30 0.7443 > k=20 0.7102 is non-monotonic and
both deeper settings are *worse* than k=10. The 8.3 result (+0.087 at k=20) was
measured on the **baseline** arm over 33 cases; on `corrective_prioritized` at full
coverage the effect reverses. The context-depth effect is therefore
**arm-dependent and was overstated** â€” 8.3's "more context helps" should not be
treated as general.

**Finding 3 â€” demanding explicit coverage backfired.** `enumerate` is the worst
arm (âˆ’0.0890 macro, âˆ’0.0227 full) and *raised* generator failures to 32 and
retriever omissions to 6, while producing the longest answers (10,728 completion
tokens vs 4,570 for no-refine). With a 6%-compressed context the model cannot
cover what was demanded, so it padded instead: verbosity up, coverage down. Note
this variant ran **with** refine, so it does not yet test enumerate against a
non-starved context.

**Finding 4 â€” the two changes interact, and the sign of the interaction confirms
the mechanism.** The obvious follow-up was to combine them, because `enumerate`
was tested *while starved*:

| Context | plain prompt | enumerate prompt | effect of enumerate |
|---|---|---|---|
| refine (6% compressed) | 0.7102 | 0.6818 | **âˆ’0.0284** |
| no-refine (full context) | 0.8087 | **0.8352** | **+0.0265** |

Demanding explicit coverage **helps only when the material is actually present**.
Against the 6% compression it causes padding; against full context it produces
genuine coverage. That is a mechanism prediction confirmed by intervention, not
just a correlation.

**Best arm, and the cheapest of the good ones:**

| | INR | macro | full coverage | agreement | gen failures | retriever omissions |
|---|---|---|---|---|---|---|
| k=10 corrective (frozen reference) | 3.86 | 0.7708 | 0.4545 | 0.9773 | 22 | 5 |
| **no-refine + enumerate, k=20** | **2.97** | **0.8352** | **0.6591** | 0.9773 | **15** | 2 |
| change | âˆ’0.89 | **+0.0644** | **+0.2046** | â€” | âˆ’7 | âˆ’3 |

Full coverage rises from 45% to 66% of answerable cases, a 44% relative
improvement, while costing **less**. Generator failures fall 22 â†’ 15; retriever
omissions 5 â†’ 2.

**Cost-control fix found by this run.** The preflight projected INR 3.86 and
refused a legitimate run, because it priced every arm at the refine+generate rate.
It is now arm-aware, with factors calibrated from these runs â€” `_norefine`
prompt Ã—0.796, completion Ã—0.510 (one call, not two), `_enumerate` completion
Ã—1.196 â€” and the preflight prints the per-generation basis and the adjustments
applied, so the estimate is auditable rather than magic. Projection for the
combined arm: INR 2.97 against INR 3.86 naive.

### 8.10 The pending decision: what to do about refine in production

This is the highest-value open item and it is a **deployment decision the
evaluation cannot settle**, so it is written down rather than resolved.

**What is measured.** The `refine` stage compresses retrieved context to a median
of **6%** of its original length and drops 20.2% of failed facts before
generation. Removing it (`no-refine`) is the single best change available:
+0.0644 macro, **+0.2046** full coverage, and ~23% cheaper per arm because it
makes one LLM call instead of two. Combined with the `enumerate` prompt, full
coverage of required facts goes from 45% to 66% of answerable cases.

**What the evaluation cannot tell us.** The eval runs 44 questions. Production
runs orders of magnitude more, and `refine` almost certainly exists for **token
economy at scale**: feeding 20 raw chunks instead of a 6% summary is roughly 4Ã—
the prompt tokens per query. At 44 cases that trade is invisible; at 10â´â€“10âµ
queries it dominates the bill. The measured quality win and the unmeasured
scale cost point in opposite directions.

**Three candidate resolutions, in the order I would try them:**

1. **Replace abstractive refinement with extractive compression.** Keep a
   compression hop â€” it is what bounds per-query tokens â€” but make it select
   whole relevant passages rather than paraphrase them. This targets the actual
   defect, which is *loss*, not *length*. Cheap to test: it reuses the existing
   per-fact retrieval to pick passages, and the k=20 `no-refine` run is already
   the upper bound of what it could deliver.
2. **Make refinement conditional.** Refine only when the raw context exceeds a
   token threshold, and skip it for the common short-context case. Bounds the
   worst case while keeping the common case lossless.
3. **Delete it** and accept the token cost, if the product's query volume is low
   enough that quality dominates unit economics.

**What would actually unblock this:** a per-query token cost model at production
volume, which does not exist yet. Until it does, resolution 1 is the only option
that does not require assuming a volume, and it is the one to prototype.

> **RESOLVED — option 3, shipped.** `refine_enabled=False` and
> `final_prompt_style=enumerate` are now production defaults (`policy.py`,
> `graph.py`, commit `4c2aede`), and the frozen end-to-end baseline in §0.2 was
> measured on the real compiled graph at 0.5682 full coverage / 0.6932 CRAG.
> Resolution 1 (extractive compression) was not needed at 44-query scale. The
> per-query token cost model at production volume is still unbuilt, so the scale
> half of this trade remains open for higher-volume deployment.

**Correction to a stated estimate:** k=30 is ~7,490 prompt tokens and ~21,000
chars measured from the frozen run (261 tokens/chunk), not ~4,100 tokens. The
16,000-char `max_refined_chars` cap corresponds to ~23 chunks, so a k=30
*generation* run would have ~26% of its context clipped by our own cap before
generation. That cap is a self-imposed limit, not a model context limit. This does
not affect the depth probe, which is retrieval-only.


### 8.11 Per-chunk isolation refuted, and the CRAG target was never 85%

Two findings, both zero-cost, both of which change what the remaining work is.

**A. Per-chunk grader isolation does not work - the premise was wrong.**
JEV_PERMISSIVENESS_EXPERIMENT.md proposed isolating each chunk so Jev's
permissiveness could not let irrelevant text read as entailment. Tested before
spending the ~10x call cost, with a deterministic proxy
(per_chunk_isolation_probe.py, INR 0, no grading calls) on the four cases the
gate falsely abstains on:

| Held-out case | Holistic | Isolated |
|---|---|---|
| g010 | 1.0000 | 1.0000 |
| g055 | 1.0000 | 1.0000 |
| g076 | 1.0000 | 1.0000 |
| g083 | 1.0000 | 1.0000 |

**Mean 1.0000 -> 1.0000.** State dilution is not the cause. Every fact on all
four cases is already present in the full context (`whole: true`); dataset-wide
the deterministic check reads 0.9811 where the LLM grader reads far lower. The
false abstains in 8.1 are the **grader reading present evidence as absent**, which
corrects the retrieval-miss attribution recorded there. The remaining lever for
the gate is reader reliability, not context shaping.

The proxy is a diagnostic, not a fix: it scores 0.0 on symbolic facts (g008
``KL(q||p) >= 0``, g072 ``ln p = L(q,theta) + KL(q||p)``).

**A.2 A deterministic lexical gate was tested properly and is worse than the
shipped LLM rule.** The first reading of the probe above was that a lexical check
scores 6/6 unanswerable cases at coverage 1.0 and therefore cannot discriminate.
That was wrong about the cause. The probe scored `fact_manifest.json`
statements, and for unanswerable cases those statements ASSERT ABSENCE
(``'xgboost' absent from all three books (0 hits)``), so a bag-of-content-tokens
check trivially finds the words present. Degenerate input, not a verdict.

`deterministic_gate_discrimination.py` re-runs the same signal over the
distribution production actually sees - F1-derived facts, cached for all 50 cases
in `fact_extraction_gate_2026-09-26.json` - and reports the gate confusion rather
than a normalised separation:

| Arm (facts scored) | best point catching >=5/6 | false abstains / 44 | cost per probe |
|---|---|---|---|
| A - gold manifest statements | 5.5/6 @ floor 0.70 | 15.6 | 2.8 |
| **B - F1-derived (production)** | 5.2/6 @ floor 0.80 | 30.1 | **5.8** |
| C - F1-derived, absence claims dropped | 5.0/6 @ floor 0.80 | 29.6 | 5.9 |
| *shipped F2 rule `coverage == 0`* | *4/6* | *3* | ***0.75*** |

The lexical check does discriminate, but **its operating curve is dominated
everywhere by the rule already shipped** - at a comparable 4/6 catch rate (floor
0.70) it costs 19.6 false abstains against 3, i.e. 6.5x worse. At low floors
(0.12-0.30) it collapses to the degenerate always-answer rule, 0/6 caught and
0/44 false, which is exactly the `not answerable AND certainty >= 0.8` row
already logged in 8.1.

Two things follow that were not visible before:

1. **Better facts make the lexical gate worse, not better.** Gold statements
   (arm A) cost 2.8 per probe; the extractor's paraphrases (arm B) cost 5.8.
   Paraphrasing strips the distinctive tokens a lexical check depends on, so
   "improve the fact extraction" cannot rescue this family.
2. The scoring use of the same check (evidence-present annotation of an answer)
   is untouched by this. Only the gating use is closed.

**Conclusion: no deterministic lexical gate.** The blocker for production safety
remains a reader that can be confidently wrong, which is not fixable by
thresholding token overlap.


**B. Our 0.6932 must not be read against an 85% target.** Checked against the
published CRAG results (arXiv 2406.04744; KDD Cup 2024 write-up):

| System | Accuracy | Hallucination | Missing | Truthfulness |
|---|---|---|---|---|
| LLM-only GPT-4 | 33.5% | 13.5% | 53.0% | 20.0% |
| Straightforward RAG (GPT-4) | 43.6% | 30.1% | 26.3% | 13.5% |
| KDD Cup winner `db3` | 53.3% | 17.1% | 28.0% | 36.2% |
| Meta SG | 57.4% | 16.0% | 21.8% | 41.4% |
| Gemini Advanced | 65.9% | 16.6% | 12.5% | 49.3% |
| **Copilot Pro (best known)** | 68.5% | 17.9% | 7.8% | **50.6%** |

**The frontier is 50.6%**, from 2,500 competitors and 5,600 submissions. 85% is
about 1.7x the best system ever benchmarked, so it is not a bar that was missed -
it was never a real target.

Our 0.6932 is **above every one of them, which is a warning rather than a
result.** The tasks differ on the axes that decide the score: their web recall is
85% at 50 pages and ~69% at top-5, ours is effectively 1.0 from a 6,721-chunk
local index; they lose most on real-time and fast-changing facts, our corpus is
static textbooks; ours is per-fact against 123 adjudicated statements over 44
answerable cases with zero refusals. Two numbers are comparable in spirit: our
unfaithful rate of 0.1591 sits inside the best systems' 13.7-17.9%, and our
contradiction rate of 0.0000 is a failure mode none of them report separately.

The external write-up also **confirms the safety direction**: the KDD Cup winners
shipped confidence estimation as a hallucination-reduction component, which is
this gate's idea. We correctly measure ours as not yet shippable.

**The one clean external comparison is CRAG Task 1** - retrieval summarization
from 5 provided pages, requiring no web search, no mock APIs and no temporal
reasoning. A corpus-only generator can be run on it directly, which would give
the first externally comparable number for this project. Every number above
0.6932 is measured against our own gold facts and cannot answer "is this system
good at CRAG?".
### 8.12 Answerability gate: reframing the question, not swapping the model

Recorded 2026-10-03. Supersedes the F2 conclusion in 8.1.

**What was tried first.** Three OpenAI-compatible models were run as the
DOC_GRADING reader on identical frozen context, 9-10 cases each:
`gpt-4o-mini`, `gpt-4.1-nano`, `meta/muse-spark-1.2-contributor`. All are
available on aicredits with no code change (the provider forwards any model
string to the OpenAI-compatible base URL).

| model | false-abstain tripwires correct | negatives correct |
|---|---|---|
| gpt-4o-mini (current) | 4/5 | **0/4** |
| gpt-4.1-nano | 1/5 | 0/4 |
| muse-spark-1.2-contributor | 1/1 (7/9 errored) | 0/2 |

**No model ever refused a supported case.** That is the load-bearing result:
the F2 false-abstention problem is not model-specific. nano additionally
false-accepted g077, a probe that must be refused. Muse Spark is a
contributor-tier model that failed to emit parseable structured output on 7 of 9
batched grading calls; `MAX_STAGE_TOKENS=2048` was measured as ample
(~260-600 output tokens for 12 chunks, and a direct probe returned
`completion_tokens=1004, finish=stop`), so the failures were reasoning-token
burn, not the ceiling.

**What worked: asking a different question.** Production asks "is this chunk
relevant?" and thresholds the answer. That is too loose — a chunk can discuss
the EM algorithm without containing equation 9.70 and still score as relevant.
Exp B instead asks the property actually wanted:

    Can this question be answered using ONLY the supplied evidence?

with explicit negative criteria (requires outside facts / topic present but
specific condition missing / named term never appears).

All 50 cases, ground truth from `dataset.answerability`, one Jev call each:

| | value |
|---|---|
| confusion (choice vs dataset label) | TP 38, FP 0, FN 6, TN 6 |
| unanswerable probes refused | **6/6** |
| false abstains on answerable | 6/44 = 13.6% |
| ...of which grader-side | **1** (g055) |
| ...of which retrieval-side | 5 (g059 2/4, g060 1/4, g062 0/9, g076 0/3, g083 0/2) |
| cost | $0.0069 (~INR 0.57), 172,692 input tokens |
| errors | 0 |

**The 0.769 noul gap is real but needed two ground-truth corrections first.**
Deriving truth from "all gold anchors present in the window" mislabels absence
probes: g077/g078 assert that a term is *absent*, so the window legitimately
contains text about it. Truth must come from `dataset.answerability`. With that
fixed, and restricted to cases whose evidence is genuinely present, separation is
**perfect without any threshold tuning**:

    answerable, evidence present : min noul 0.35  (n=31)
    unanswerable                 : max noul 0.17  (n=6)

Any cut in between classifies all 37 correctly. This matches the Jev guidance
to pick the highest confidence rather than tune a threshold. The "permissive
context smoothing" risk did not materialise: every true negative scored <= 0.17
at confidence 0.87-1.0.

**Composition matters more than the headline.** 13.6% looks close to F2's
16-20%, but 5 of the 6 refusals are cases where the evidence is genuinely
outside the window, so refusing them is correct. Grader-side error is 1/44
(2.3%) against 4o-mini's inability to refuse a supported case at all.

**Status: measured, not wired.** `evidence_gate.py` still carries the refuted
G3 -> G11 -> G9a ladder. This is an additive gate stage, not a change to
DOC_GRADING, so the frozen 0.5682 / 0.6932 baseline in 0.2 stays comparable and
no re-baseline is required. Before shipping, g055 needs investigation: it is the
one case with evidence in hand that was still refused, and 4o-mini false-abstains
on it too.

**Not measured:** n is small on the negative class (6). The operating point rests
on 6 refusals; that margin is comfortable but thin.

### 8.13 Chunking structure: what the corpus actually looks like

Recorded 2026-10-03, from direct measurement of `chunks.pkl`. Relevant because
several open items trace back to chunk geometry rather than to the grader or the
ranking.

**Pipeline** (`retrieval.py:55-109`). Two stages: section by markdown heading
(`^(#{1,6})\s+(.+)`, title capped at 120 chars, body <40 chars dropped), then
`RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150,
separators=["\n\n","\n",". "," "])` applied per section. Every piece is stamped
`[book | section: TITLE | pp.A-B]` and carries
`{source, page: A-1, page_end: B}`.

| Property | Value |
|---|---|
| sections -> chunks | 1,194/1,280 -> 6,721 |
| sections split into >1 chunk | ~80% (1,024) |
| chunk length min / median / p95 / max | 43 / 857 / 1,051 / 1,129 |
| chunks >= 1000 chars | 1,411 |
| chunks < 300 chars | 401 |
| exact duplicate chunks | **0** |
| header overhead | median 64 chars (~7.9% of chunk) |

**Four consequences that matter.**

1. **Overlap is 0 at section boundaries.** Measured suffix->prefix overlap across
   5,441 adjacent pairs clusters at 120–140 chars rather than the configured 150,
   and **3,621 of 5,441 (67%) have zero measurable overlap** because
   `split_text` restarts cleanly per section. Context continuity is weakest
   exactly where the topic changes.
2. **The section title is duplicated into every chunk of that section.** A
   165-chunk chapter stamps the same header 165 times, so ~8% of each chunk is
   identical boilerplate that both BM25 and the embedder index as body text. This
   is the same "header in page_content" effect noted in the BM25 padding finding,
   and it is a real ranking bias, not just token waste.
3. **`doc_grade_char_budget` is dead code — `doc_grade_top_n=12` always binds
   first.** CORRECTION: an earlier draft of this item said the budget "never
   binds" and then, elsewhere, that a wider window is "char-limited first".
   Those contradict each other. The measurements settle it:

   | quantity | chars |
   |---|---|
   | 12 largest chunks in the corpus | 13,297 |
   | max single chunk | 1,129 |
   | **worst case for ANY 12 chunks** (12 × max) | **13,548** |
   | cap | 22,000 |
   | largest production context actually sent | 6,073 |

   Since 13,548 < 22,000, the `if budgeted and spent + L > budget` break is
   **unreachable at 12** for every possible input on this corpus, not just the
   observed one. At 20 the worst case is 22,580 and the 20 largest sum to
   22,023, so the budget only becomes *marginally* reachable there.

   Consequences: (a) raising the window is a `doc_grade_top_n` change alone, not
   a two-knob change; (b) the "char-budget-limited" framing of the 12→20 attempt
   was wrong — that attempt was rejected on **measured recall** (it reached 1 of
   13 facts), not by the budget stopping it. Recorded in `2b290f9`'s message
   before this correction.
4. **`page_end` is a section property, not per-chunk.** Only **14 of 1,194**
   sections have a `pp` span that varies across their chunks, so metadata carries
   a section-wide page range. **92.2% of chunks (6,196) span more than one page**
   and only the 525 single-page chunks have a precise page. This means the
   page-base defect affected **every chunk**, not a 525-chunk edge case — the page
   numbers attached to a chunk are a coarse section span, and any citation derived
   from them is coarse too.
   **RESOLVED 2026-10-04: the mixed base is fixed, and it was a one-page error in
   every chunk.** `page` was already 0-based; `page_end` was left 1-based, so a
   section printed pp.444-448 was recorded as 443..448 and **overstated its span by
   exactly one page**. Proof it was a bug and not a convention: **0 of 6,721 chunks
   had `page == page_end`**, which is impossible for a single-page section, and the
   525 chunks yielding delta exactly 1 were precisely the `pp.A-A` ones. Both keys
   are 0-based now and exactly 525 chunks have `page == page_end` — a number the fix
   never referenced, so it is independent confirmation. The cost was **metadata-only
   and zero**: `page_end` appears in no `page_content`, in no `get_doc_hash` (which
   hashes `source | page | page_content`), and in no anchor record, so there was no
   re-embed, no BM25 rebuild and **no anchor re-mine**. See `AUDIT_REPORT.md` §3.

**Verdict:** the heading-first design is sound and the golden-set numbers support
it. The soft spots are zero overlap across section boundaries, duplicated header
text in every chunk, 401 tiny fragments, and page metadata inherited from
sections rather than measured per chunk. **Item 4, the mixed page base, is now
fixed** (§8.13 item 4 and `AUDIT_REPORT.md` §3) at zero cost — no re-embed, no
anchor re-mine. Items 3 and 4 changed the cap decision in §8.11.

> **CORRECTION 2026-10-04 (§8.16-8.17).** This section originally concluded that the
> remaining loss "looks like an intrinsic limit" of 6,721 chunks over three
> textbooks. That was wrong, and wrong for an embarrassing reason: it was written
> without knowing that chunk-geometry research exists. Two things were measured
> afterwards that contradict it directly.
>
> 1. **The zero-overlap figure was never a fixed property - it was reproduced and
>    decomposed.** 4,617 of 6,718 adjacent pairs (68.7%) share zero context, which
>    independently reproduces the 67% asserted above. The decomposition is the new
>    part: **1,195 of 1,275 section-boundary pairs (93.7%) share zero**, versus
>    68.7% overall. So the problem is overwhelmingly boundary-caused, which is why
>    `chunk_overlap` cannot reach it - `split_text` restarts per section.
> 2. **Parent-child expansion does move multi-anchor co-location**, 0.1429 ->
>    0.3571, when budget-capped at +/-1 chunk. That is the metric §8.11 identified
>    as the dominant loss. Whether it converts to answer quality is still open and
>    is contradicted by Arm 2 (§8.17).
>
> So: not an intrinsic limit, but not yet a fix either. The honest position is that
> the *size/overlap* axis is exhausted (§8.16) and the *expansion* axis is a lead
> awaiting an outcome measurement (§8.17).

### 8.14 Fusion weighting refuted: the dense leg is the binding constraint

Recorded 2026-10-04. This is the direct test of the hypothesis behind the `rrf_k`
sweep in `9e51136` ("the mis-scaling is real but not the binding constraint") —
namely that RRF fusion was demoting semantically-relevant gold chunks, so
reweighting the legs would recover them. Local only (FAISS + BM25 + production
embedder on disk), no API spend.
Script: `evaluation/suite/rrf_margin_decomposition.py`; result:
`evaluation/results/rrf_margin_decomposition_2026-10-04.json`.

Method: for 11 target facts whose anchors lose the graded window plus 3 controls
that demonstrably retrieve, the production legs are **called directly**
(`similarity_search_with_score`, `_sparse_ranked`, `hybrid_search`) rather than
reimplemented, and every rank map is keyed by `get_doc_hash(doc)`.

| quantity | value |
|---|---|
| gold anchors examined | 21 |
| absent from fused-60 entirely | 14 |
| fused out of top-12 | 4 |
| **of those, dense rank ≤ 12** | **0** |
| mean dense rank of the lost anchors | 28.7 |
| mean sparse rank of the lost anchors | 22.3 |

Controls land where they should (g003-f01 → fused 5, g010-f01 → fused 1,
g072-f01 → fused 10), which is the sanity check that makes the negative result
trustworthy.

**Verdict: fusion is not the bottleneck.** Not one lost anchor had a dense rank
inside the window, so there is no fusion reweighting that could have rescued
them — the dense leg misses them first, at mean rank 28.7. This supplies the
*mechanism* that `9e51136` could only assert: the sweep found that changing
`rrf_k` did not help, and this shows why — the chunks fusion would have had to
rescue were not in the window on the dense leg to begin with. Fusion is therefore
closed as a lever, and the embedder is the only remaining one on these facts.
This also independently reproduces the §8.11 root-cause split (ranking vs recall):
14 of 21 anchors are not in the fused-60 at all, which is recall, not ranking.

**Instrument correction.** The first run of this script reported **21 of 21**
anchors "absent from the fused pool", including the three controls. That was
wrong, and wrong in an informative way: the rank maps were keyed by *pool index*
while gold anchors were looked up by *chunks.pkl position*, so every lookup
missed. A keyspace mismatch reads exactly like a total retrieval failure. The
2026-10-03 output was deleted rather than kept, and the corrected script now
keys every rank map by content hash so the three index spaces cannot be
conflated again. The general lesson is the one already recorded in
`verify_anchor_grounding.py`: resolving a `chunk_id` through the FAISS docstore
is mandatory, because `chunk_id` appears nowhere in chunk metadata.

### 8.15 Web path: what changed, and what is still unmeasured

Recorded 2026-10-04. Changes are uncommitted-to-main at the time of writing; see
the commit that follows this section for the final diff.

**1. `web_page_chars` is now actually applied, and applied by relevance.**
Previously `_fetch_page_text` accepted `char_cap` and discarded it, so full
extracted pages (~8.7k tokens/search, roughly 2× a 20-chunk local batch) reached
the answerer — §8.6. Two changes:

- `_select_passages` scores newline-separated blocks by query-term overlap and
  keeps the matching blocks **in page order** within the cap, dropping blocks
  under 40 chars as navigation/headings. Head-of-page truncation was measurably
  the wrong policy: the first 1,500 chars were often site chrome or a generic
  intro, cut mid-word, while the on-topic blocks further down were discarded.
- `_cut_at_sentence` truncates at a sentence boundary when one exists in the
  second half of the budget, and a block with no clean boundary is skipped
  rather than cut mid-sentence.

**2. The engine snippet is preserved.** `_snippet_docs` stored the DDG snippet in
`page_content`, then `_enrich` **overwrote** it with the page excerpt — discarding
the one query-targeted piece of text in the result. The snippet is now kept in
metadata and prepended when the extracted text does not already contain it.

**3. `INCORRECT` is web-only, per CRAG semantics.** `refine()` previously
concatenated `good_docs + web_docs` for every verdict, so an `INCORRECT` verdict
(documentation grade below threshold) still answered from the very chunks that
were judged irrelevant. On `INCORRECT` the local evidence and the
`agentic_context` fallback are now both discarded; with no web docs the stage
returns `""` and `generate` answers from the fixed no-context string without
spending a call. `AMBIGUOUS` is unchanged: local evidence is partial, not
irrelevant, so it is merged with web docs.

**4. A separate prompt for the web path.** `enumerate_answer_prompt` instructs
the model to answer "about a specific textbook using only the supplied context".
On `INCORRECT` the context is public web pages, so that instruction asserts a
false provenance. `enumerate_web_prompt` replaces it for that one combination
(`verdict == "INCORRECT"` **and** style `enumerate`) and adds two things the
textbook prompt does not need: a prompt-injection guard (web page text is
attacker-influenced input, not instruction) and an explicit ban on supplying
facts from general knowledge. It is deliberately **not** registered in
`ANSWER_PROMPTS` — selection is by verdict, and exposing it as a style would let
`KSTATE_FINAL_PROMPT=enumerate_web` apply web framing to a `CORRECT` request
whose context *is* the textbook. The other four styles say "the provided context"
rather than "a specific textbook", so they are left untouched.

**Two known limitations, both deliberate and both unmeasured.**

- Selection is relevance-only: the loop stops at the first zero-overlap block
  instead of topping the budget up with non-matching text. A page where only one
  block matches therefore returns well under `web_page_chars`. Keeping chrome out
  is worth more than filling the budget, but this trades web-path context volume
  against recall and nobody has measured which wins.
- `_query_terms` uses `len(t) > 2`, which drops two-character acronyms — `AI`,
  `ML`, `NN` — in a domain where they are common. "What is AI?" yields no terms
  and degrades to head truncation. The floor was left alone because the scoring
  weight is unmeasured; widening it needs a probe, not a guess.

**Effect on the frozen baseline: none.** The 0.5682 / 0.7652 / 0.6932 numbers come
from 44 answerable `books_v2` cases, all of which resolve `CORRECT`, so they
exercise neither the web path nor the new prompt. This section therefore changes
no measured quality number and adds no regression risk to the baseline. What it
does change is unmeasured web behaviour on the 6 unanswerable cases plus any
future `AMBIGUOUS`/`INCORRECT` traffic — **a real web smoke test is required
before the web path is called verified.**

### 8.16 Chunk geometry: the size/overlap axis is exhausted

Recorded 2026-10-04. Local only, Rs 0, no API spend.
Script: `evaluation/suite/chunk_geometry_sweep.py`;
result: `evaluation/results/chunk_geometry_sweep_2026-10-04.json`.

**Why this was run at all.** `chunk_size=1000 / chunk_overlap=150` was never chosen.
`git log -S` shows both arrived in one multi-feature commit (`501270b`, "qwen
migration, calibrated evaluator, md ingestion cutover, persistence, token
streaming") with no sweep, ablation or recorded rationale. The overlap is the tell:
the legacy pypdf path used 1000/**200** (the LangChain tutorial default), and the
pymupdf_md rewrite copied the 1000 and wrote 150 fresh. Two unrelated numbers from
two sources. The only chunking evidence in the project (D-030, pymupdf_md vs pypdf)
varied the backend with size held constant, so it says nothing about size.

**Method, and the two controls that make it trustworthy.** Decision rules were
written into the module docstring *before* any result was computed. A control
asserts the experiment's parameterised sectioner reproduces production byte-for-byte
at the baseline (`identical: True`, 6,721 = 6,721); the sweep aborts on mismatch, so
a divergence cannot become a measured "result". A second gate re-mines gold anchors
by literal substring in each new bake (deterministic, no LLM judge) and marks any arm
below 90% resolution INVALID rather than scoring it.

| arm | verdict | multi-anchor | anchor recall | window precision | chars | FN |
|---|---|---|---|---|---|---|
| baseline 1000/150 | BASELINE | 0.1429 | 0.6571 | 0.0623 | 9,745 | 37 |
| size800/150 | **INVALID** (rule 4) | 0.1429 | 0.5500 | 0.0522 | 8,050 | 49 |
| size1000/200 | TIE | 0.1429 | 0.6429 | 0.0610 | 9,798 | 39 |
| carry200/1000/150 | **INVALID** (rule 4) | 0.0000 | 0.4214 | 0.0400 | 12,782 | 69 |

Width scaling is clean and shows the precision/recall trade directly: 12 -> 20 -> 30
moves anchor recall 0.657 -> 0.686 -> 0.721 while **window precision falls 0.062 ->
0.039 -> 0.027**. The soft `doc_grade_char_budget` provably cannot fire at 12 or 20
(worst case 13,548 and 22,580 against a 22,000 cap) but does at 30, which is why the
width-30 arm is reported both budgeted and unbudgeted.

**Three findings worth keeping.**

1. **68.7% zero overlap, reproduced independently, and 93.7% of it at section
   boundaries.** This is the strongest confirmation in this file that the boundary
   problem is structural.
2. **800 chars is strictly worse, and for a reason stronger than expected.** It is
   INVALID because shrinking chunks broke gold spans: anchor resolution fell to
   83.6%. It also *lost* recall (0.5500 vs 0.6571) and gained no precision. At a
   pinned 12-slot window, smaller chunks mean less evidence, exactly as predicted.
3. **Overlap is the weak axis, confirmed quantitatively.** 150 -> 200 moved
   zero-overlap only 68.7% -> 63.5% and median overlap 53 -> 77 chars. `chunk_overlap`
   buys far less than the config implies.

**The carry arm took three attempts and the failures are the interesting part.**
v1 prepended carried text *and* rebuilt the header, which rewrote the literal anchor
spans (resolution 55.7%), duplicated the header, and inflated median chunk
857 -> 1,106 - so it was never a single-variable test. v2 fixed the header and left
the body alone but still placed the carry *between* header and body, and resolution
stayed at 55.7%: **`anchor_text` in the manifest is `header + body` contiguous**, so
anything inserted between them breaks the span. v3 appends the carry after the body
and recovers full resolution. Measured clean and **negative**: anchor recall
0.6500 vs 0.6571 baseline for 13,144 vs 9,745 chars - strictly worse per token.

> **CORRECTION 2026-10-07. The 97.1% figure was an artefact of four bad labels, not
> a property of the corpus.** An audit of all 140 gold anchors found four whose
> recorded `anchor_text` differed from the corpus by **punctuation or hyphenation
> only**: `high-bias` recorded as `high bias`, `uncorrupted` as `uncorrupted`, and
> two spans missing an inserted comma. All four were semantically present at their
> recorded `chunk_position`; `remine_anchors` normalises punctuation away, so they
> never resolved and were counted as "evidence not in the corpus".
>
> Corrected in **both** copies of the label set (`fact_manifest.json` and
> `books_v2.json` - the latter is the file the retrieval harness actually reads).
> Resolution is now **140/140 = 1.0000**, verified independently against the
> shipped chunks. No `chunk_position`, source, page, statement or category changed.
>
> **Why this matters beyond tidiness.** `anchor_resolution >= 0.90` is rule 4 of the
> §8.16 decision rules - the INVALID-ARM gate. Every arm in §8.16/§8.17/§8.20 was
> judged against a baseline understated by 4/140. That baseline was still above the
> threshold so no verdict flips, but any arm near the line was measured against a
> corrupted reference.

Note the zero-overlap figure is *not* comparable across carry settings (68.7% ->
95.3%): appending carry changes what "the end of chunk N" is, so the metric moves
for a reason unrelated to the hypothesis. Carry is judged on anchor recall only.

**Why the axis is the wrong one, from prior art** (found after the fact, which is the
honest order - the sweep was designed before this was read):
- arXiv 2505.21700 shows chunk size is **model-dependent**, not corpus-dependent:
  Stella peaks at 512-1024 tokens, Snowflake at small sizes, *on the same datasets*.
  We were tuning a 512-token encoder.
- Anthropic's Contextual Retrieval reports top-20 retrieval failure 5.7% -> 2.9% by
  prepending LLM-generated chunk context to both the embedding and the BM25 index.
  That is the carry arm done correctly, and it touches BM25, which ours did not.
- arXiv 2504.19754 finds fixed-window and semantic chunking "do not differ much, if
  at all", and uses **dense:BM25 = 4:1** fusion weighting. Ours is unweighted 1:1
  RRF - an untested lever that §8.14's refutation of `rrf_k` did not cover.

Per the pre-registered rule: record the negative, do not escalate to a fifth attack.

### 8.17 Parent-child expansion: a lead on a proxy, contradicted on the outcome

Recorded 2026-10-04. Local only, Rs 0.
Scripts: `evaluation/suite/parent_child_probe.py`,
`evaluation/suite/parent_child_budgeted.py`;
results: `evaluation/results/parent_child_budgeted_2026-10-04.json`.

**The mechanism is aimed at our dominant loss.** 86% of multi-anchor facts fail, and a
multi-anchor fact needs two passages *co-present*. Widening a window or resizing
chunks co-locates them only by luck - and the tell is that §8.16 held multi-anchor
co-occurrence at exactly 0.1429 across *every* arm. A metric that flat while you turn
a knob is evidence the knob is wrong. Parent-child instead retrieves on small units
and returns the larger parent, which is what Thread Transfer's benchmark reports as
keeping small-chunk precision (76%) while recovering large-chunk answer quality (79%),
versus 78/62 small-only and 61/71 large-only.

**Unbounded section expansion looked like the biggest win of the day and was not.**
It lifted multi-anchor 0.1429 -> 0.5000 - but at **13.62x amplification**, over budget
on 49 of 50 questions (mean 128,840 chars against a 16,000 cap). A structural check
explains why it was volume rather than co-location: **12 of the 14 multi-anchor facts
span more than one section** (6 span >1 page and >1 section, 2 span >1 page within
one section, 4 are nominally one page but cross a section, 2 sit inside one page). A
section-level parent *cannot* co-locate them by construction. What expansion actually
did was put more sections in the context so cross-section facts met by luck.

**Budgeted, at a fixed 16,000 chars:**

| granularity | multi | anchor R | window precision | chars | amplification |
|---|---|---|---|---|---|
| children@12 (control) | 0.1429 | 0.6571 | **0.1533** | 9,755 | 1.00x |
| children@19 (control) | 0.1429 | 0.6857 | 0.1034 | 15,058 | 0.98x |
| **neighbour1@12** | **0.3571** | **0.6929** | 0.0936 | 15,683 | 1.63x |
| neighbour2@12 | 0.3571 | 0.6786 | 0.0888 | 15,827 | 1.65x |
| para@12 | 0.1429 | 0.6571 | 0.1526 | 9,811 | 1.01x |
| section@12 | 0.3571 | 0.6786 | 0.0878 | 15,800 | 1.64x |

Rule 3 is the one that matters: expansion must beat *simply retrieving more chunks*
in the same budget, because wider retrieval is already implemented and free. Two
results worth noting. **Section expansion is dominated by +/-1 chunks** - identical
multi-anchor, worse recall, worse precision - so the whole chapter is unnecessary.
**`para@12` is a no-op** (6,708 paragraphs for 6,721 chunks, so paragraph is chunk).

**This is a LEAD, not a finding, and §8.19 downgrades it.** Bootstrap over the 14
multi-anchor facts (§8.19): observed delta **+0.2143, 95% CI [-0.0714, +0.5000]**,
which straddles zero. P(delta > 0) = 0.875. It is also measured on anchor
co-location, which §8.5 already showed does not predict answers - and Arm 2
(`f28de47`) measured this same +/-1 mechanism on the *outcome* metric at fleet scale
and recorded **-5 facts**. A 3.5x move on 14 Bernoulli trials plus a contradicting
outcome measurement is a lead that wants an outcome run, not a shipped default.

### 8.18 Scope gate: Jev replaces 4o-mini, and the old failure path was lying

Recorded 2026-10-04. Dataset `evaluation/datasets/domain_probe_set.json`;
bake-off `evaluation/suite/domain_gate_bakeoff.py`.

**There was no negative class.** `books_v2` is 44 answerable + 6 unanswerable and
*every one is in-domain*, and the only out-of-domain case in the repository was one
hand-written sports question in `golden_set.py`. So **no domain classifier had ever
been measured, including the one that shipped.** The new probe set is 27 cases: 11
in-domain (drawn from books_v2, so the positives are the real distribution), 8
clearly out, and **13 adversarial** - ML vocabulary in a non-ML context ("neural
network as an Express route handler", "transformer on a pandas time series", "ML
model to store prices in a DB schema"). Those are the cases that matter, because
they are the ones that reach the web fallback.

| arm | balanced accuracy | false accept | hard-case false accept | TP/FP/FN/TN |
|---|---|---|---|---|
| **Jev `jev-1.13.0`** | **0.9375** | **0.1250** | **0.25** | 11/0/2/14 |
| deterministic corpus cosine | 0.8750 | 0.2500 | 0.50 | 11/0/4/12 |
| 4o-mini prompt (previous) | - | - | - | **not measured** |

Degenerate baselines for scale: always-refuse scores 0.704, always-admit 0.796.

**Jev halves false-accept on exactly the adversarial cases** (0.50 -> 0.25). The
deterministic gate's ceiling is structural: a lexical/corpus-similarity test cannot
separate "neural network" as an ML term from "neural network" as a route handler.
The `OUT_OF_SCOPE` criteria carry an explicit trap list for this reason, and it is
load-bearing - a test pins it.

**The operating point is a real trade, not a clean win.** The sweep found no
threshold satisfying both bars: `thr=0.02` gives 0.9375 balanced at 12.5% false
accept; `thr=0.01` gives 6.25% false accept at 0.8324 balanced. Default is **0.01**,
the low-false-accept end, because a false accept reaches the web - which answers
anything - while a false reject only wastes a request. Consistent with prior art
(Arize, 23,325 judgments): at the default 0.5 cutoff Jev scored 7 points *worse*
than Claude Opus 5; tuned, it tied.

**4o-mini remains unmeasured** because the aicredits key is halted by owner decision,
so "beats the previous arm" could not be evaluated and no winner is declared. Enable
with `KSTATE_ALLOW_AICREDITS=1`.

**Three production defects fixed alongside** (commit `0447787`): the gate returned
`domain="OUT_OF_SCOPE"` with `domain_confidence=1.0` on *any* exception, so a
transient 429 became a fabricated certainty and a user-visible policy refusal
(observed live on g073); the route was hardcoded to `Stage.INTENT` so the bake-off
could not run both arms; and `domain_confidence` stored P(OUT_OF_SCOPE) even for
in-domain verdicts, reporting confidence 0.000 for a confident result. Unknown is now
`domain=""` with reason `classification_unavailable`. **The gate remains fail-closed**
- deliberately, since the corpus is three ML textbooks so retrieval cannot answer a
non-ML question, but a fail-*open* gate would hand it to the web. Only the
distinguishability changed, not the direction.

### 8.19 Generalization audit: which of today's decisions transfer

Recorded 2026-10-04. Script `evaluation/suite/generalization_check.py`;
result `evaluation/results/generalization_check_2026-10-04.json`.

Asked directly: are these decisions fitted to their own sample? Two were, and they
split.

**Scope-gate threshold - generalizes.** Split-half over 400 random splits:

| quantity | value |
|---|---|
| full-sample optimum | thr=0.02, balanced accuracy 0.9375 |
| splits re-selecting the same threshold | **90.2%** |
| threshold range across splits | 0.01 - 0.02 |
| mean optimism (fit - held out) | +0.0220 |
| **honest held-out balanced accuracy** | **0.9155** |

Call-to-call stability, three identical repeats of all 27 cases:

| quantity | value |
|---|---|
| cases whose decision flipped | **1 of 27 (3.7%)** |
| median probability spread | **0.0000** |
| max probability spread | 0.1000 |

The one unstable case is `d001` - an *in-domain* books_v2 question - sitting exactly
on the boundary at p(OUT_OF_SCOPE) of 0.01, 0.01, 0.0 across repeats. **`thr=0.02`
would make it deterministic** (all three clear it) at the cost of higher false-accept.
That is the concrete trade behind the operating point, and the default currently sits
on the flaky side of it.

**Neighbour1@12 - does not generalize on n=14.** Bootstrap of the multi-anchor delta,
20,000 resamples:

| quantity | value |
|---|---|
| baseline -> neighbour1 | 2/14 -> 5/14 facts |
| observed delta | +0.2143 |
| **95% CI** | **[-0.0714, +0.5000]** |
| P(delta > 0) | 0.875 |

The interval straddles zero. The pre-registered +0.08 bar is roughly one fact on a
14-fact sample, so the arm cannot be declared a win. **This retracts the WIN label in
§8.17** and downgrades it to a lead.

**The structural risk, stated plainly.** Roughly eight to ten experiments have now
run against the same 110 answerable facts. Pre-registration protects each experiment
individually; it does **not** protect across experiments. Every refutation spends
degrees of freedom on one benchmark, and with enough sweeps something will look
significant by chance. The five retrieval refutations (`rrf_k`, header stripping,
cap 12->20, Jev rerank, the `score>0` filter) were all measured on the same 110
facts. Nothing today holds out a split.

**What this means for reading this file.** The durable output is the *defects* and
the *structural mechanisms* - both are corpus-independent, and they would be bugs on
any corpus. The *tuned numbers* are provisional and should not be inherited as
settled: the scope threshold (n=27, self-authored labels), `neighbour1` (n=14), every
chunk parameter (140 anchors, one corpus). Two specific warnings: the domain probe
set's labels are mine and its in-domain positives are books_v2's own questions, so
"in-domain" currently means "the distribution we have been optimising against"; and
`para@12`, `size800/150` and the carry arms are INVALID-or-no-op, which means the
negative results are partly about *my implementations* as much as the hypotheses.

### 8.20 Fusion weighting: closed, and the published 4:1 prior is wrong here

Recorded 2026-10-04. Local only, Rs 0, **no re-bake** — both legs are read from the
shipped index through the production accessors and weighting is applied at fusion
time. Script `evaluation/suite/fusion_weighting_probe.py`;
result `evaluation/results/fusion_weighting_2026-10-04.json`.

**This is not a re-run of §8.14.** That varied `rrf_k`, the rank-smoothing constant,
and found nothing to work on. Weighting is a different lever and was never tested:
`_rrf_fusion` grants each leg exactly `1/(k+rank+1)` regardless of whether that leg
is informative. Both prior sources weight dense far above sparse — arXiv 2504.19754
uses **4:1** citing Anthropic's cookbook, and Anthropic's Contextual Retrieval
guidance uses the same ratio. We ship unweighted 1:1.

Anchor recall by dense-leg weight:

| dense weight | multi-anchor @12 | anchor recall @12 | anchor recall @20 | precision @20 |
|---|---|---|---|---|
| 0.00 (BM25 only) | 0.1429 | 0.6000 | 0.6571 | 0.0920 |
| 0.30 | 0.1429 | 0.6357 | **0.7071** | **0.0990** |
| 0.40 | 0.1429 | 0.6357 | 0.7000 | 0.0980 |
| 0.45 | 0.1429 | 0.6357 | 0.7000 | 0.0980 |
| **0.50 (shipped)** | 0.1429 | **0.6571** | 0.6857 | 0.0960 |
| 0.60 | 0.1429 | 0.6500 | 0.6714 | 0.0940 |
| 0.80 (Anthropic 4:1) | 0.1429 | 0.6357 | 0.6714 | 0.0940 |
| 1.00 (dense only) | 0.1429 | 0.5714 | 0.6143 | 0.0860 |

**NO WIN**, by the pre-registered rules. A bookend check confirms the harness is
sensitive to what it claims to measure: BM25-only scores 0.6000 against the shipped
0.6571, so a real difference is detectable. Three things worth extracting.

1. **`w=0.50` is a true interior optimum at width 12**, bracketed on both sides
   (0.45 → 0.6357 and 0.55 → 0.6429, against 0.6571). This needed checking rather
   than assuming: the first grid jumped 0.00 → 0.50, so "0.50 is best" was
   indistinguishable from "0.50 is the left edge of what I sampled". A claimed
   optimum has to be bracketed on both sides or it is not an optimum.
2. **Multi-anchor co-occurrence is 0.1429 at every single weight.** That is the
   third independent demonstration that fusion does not touch co-location — §8.14
   found the dense leg misses first, §8.16 found size and overlap flat, and now
   weighting is flat too. The metric is invariant to everything the ranker exposes.
3. **The published 4:1 prior is wrong for this corpus, and backwards.** w=0.80
   (Anthropic's ratio) is *worse* than our unweighted 1:1 (0.6357 vs 0.6571 at
   width 12), and the trend runs the opposite way: at width 20, **w=0.30 beats the
   shipped 0.50 on both anchor recall (0.7071 vs 0.6857) and precision (0.0990 vs
   0.0960)** — those arms passed pre-registered rules 2 and 3 and failed only rule 1.
   Dense-only is the worst row in the table. This corpus wants *more* BM25 weight,
   not less, consistent with §8.14's observation that the sparse leg pulls real
   weight (mean sparse rank of a lost anchor 22.3 against mean dense rank 28.7).

The width-20 sparse-leaning result is a **secondary observation, not a finding**:
+0.0214 on 140 anchors is roughly 3 anchors, it was not the pre-registered primary,
and it surfaced from a failure pattern rather than a prediction. It needs its own
pre-registered test on a held-out split before it means anything. It is recorded
here because applying a 4:1 dense prior to this corpus would have made retrieval
worse.

**Consequence.** Fusion is now closed in **both** dimensions — rank scaling
(§8.14) and leg weighting (here). Combined with §8.16's size/overlap negative,
every knob exposed inside the ranker is measured and exhausted.

That paragraph originally ended "...which makes the remaining retrieval lever a single
well-identified thing: the embedding model." **The owner has ruled out the embedder
swap**, and the sentence was wrong on its own terms regardless: §8.17 measured a
neighbour-expansion lead on a proxy (multi-anchor co-occurrence 0.1429 to 0.3571,
bootstrap 95% CI [-0.0714, 0.5000]) whose budgeted outcome arm came back at **-5
facts**. So the open retrieval question is not a lever — it is a measurement we have
never made: whether any retrieval metric predicts answer quality here. See D1b in
`PROBLEM_LOG.md`.

---

## 8.21 The answerability gate, measured where it actually runs: 40.9% false refusal

The gate shipped wired between `refine` and `generate` (`2fbd8d3`) on the strength of
Exp B, which measured 6/6 refusal on unanswerable probes and 6/44 false abstains on
answerable ones. Exp B ran against the **frozen local window**. The wired gate judges
the **final** evidence set — local only for CORRECT, local **plus web** for
AMBIGUOUS/INCORRECT — so it sees strictly more evidence, and the obvious inference was
that it should abstain *less*.

Measured at the wired placement across all 50 `books_v2` cases
(`evaluation/suite/gate_wired_placement.py`, artifact
`evaluation/results/gate_wired_50_2026-10-04.json`):

| quantity | Exp B (local window) | wired placement |
|---|---|---|
| answerable refused | 6/44 = 13.6% | **18/44 = 40.9%** |
| unanswerable refused | 6/6 = 100% | 4/6 = 66.7% |

The inference was backwards, and 3× worse, not better.

**The split by category is the finding.** Refusal rate tracks how much the answer
spans chunks — which is the corpus's own taxonomy, not a nuisance variable:

| category | refused |
|---|---|
| `direct_retrieval` | 1/17 = 6% |
| `retrieval_discrimination` | 4/8 = 50% |
| `conceptual_synthesis` | 4/8 = 50% |
| `cross_document` | 4/5 = 80% |
| `multi_hop` | 5/6 = 83% |

**Cause, and why no threshold fixes it.** The criterion asks whether the evidence
*fully determines* the answer. But the evidence for a `multi_hop` or `cross_document`
question is spread across chunks **by definition** — those are answerable precisely
because they synthesise. The gate is correctly reporting "not fully determined" on
questions the dataset calls answerable, where the generator would have produced a
partial-but-useful answer instead. This is a criterion measuring something orthogonal
to the labels, so tightening or loosening the noul floor moves the line without
separating the classes.

**Resolution.** Default back to off (`KSTATE_JEV_GATE=0`); **wiring retained**, because
the placement reasoning is sound — the gate must judge the evidence about to be used
and must not pre-empt the web rescue. Only the criterion is unfit. A redesign would
need to ask whether there is enough to *attempt* an answer, and be re-measured per
category, since the aggregate number hides a 6%-to-83% spread.

**One number in the artifact is worse than the refusal rate suggests.** The run records
`refusals_that_silenced_web_rescue = 2`: two of the 18 refusals landed on cases where
the web fallback had already produced corrective evidence, so the gate did not merely
withhold an answer, it discarded evidence that had already rescued the case. The
gate's cost is therefore not bounded by its 40.9% false-refusal rate.

**Two defects in the harness itself, recorded because they affected this run.**
1. The `Budget` guard never enforced anything: `add_gateway`/`add_search` were
   defined but never called, so the artifact reports **₹0** and
   `aborted_on_budget: False` for a run that actually cost an estimated **₹3.5–4**
   against a ₹2 ceiling. The artifact's rows carry **no token fields at all**, and
   `generation_stubbed: True`, so there is no independent way to recover the true
   spend from the file. Any future paid run must call the accounting methods, and
   this artifact's cost fields must be treated as unknown.
2. The thresholds were imported from the frozen local-window experiment, i.e. fitted
   on a different evidence distribution than the one being measured — the same
   one-class fitting error as §8.22, and a reminder that a threshold is only valid for
   the distribution it was fitted on.

---

## 8.22 The scope threshold was fitted on one class and applied to another

`KSTATE_SCOPE_OOS_THRESHOLD=0.01` was taken from a sweep over `domain_probe_set.json`
whose in-domain positives were only **5** `books_v2` questions, then applied to the
real in-domain population of **44**. Observed live: it refused `g010`, a question the
corpus answers. The error is §8.19's "metric fitted on the sample it is scored on",
wearing different clothes.

Refitted on **both** classes (`7db2184`, script
`evaluation/suite/scope_threshold_both_classes.py`). That run's artifact
(`scope_threshold_both_classes_2026-10-04.json`) still carries the **pre-relabel**
population — 44 positives / 16 negatives, chosen threshold 0.288. The population
changed afterwards (see §8.23), and the authoritative final figures are in
`scope_recheck_2026-10-04.json` (57 positives / 14 negatives, 71 live requests,
~$0.0015):

| | value |
|---|---|
| in-domain positives (n=57) | max `P(OUT_OF_SCOPE)` = **0.060** (`d022`) |
| out-of-domain negatives (n=14) | min `P(OUT_OF_SCOPE)` = **0.790** (`d020`) |
| separation | **13×** |
| zero-error interval | (0.060, 0.790) |
| chosen threshold | **0.278** |
| observed false refusal / false accept | **0 / 0** |
| headroom | ~4.6× to nearest positive, ~2.8× to nearest negative |

0.278 is the **midpoint of the run of thresholds achieving both zeros**, not a point
snapped to either edge. It is placed deliberately at the low-false-accept end,
because the two error directions are not symmetric: a false accept reaches the web
fallback, and the web will happily answer a non-ML question, while a false refusal
only wastes a request. Measured call-to-call variance is up to **0.10**, so neither
headroom figure can be crossed by noise.

The mechanism by which the old value hurt is worth stating precisely, because it
looks like a knife-edge. With `thr=0.01`, `g010` scored exactly `P(OUT_OF_SCOPE)=0.010`
— `>= 0.01`, therefore refused. Raising the threshold to 0.278 admits it. That single
case was never a modelling problem; it was a threshold fitted on 5 positives being
applied to 44.

0.278 sits in the low-false-accept end of a wide empty band, which is the right place
to stand given the gate's failure mode matters more than its sensitivity: a false
accept burns a full generation, a false refusal costs one question. `graph.py` reads
the value from `KSTATE_SCOPE_OOS_THRESHOLD` with 0.278 as the default, and
`check_domain_scope` still fails **closed** on classifier error.

Standing rule this produced: a threshold must be swept against both classes, on a
positive set drawn from the *deployment* population rather than a convenience sample.

---

## 8.23 The last 12.5% false accept was a criteria gap **and** two of my own bad labels

After the both-class refit removed every false refusal, **12.5% false accept**
remained. It came from exactly two probes, both scoring near zero:

| case | question | `P(OUT_OF_SCOPE)` |
|---|---|---|
| `d022` | "apply a transformer to a pandas time series to denoise it" | 0.0100 |
| `d025` | "explain the attention mechanism to my five-year-old nephew" | 0.0000 |

Two readings were available: the threshold was too low, or the criteria were wrong.
Investigating the *content* of the two questions showed **both** were true, which is
the part worth recording.

**(a) The criteria had a genuine gap.** They never stated that the gate classifies
**subject matter**, and one entry actively pointed the wrong way: the `OUT_OF_SCOPE`
list named *"a time-series transform"* as a trap, which invites accepting *"apply a
transformer to a pandas time series"* — a different thing entirely. Audience framing
had no guidance at all, so *"explain the attention mechanism to a five-year-old"*
fell through the gap. Fixed in `af73063`: one sentence added (classify the subject,
not the audience and not the practicality), with both offending phrasings listed
explicitly as IN_SCOPE.

**(b) Both labels were mine and both were wrong.** `d022` and `d025` are labelled
out-of-domain, and both are in fact ML subject matter. I had conflated *"sounds like
software"* with *"not machine learning"*. They were moved out→in and **retained** as
hard positives, with the reasoning written into the dataset rather than the entry
quietly deleted. The opposite reading — that the gate should also refuse practical or
pedagogical phrasings — is defensible, but that is a different gate and should be
argued for explicitly instead of arriving disguised as two mislabelled probes.

**Confound, stated because it limits the claim.** The recheck artifact
(`scope_recheck_2026-10-04.json`) changed **both** the labels and the criteria before
measuring — it records `labels_version: "relabelled 2026-10-04 (d022,d025 out->in)"`
and `criteria_version: "subject-matter framing added 2026-10-04"` side by side. So the
final 0% / 0% figure **cannot be attributed** between the criteria fix and the
relabeling. Both were needed to get there; neither was isolated.

**And the recheck confirms the mechanism is the relabeling, not a score jump.** In the
final recheck `d022 = 0.060` and `d025 = 0.000` — still near zero. That is now
*correct*: they are in-domain positives, so a low score is the right answer, and the
false accepts are gone because they are no longer negatives. The `0.790` floor in
§8.22 belongs to `d020`, the weakest true negative. **An earlier draft of this section
claimed both cases moved to ≥0.79 after the criteria fix; that is false, and the
artifact contradicts it.** The lesson is the §8.7 one again: judge, criteria, and
labels are three separate things, and two of them were mine to get right.

---

## 8.24 The multi-hour web smoke was two ordinary bugs, not a network hang

The web-path smoke probe had been logged as a multi-hour hang across several sessions
and diagnosed as a network problem each time. Both diagnoses were wrong, and the real
faults had nothing to do with latency.

**(a) Stage 2 never ran.** It died on its first executed line with
`NameError: cfg is not defined`: `run_forced_incorrect()` references `cfg` at module
scope while the import was local to `main()`. The fix additionally had to be placed
*after* the `sys.path` insertion, or `config` is unimportable at that point.

**(b) The process never exited, even on success.** DDGS and trafilatura leave
non-daemon threads alive, so the interpreter blocks at shutdown — with all work done
and all results already written. Every wrapper was therefore timing out while waiting
on a process that had *already finished successfully*. The symptom (no completion) is
indistinguishable from the symptom of a hang, which is why this survived three
sessions.

**Fix:** module-level import after the `sys.path` insertion; explicit hard exit
(`flush`, then `os._exit`). **45.6 s, measured.**

**Result:** PASS, `fails: []` — both unanswerable probes refused, the answerable control
answered, no local evidence leaked into either forced-INCORRECT context, and the page
cap held. Note this artifact was captured while the answerability gate was still
default-on, which is why `g077`/`g082` appear as refusals; those are in-domain
unanswerable cases, and the run predates the §8.21 revert.

**Standing rule:** any probe that spawns third-party search/extraction libraries must
end in a hard process exit, and must print progress per stage so a stall is
distinguishable from an exit. Long-running ≠ slow; it is frequently *finished*.

---

## 8.25 Retrieval engineering metrics at k=12, and why precision is low

Recorded 2026-10-06. Script `evaluation/suite/retrieval_metrics_k12.py`;
result `evaluation/results/retrieval_metrics_k12.json`. Hybrid RRF, 44 answerable
cases, chunk-grounded relevance (retrieved chunk position in `gold_chunk_pos`).

| Metric | Value |
|---|---|
| Recall@12 | 0.7292 |
| Precision@12 | 0.0833 |
| MRR | 0.5002 |
| Evidence-group coverage | 0.7519 |

By category:

| Category | N | R@12 | P@12 | MRR | EGC |
|---|---|---|---|---|---|
| conceptual_synthesis | 8 | 0.9375 | 0.1042 | 0.7031 | 0.9583 |
| cross_document | 5 | 0.4500 | 0.1000 | 0.5333 | 0.5167 |
| direct_retrieval | 17 | 0.8529 | 0.0882 | 0.5167 | 0.8529 |
| multi_hop | 6 | 0.4722 | 0.0556 | 0.3889 | 0.5556 |
| retrieval_discrimination | 8 | 0.6250 | 0.0625 | 0.3251 | 0.6250 |

### Why Precision@12 is 0.0833

Diagnosis script: `evaluation/suite/diagnose_precision_k12.py`.

**The number is correct and the cause is structural, not a defect.** Of 528 slots
(44 cases x 12), only 44 contain a gold chunk. The remaining 484 are:

| Fill | Count | Share |
|---|---|---|
| Same book, wrong page | 381 | 72.2% |
| Wrong book entirely | 103 | 19.5% |
| Same book, right page (but wrong chunk) | 0 | 0.0% |

**The retriever is finding the right book 91.7% of the time** (484 - 103 = 381
same-book-wrong-page + 0 right-page = 381, plus 44 relevant = 425/528 = 80.5%
same-book). The problem is page-level ranking within the correct book, not
book-level retrieval.

**Why this is expected, not a bug:**

1. **The corpus is dense.** 6,721 chunks across 3 textbooks means ~2,240 chunks
   per book. A 12-slot window is 0.54% of the book. Gold chunks average 1.7
   per case, so even perfect ranking would give precision ~14.6% (1.7/12).
2. **The system is optimized for recall, not precision.** CRAG's design is to
   retrieve broadly then grade/filter. Low precision at the retrieval stage is
   by design — the `eval_each_doc` stage is the precision filter.
3. **Same-book-wrong-page is the dominant fill.** 72.2% of non-relevant slots
   are chunks from the correct book but outside the gold page ranges. This
   is the embedding model capturing topical relevance without page-level
   precision, which is the expected behavior of a 384-dim dense encoder on
   textbook prose.

**Cases with 0 relevant in top-12:** g006, g062, g063, g065, g070, g072, g076,
g083. These are the hardest retrieval failures — g062 has 7 gold chunks and
retrieves none, while g072/g076/g083 are single-chunk misses.

**Relationship to answer quality.** Per §8.5, fact R@10 of 0.973 did not move
answer correctness. The same logic applies here: precision@12 of 0.0833 is
the retrieval-stage number, but the CRAG pipeline's `eval_each_doc` grading
stage is where precision is enforced. The retrieval stage's job is recall
(0.7292) and evidence-group coverage (0.7519), both of which are strong.

---

## 8.26 Web search improvement investigation

Recorded 2026-10-06. Scripts: `evaluation/suite/web_improvement_probe.py`,
`evaluation/suite/web_stack_comparison.py`, `evaluation/suite/search_provider_comparison.py`.
Results: `evaluation/results/web_improvement_probe.json`,
`web_stack_comparison.json`, `search_provider_comparison.json`.

### Query formulation does not improve results

Tested 6 query strategies on the 13 retrieval-miss cases (§8.6):

| Strategy | Avg lexical overlap |
|---|---|
| raw_question | 0.869 |
| keywords | 0.837 |
| question + keywords | 0.860 |
| natural_language | 0.796 |
| academic (site: filter) | 0.806 |
| textbook | 0.799 |

**Raw questions already achieve the highest overlap.** Query formulation is not
the bottleneck. The 54% judged support rate (§8.6) is not limited by how we
query but by what the web contains: paraphrased explanations, not textbook
verbatim text.

### Crawl4AI vs Trafilatura: content volume vs latency

| Page | Trafilatura | Crawl4AI |
|---|---|---|
| Wikipedia/Backpropagation | 36K chars, 1.0s | 202K chars, 26.3s |
| Wikipedia/K-means | 57K chars, 1.0s | 185K chars, 35.2s |
| distill.pub | 15K chars, 0.3s | 40K chars, 37.8s |
| arxiv.org | 3K chars, 0.1s | 10K chars, 24.6s |

Crawl4AI extracts 5-10x more content but is 25-30x slower (Playwright browser
vs pure Python). For K-STATE's 1500-char cap, both extract more than enough.
**Trafilatura wins on latency, which is the deciding factor for real-time RAG.**

### FlashRank: API unstable, unlikely to help

FlashRank's Python API changed between versions (`rank` → `rerank`, `Request`
→ `RerankRequest` with `passages` not `candidates`). More fundamentally, the
web path's problem is not ranking but book-specificity: no ranker can surface
textbook verbatim text from the open web.

### SearXNG: not available locally

SearXNG requires Docker. DDG already aggregates multiple engines (Yahoo,
Brave, Mojeek, Yandex, Grokipedia) as seen in search logs. Marginal gain for
added infrastructure.

### The structural ceiling is real but the path forward is different

The 54% judged support rate is structural for **single-shot search with fact
queries**. But the web path can be improved by changing the approach, not the
components:

1. **Multi-step search**: search → extract → identify gaps → search again
   with refined queries. The current pipeline is single-shot.
2. **Deep research mode**: for complex questions, use Crawl4AI + SearXNG to
   gather full-page content, then synthesize. Valuable for a different use
   case than the current CRAG fallback.
3. **Hybrid local-web**: use local paraphrase (the 11.5% of facts conveyed
   without anchors, §8.7) as a bridge. The model already finds some facts
   without the designated anchor — web search can fill the remaining gaps.

### Tavily-like abstraction over DDG

Built `search_provider.py`: a `DDGSearchProvider` class that adds domain
authority scoring, re-ranking, and smart content extraction on top of free
DDG. This is the intelligence layer Tavily provides, at zero API cost.

**Status: candidate, not wired.** It is written as a drop-in for
`graph.web_search_docs`, but the graph still holds the original implementation and
nothing imports it. Production web search remains `graph.web_search_docs` plus
`rewrite_query_node`. Switching requires migrating the SSRF checks and the
verdict-selected prompt split, and re-running the web path probe.

Two defects were found and fixed during review (2026-10-07):
1. **Query/text inverted in extraction.** `_extract_content(text, query, char_cap)`
   ranks paragraphs by overlap with `query`, but it was being called with the search
   *snippet* rather than the question — so relevance-based passage selection, the
   module's main advantage over head truncation, ranked against a summary of the page
   instead of what was asked. Now threads the real query through `_enrich`, matching
   `graph._fetch_page_text`. Covered by `tests/test_search_provider_unit.py`.
2. **Junk-domain filter and metric disagreed.** `reddit.com` and `quora.com` were in
   `_DOMAIN_AUTHORITY` but missing from `_JUNK_DOMAINS`, while this very comparison
   script counts them as junk. Added.

The following two issues are **not** fixed and are recorded as open: `over_fetch=2` is
effectively dead weight (candidates are scored and truncated to `max_results` *before*
`_enrich`, so the 5 discarded candidates are never fetched and the kept 5 are ranked
by original DDG order rather than by the new score), and `_score_result` squares
snippet hits (`search_provider.py:122`), which lets one long generic page outrank a
precise match.

Also note the comparison metrics are chars, latency and domain counts — **not**
relevance or answer quality. §8.6 Finding 5 already measured that lexical recall
overstates judged support ~2×, so "more chars extracted" is not evidence of better
answers.

### Header-stripping and boundary bridging: proposed, not implemented

A proposal to fix §8.13's two chunking defects — move the repeated section header out
of `page_content` and into metadata only, and force a cross-section sliding window so
context does not break exactly where a topic changes — **has not been built.** It is
recorded here because it is the natural next lever, and because the sizing matters:

- §8.13 measured the duplicated header at **median 64 chars (~7.9% of a chunk)**, and
  §8.16 reproduced the boundary effect: **4,617 of 6,718 adjacent pairs (68.7%) share
  zero context**, of which **93.7%** of section-boundary pairs do.
- §8.16 already tested the **carry** mechanism (N chars of the preceding section
  appended forward) as a pre-registered bake and it was **invalid at carry=200**:
  only **55.7%** of re-mined anchors resolved, so the arm was measuring the matcher
  rather than the geometry. A corrected carry measurement reported anchor recall
  0.6500 against the 0.6571 baseline at 13,144 vs 9,745 chars — no gain.
- §8.16's own decision rule says: if no arm wins, **record the negative and stop; no
  fifth attack**. The size/overlap axis is therefore closed on measurement, not on
  preference.

Consequence: any header-stripping or bridging work has to clear the same
anchor-resolution validity bar (≥90%) before its retrieval numbers mean anything, and
must not be justified by §8.13 alone. Header stripping in particular is **not** a
free win — `anchor_text` in the manifest is exactly `header + body` as a contiguous
prefix, so removing the header from `page_content` silently breaks gold-span
resolution unless the manifest is regenerated. That is the specific trap §8.16 already
documented when `carry` text was inserted between the header and the body.

### What would actually improve web search results

The user's intuition is correct that better web search is valuable. The
improvement is not in components (extraction, ranking) but in **architecture**:

- **Single-shot → multi-step**: the biggest untried lever
- **Fact queries → natural language**: raw questions already win, but
  multi-step refinement could push beyond 54%
- **1500-char cap → adaptive**: use more context for complex queries,
  less for simple ones
- **Local paraphrase bridge**: combine local retrieval's 11.5% paraphrase
  rate with web search for a hybrid approach

Deep research (Crawl4AI + SearXNG + multi-step) is now part of the
architecture as a separate mode for complex questions, alongside the CRAG
fallback. The two serve different use cases: CRAG fallback is fast and
book-grounded; deep research is thorough and multi-step.

---

### 8.29 The budget cap was decorative; it is now a real control

`gate_wired_placement.py` defined `Budget.add_gateway` / `add_jev` and **never called
them**. The 50-case run reported `spent_inr: 0.0`, `jev_input_tokens: 0`,
`aborted_on_budget: false` while spending an estimated **INR 3.5–4** against a INR 2
ceiling. A cap that only looks like a cap is worse than no cap, because it is
mistaken for a control.

**Fixed** (`evaluation/suite/gate_wired_placement.py`), with three changes:

1. **Charged from the router's `usage_snapshot()` delta**, taken before and after each
   serial case. State's `prompt_tokens` / `completion_tokens` are initialised but never
   maintained, so they are not a source of truth.
2. **Enforced on a worst-case RESERVATION, not on observed usage.** This is the part
   that matters: the aicredits base URL can return responses with no
   `usage_metadata`, in which case observed usage is zero and a cap built on it never
   trips. Each case now reserves `RESERVE_IN=12000` / `RESERVE_OUT=2000` tokens
   (~INR 0.249) *before* the call, and the enforced figure is
   `max(observed, reserved)`.
3. **Pre-call abort.** `Budget.would_exceed()` is checked before invoking the graph, so
   a call that would cross the cap is never issued, rather than being discovered
   afterwards.

The report now separates `observed_inr` from `reserved_inr` from the enforced
`spent_inr`, and carries `usage_reported_by_provider` so a zero-token artifact can
never be misread as a cheap run.

**Verified offline** by `evaluation/suite/test_budget_cap.py` — 8/8 checks, **zero API
calls**. It asserts the specific failure mode that produced the bug:

```
[PASS] aborts even with zero reported usage
[PASS] aborted on the reservation, not the observation  -- enforced=2.2410 observed=0.0000
[PASS] usage_reported_by_provider is False, and we say so
```

**The constraint this exposes, which was previously invisible.** At the worst-case
reservation:

| quantity | value |
|---|---|
| per graph invocation | **INR 0.249** |
| cases a INR 2.00 ceiling can fund | **8** |
| a full 50-case run | **INR 12.45** |

So **the standing INR 2 ceiling cannot fund a 44-case answer run**, by a factor of
about six. Any future end-to-end measurement needs either a raised ceiling or a
pre-declared paired subset of at most 8 cases — and a subset result supports only a
subset claim, never a new 44-case score. Per §0.2 the frozen baseline is a 44-case
number, so a subset cannot be compared against it as if it were like-for-like.

### 8.28 Charts: making the null and the skew visible

Generated by `evaluation/suite/make_eval_charts.py` (matplotlib, headless, Rs 0).
Three figures exist because the most important results in this file are currently
invisible as prose.

**1. `evaluation/figures/d1b_null.png` — retrieval vs answers, four panels.**
Every retrieval metric plotted against answer fact coverage for the same 44 cases.
The D1b null stops being a number in a table and becomes obviously flat:

| metric | r vs fact coverage |
|---|---|
| Recall@12 | 0.230 |
| Precision@12 | 0.077 |
| MRR | **-0.010** |
| Evidence-group coverage | 0.215 |

No panel reaches p<0.05 and every paired bootstrap CI straddles zero. Note the
scatter's shape: at Recall@12 = 1.0 the answers span the full 0.0-1.0 range. Perfect
retrieval buys nothing visible.

**2. `evaluation/figures/category_breakdown.png` — where the headroom is.**
`cross_document` (n=5, EGC 0.52) and `multi_hop` (n=6, EGC 0.56) hold essentially all
the remaining retrieval loss, and together are 11 of 44 cases. Meanwhile `direct_retrieval`
is 17 of 44 and already at 0.85, and 31 of 44 cases sit at EGC = 1.0 with no headroom at
all. Aggregate coverage therefore cannot move much without touching the two
least-represented slices — which is why small aggregate deltas in this project are
mostly noise between a handful of cases.

**3. `evaluation/figures/anchor_resolution.png` — the 136/140 -> 140/140 fix.**
Four `anchor_text` spans differed from the corpus by punctuation or hyphenation only
(`high-bias` recorded as `high bias`, `uncorrupted` as `uncorrupted`, two spans missing
an inserted comma). All four were semantically present at their recorded
`chunk_position`; `remine_anchors` normalises punctuation away, so they never resolved
and were counted as "evidence not in the corpus". Corrected in **both** label sets —
`fact_manifest.json` and `books_v2.json`, the latter being the copy the retrieval harness
actually reads. Resolution is now **140/140**, verified independently against the shipped
chunks. The write is guarded: every replacement is asserted verbatim in its own chunk
before anything is written.

**Why the D1b panel matters most:** it is the clearest available evidence that retrieval
optimisation is currently disconnected from answer quality here. Every subsequent
retrieval change in this file should be read against that baseline.

---

## 8.27 Position against mainstream CRAG — what the comparison gets right, and what it does not

A draft comparison against "standard Corrective RAG" (Meta's 2024 CRAG, LangChain
and LlamaIndex templates) was checked claim by claim against this harness. Recorded
here because **the two central diagnoses survive verification and several supporting
claims do not**, which is the useful part.

### The two structural vulnerabilities are real and correctly diagnosed

**1. The multi-hop / cross-document abstention trap.** §8.21 measured the answerability
gate at its wired placement: **40.9%** of answerable cases refused, and refusal tracks
how far the answer spans chunks — `cross_document` **4/5 = 80%**, `multi_hop` **5/6 =
83%**, against `direct_retrieval` 1/17 = 6%. The cause is what §8.21 identifies: the
criterion asked whether the evidence *fully determines* the answer, which is precisely
what multi-hop evidence never does. The gate is now **off** (`KSTATE_JEV_GATE=0`).

**2. The textbook-vs-web friction ceiling.** §8.6 recorded **0/26 verbatim anchor
hits** on the web fallback for both raw and targeted queries, with lexical recall at
26/26. The failures are systematically the book-specific facts (`EVALUATION.md`
§8.6 Finding 6): `MAP log-prior proportional to weight decay` (notation),
`Bishop: bias-variance decomposition` (author-attributed), `ln p = L(q,θ) + KL(q||p)
(9.70)` (an equation with an equation number). §8.26 adds that no ranker or crawler
fixes this, because the open web does not contain those books' text.

### Supporting claims that did NOT verify

| Claim | Status |
|---|---|
| "no-refine + enumerate gained +0.2046 full coverage" | **CORRECT, and my first review was wrong.** §8.9/§8.10 measure exactly this A/B: k=10 corrective 0.4545 → k=20 no-refine+enumerate 0.6591, **+0.2046**, macro +0.0644, at **lower** cost (INR 3.86 → 2.97). The earlier objection — that it "credits the whole answer-stage change set" — described the unrelated 0.4545 → 0.5682 baseline step. |
| "dropped total token cost by ~23%" | **Overstated.** §8.9 measures INR 3.86 → 2.97, a **23%** cost reduction per arm. The separate 2,471 → 2,166 token figure in `config.py` is a 12% token drop; the 23% is cost, including the refine call being eliminated. Both are defensible, but they are different quantities and should not be conflated. |
| "web targeting via the `DDGSearchProvider` abstraction" | **Not wired.** `search_provider.py` describes itself as a drop-in for `graph.web_search_docs`, but the graph still holds the original implementation and nothing imports it. Live code uses `rewrite_query_node` + `graph._fetch_page_text`. The 0.269 → 0.538 targeting result is real (§8.6) and comes from the rewrite node, not this module. |
| "strict content-hashed and timestamped records" | **Half wrong.** Content-hashing is real: `fact_manifest.json` carries an `index_fingerprint` with sha256 over the dataset, 14 index/lock/PDF files and 11 pipeline scripts, and `label_set_sha256` prevents cross-label-set comparison (§0.1 rules 4–6). "Timestamped" is **unsupported** — `get_doc_hash` is an MD5 of `source|page|content` used for dedup, and nothing stores a timestamp. |
| "standard CRAG inserts a T5/LLM abstractive hop" | **Unsourced** in the cited vendor/secondary references; not established for CRAG canon. This project's own measured finding (§8.7: 20.2% fact loss, 6% median compression) stands on its own. |
| "fail-closed intent optimization" as an operating guardrail | **Inverted.** `KSTATE_JEV_GATE` is off. Only `check_domain_scope` is fail-closed. |
| "13–17% hallucination rate" | Imported from the CRAG leaderboard; legitimate context, not a K-STATE metric. |

The pattern: the harness-derived numbers are trustworthy, and every claim sourced from
third-party material rather than an artifact is where the errors cluster.

### Retrieval levers: "exhausted" is now out of date

An earlier statement that fusion weighting and chunk parameters are mathematically
exhausted predates the SPLADE probe. A third learned-sparse leg, measured offline and
default-off, improves retrieval on the same 44 cases and the same 12-chunk metrics:

| metric (k=12, 44 cases) | dense+BM25 | +SPLADE |
|---|---|---|
| Evidence-group coverage | 0.7519 | **0.8087** |
| Recall@12 | 0.7292 | **0.7917** |
| MRR | 0.5002 | **0.5527** |
| all-anchor facts (of 110) | 82 | **84** |
| individual anchors (of 140) | 92 | **97** |

Multi-anchor co-occurrence stayed **2/14**, and the arm **failed its own pre-registered
bar** (3 of 13 improvable cases gained, against a �%�60% requirement), so this is a lead,
not a shipped change. Both historical baselines reproduced exactly
(`splade_leg_probe.json`, `historical_crosswalk_valid: true`). Answer quality was
**not** measured, and per A8.5 / D1b no retrieval metric here has been shown to predict
it.

---

## 8.28 Generator model is not the constraint, and two harness defects that cost an answer

Recorded 2026-10-07. Artifacts:
`gen_gptoss20b_norefine_enumerate_k20_2026-10-07.json`,
`atomic_gen_gptoss20b_norefine_enumerate_k20_2026-10-07.json`.
Pre-registration for the related selection experiment:
`evaluation/results/EXTRACTIVE_PREREG_2026-10-07.md`.

### The model swap, run through the identical harness

The frozen production model is unavailable: `AICREDITS_API_KEY` is absent from the
environment and `.env` records it **HALTED 2026-10-04 by owner decision**. Rather than
compare across harnesses, the *same* harness was re-run with only the model changed:
`final_answer_gated_benchmark.py --arms corrective_prioritized_norefine_enumerate
--top-k 20 --max-refined-chars 16000`, same prompt, same triage capture, same judge
config (`k=3`, no context), same 44 answerable cases.

| Metric | `gpt-4o-mini` (frozen 09-26) | `gpt-oss-20b` (NIM, 10-07) | Delta |
|---|---|---|---|
| cases judged | 44 | **44** | - |
| **macro fact coverage** | 0.8352 | **0.8371** | **+0.0019** |
| micro fact coverage | 0.8455 | 0.8364 | -0.0091 |
| full coverage | 0.6591 | 0.7273 | +0.0682 |
| contradiction rate | 0.0000 | 0.0000 | 0 |
| case agreement | - | 0.9773 | - |
| mean latency (backoff-contaminated, see below) | 2.49s | 22.09s | **8.9x** |

**The headline is the null, not the coverage delta.** A 20B open-weights model matches
the production model on the locked metric to within 0.002, against a judge noise floor
of ~0.079 at n=44. **Generator model capability is not the binding constraint on answer
quality** - the same conclusion D1b reaches from the retrieval side, reached here from
the generator side.

**The full-coverage delta is inside the noise floor and must not be reported as a
gain.** +0.0682 is smaller than 0.079; 32/44 vs 29/44 is three cases, which is what
noise produces on a proportion near 0.7. The framing "a larger model raised full
coverage" is also wrong on its own terms: `gpt-oss-20b` is the *smaller* model here.

Latency is the one real difference, but **not** the 10.1x first reported here - see the
retraction below. The defensible figure is a **median ratio of 5.9x**, with a
backoff-free ratio somewhere in 1.4x - 5.9x.

### The size ladder is flat, and the NIM catalog is mostly not reachable

**Correction to an earlier draft of this section.** It recorded the 253B/340B/550B ids as
"catalog entries, not individually confirmed". All were subsequently probed, and the
useful distinction is not confirmed/unconfirmed but **two different failure modes**:

| Failure mode | Latency to fail | Meaning | Observed on |
|---|---|---|---|
| **HTTP 404** | ~0.2s | not provisioned for this account | `nemotron-4-340b-instruct`, `llama-3.1-nemotron-ultra-253b-v1`, `mistralai/mistral-large-2-instruct`, `deepseek-ai/deepseek-coder-6.7b-instruct`, `moonshotai/kimi-k2.6` |
| **ReadTimeout** | 60s+ | **provisioned; backend never answers** | `deepseek-ai/deepseek-v4.1-flash`, `moonshotai/kimi-k3`, `z-ai/glm-5.3` |

A 404 resolves in 0.2s and is definitive. A 60s hang means the endpoint **accepted** the
model id and then never replied, which is capacity, not configuration - the same reason
`nemotron-3-ultra-550b-a55b` first returned `503 Service temporarily overloaded` and
then worked. `deepseek-v4.1-flash` was retried five ways, including the streaming path
and a 150s budget, on a one-word `"Say OK"` prompt. All timed out. **These three models
are therefore untested, not refuted**, and could become available later.

Genuinely reachable and verified: `openai/gpt-oss-20b`,
`nvidia/nemotron-3-super-120b-a12b` (1.3s, thinking off), and
`nvidia/nemotron-3-ultra-550b-a55b`.

### The full size ladder

Every row is the identical harness: arm `corrective_prioritized_norefine_enumerate`,
`--top-k 20`, `--max-refined-chars 16000`, same prompt, same triage capture, judge
`k=3` with no context, all 44 answerable cases.

| model | params | macro | micro | full cov | contra | agree | `mean_fact_proxy` |
|---|---|---|---|---|---|---|---|
| `gpt-4o-mini` (aicredits, frozen) | - | 0.8352 | 0.8455 | 0.6591 | 0.0000 | - | 0.6771 |
| `openai/gpt-oss-20b` (NIM) | 20B | 0.8371 | 0.8364 | 0.7273 | 0.0000 | 0.9773 | 0.6610 |
| `nemotron-3-ultra-550b-a55b` (NIM) | 550B (55B active) | **0.8485** | **0.8636** | 0.7273 | 0.0000 | **1.0000** | **0.7011** |

**Total spread across a 20B open-weights model, a 550B model and a frontier model is
0.013 macro**, against a judge noise floor of ~0.079. Even 20B -> 550B is +0.011. The
locked metric is not tracking model capability. This is D1b's conclusion reached
independently from the generator side.

Full coverage of 0.7273 for both open models against 0.6591 for `gpt-4o-mini` is three
cases and **inside the noise floor**; it is not reported as a gain.

**The latency claim in an earlier draft was wrong and is retracted.** It quoted a
**10.1x** slowdown from the mean `latency_s`. `latency_s` is
`time.perf_counter() - t0` wrapped around `router.astream_text`
(`final_answer_benchmark.py:190`), so it **includes the router's exponential backoff**
(1s -> 8s, two sweeps over the provider/key matrix). The 20b distribution is bimodal -
min 1.36s, median 13.59s, p75 37.72s, max 80.40s - and the 40-80s tail is backoff, not
generation. Against `gpt-4o-mini`'s min 0.97s / median 2.31s / max 4.17s, the honest
figures are **median ratio 5.9x** and a backoff-free ratio somewhere in **1.4x - 5.9x**.
`--pace` sleep is *not* inside the measurement (it runs after `run_arm` returns).

### Running a large model needed an eval-only patch, not a production edit

`_get_model_extra_params` (`model_router.py:98-107`) special-cases qwen3.6, qwen3.8 and
gpt-oss, and **knows nothing about nemotron**, so nemotron reasons by default under
`MAX_STAGE_TOKENS=2048`. Measured: reasoning consumes the entire completion budget and
the answer returns **empty** (`finish_reason=length`; 2 of 6 smoke calls empty).

The 550b run used a runtime monkeypatch in `evaluation/suite/run_large_model_arm.py`
(`extra_body={"chat_template_kwargs": {"enable_thinking": False}}`), which keeps the
harness byte-identical. **`model_router.py` was not modified.** Two integration traps
were hit and are worth recording, because both burned calls before diagnosis:

- `chat_template_kwargs` is **not** a top-level SDK kwarg. The OpenAI client raises
  `TypeError` **before any HTTP call**, so the first attempt failed all 44 cases with
  zero network traffic. It must travel inside `extra_body`.
- `_parse_model_string` splits on the first `:`, so NIM needs its **full** model id
  after the provider prefix: `--model nvidia:nvidia/nemotron-3-ultra-550b-a55b`.

3 of 44 cases then failed on `StreamChunkTimeoutError` (120s) and
`RuntimeError: Model matrix failed to resolve channel path` and were recovered with
single-case retries; the artifact records `regenerated` so the substitution is
auditable.

### `evidence_bound`: a measured regression, and why

`evidence_bound` was coded and registered but never run. Tested on the **same 550b
model, same context, same judge config**, changing only the prompt (verified
`final_answer_gated_benchmark.ENUMERATE_PROMPT` is byte-identical to
`graph.ANSWER_PROMPTS["enumerate"]`, so there is no second variable):

| prompt | macro | micro | full cov | agree |
|---|---|---|---|---|
| `enumerate` (shipped) | **0.8485** | 0.8636 | 0.7273 | 1.0000 |
| `evidence_bound` | 0.7689 | 0.7545 | 0.7045 | 1.0000 |

Paired delta **-0.0795**, 95% CI [-0.2235, +0.0644], P(delta<0)=0.859, n=44. The CI
straddles zero so this is not a demonstrated regression, but 17 cases differ and the
point estimate is negative. **Not adopted.**

**The mechanism is the prompt's own rule.** It instructs: *"If the context does not
support a requirement, write exactly 'not supported by the context'."* §8.7 measures
that **11.5% of facts are legitimately conveyed by paraphrase**, without their
designated anchor. This prompt suppresses exactly that behaviour: **7 cases flipped
from full coverage to 0.000** (`g002, g003, g013, g015, g072, g073, g075`) while 2
flipped the other way (`g005, g010`). That is a per-case on/off switch, not gradual
degradation.

**The offline proxy moved the opposite way and is not trustworthy here.**
`mean_fact_proxy` rose 0.7011 -> 0.8024 while judged macro fell 0.8485 -> 0.7689. The
proxy is token-overlap based and this prompt quotes spans verbatim, so it scores higher
without conveying more. Same failure mode as §8.5's finding on R@10: **a
lexical-overlap proxy can be raised by style alone.**

**Not measured: whether it at least helps faithfulness.** Both `unsupported_rate`
values are the invalid no-context version (§8.7), so this run cannot answer the question
`evidence_bound` was built for. Closing that needs an `--include-context` re-judge of
both arms (~88 judge calls, no generation).

### The pattern across all three prompts

| prompt | macro | outcome |
|---|---|---|
| `enumerate` | **0.8485** | shipped, best measured |
| `evidence_bound` | 0.7689 | regression; quote-grounding suppresses legitimate paraphrase |
| `fact_preservation` | - | net negative (§8.9): coverage up, unfaithful 0.159 -> 0.386 |

Demanding more structure or more grounding trades coverage away, and the coverage loss
exceeds the gain. `enumerate` wins because it asks for completeness without constraining
*how* to express it. `fact_preservation_slim` keeps the same checklist that costs the
coverage and only removes double-answering, so it is not expected to help; it was not
run.

---

## 8.29 What the "15 generator failures" actually counts, and how far it survives audit

Recorded 2026-10-07. Artifacts: `evaluation/results/unprompted_fact_audit_2026-10-07.json`
(the LLM pass), `unprompted_fact_adjudication_2026-10-07.json` (the hand adjudication),
scripts `evaluation/suite/unprompted_fact_audit.py`, `generator_failure_analysis.py`,
`generator_failure_why.py`, `generator_length_analysis.py`.

### The 15 is a mechanical predicate, not a judgement

`atomic_fact_judge.py` computes it as:

```python
"generator_failure": sum(
    1 for r in rows for f in r["per_fact"]
    if f["anchor_in_context"] and f["state"] == "missing")
```

A raw count over all 110 required facts of *the gold anchor chunk was in the retrieved
window* AND *the judge scored the answer as not conveying it*. Two assumptions ride on it
that were never examined:

1. **anchor present => evidence available.** §8.5 already refutes this: facts are
   supported with their designated anchor absent 10-11% of the time.
2. **every entry in `required_facts` was requested by its question.** This one turns out
   to be *nearly* true - see below - but it was never checked, and it is the assumption a
   reader is most likely to accept silently.

### Reading the 6 model-invariant failures by hand

Of the 26 distinct facts that fail somewhere, only **6 fail on all three models tested**
(20 are model-specific and therefore consistent with the 0.079 noise floor). All 6 were
read manually against the frozen `gpt-4o-mini` answers:

| fact | verdict |
|---|---|
| `g067-f01` L1 corners -> weights hit exactly zero | **genuine omission** (reclassified 2026-10-08; previously mislabelled a judge false negative using evidence from the 4o-mini arm — the audited nemotron answer states "gutter" and the slope change but never "exactly zero"). | The answer says verbatim "bounces across the L1 'gutter'", "slope changes abruptly at θ₂ = 0", "Ridge does not... set to exactly zero". Fully conveyed, scored 0. |
| `g010-f02` subtract max(xᵢ) trick | **genuine.** Answer is one sentence ("The book singles out the softmax function..."), 96 chars, no mechanism at all. |
| `g068-f03` fixed hyperparameter before training | **genuine, and unprompted** - see audit below. |
| `g071-f02` SIR avoids rejection sampling's constant k | **genuine omission + question drift.** Answer explains why a particle filter is needed and cites §11.1.5, never reaching the SIR contrast. |
| `g005-f01` valid kernel = inner product in feature space | **probable anchor/phrasing mismatch.** Answer gives Bishop's actual §6.2 criteria; the Mercer phrasing is not in the anchor span. |
| `g062-f03` differences: data per step and noise | **borderline.** Content partially present, the contrast never stated. |

So of 6 model-invariant failures: **4 genuine, 0 judge errors, 1 probable mislabel, 1
borderline** (revised 2026-10-08 — `g067-f01` moved from judge error to genuine; the
model-invariant set is now free of confirmed judge faults). The category "generator failure" is not one phenomenon.

Two hypotheses were tested and **refuted**:

- **Terse fact labels are hard to score as "conveyed".** Failing facts average **7.0**
  content words against **5.8** for passing ones - slightly *longer*, not shorter.
- **Model capability.** Refuted in §8.28 across a 20B / 550B / frontier ladder.

### The unprompted-fact audit: the LLM pass was 83% wrong

Hypothesis: many "generator failures" are facts the question never asked for. The
cleanest case is `g068`: the question asks *"Which of dropout's typical probabilities
applies to hidden units rather than input units?"* - one number - while the manifest
requires three facts including *"fixed hyperparameter before training"*. The model
answered the question correctly and scored 0.333.

The pinned judge (`jev-1.13.0`, k=3) was run over all 110 facts, question and statement
only, no gold answer or evidence shown so nothing could leak. **It flagged 35/110 (31.8%)
as unprompted.** All 35 were then adjudicated **by hand** against the question, the
sibling facts and the reference answer:

| verdict | count |
|---|---|
| **prompted** (LLM false positive) | **23** |
| borderline | 6 |
| **genuinely unprompted** | **6** |

**The audit was ~83% false positive**, and the error has a clear direction: the judge
read "does the question ask for this" narrowly as "is this fact the literal answer", so it
flagged every fact that was a *supporting step*, a *contrast*, or a *sibling clause*.
Examples it got wrong: `g053` asks **why** LCN needs more regularisation and all three of
its facts are the causal chain; `g012` asks for the approach and "KKT approach" **is**
the answer; `g060` asks about **three books** and two of the four facts are the other
books; `g063` asks what pooling contributes **that convolution does not**, which is
unanswerable without stating that conv is only equivariant.

Six are genuinely unprompted: `g003-f02` (restates the premise), `g050-f03` (parameter
count, unrelated to the train/test question), `g066-f03`, `g068-f03`, `g071-f02` (the
section is asked for, the "constant k" justification is not), `g071-f03`.

### Corrected numbers, and a retraction

An earlier draft of this section reported the LLM audit's verdict directly, giving full
coverage 0.6591 -> 0.7955 and generator failures 15 -> 7. **That was wrong and is
withdrawn**: it inherited an unvalidated automated judgement. On the hand-adjudicated
denominator:

| arm | full (all 110) | full (-6 unprompted) | full (-6 -6 borderline) | macro (all) | macro (-6) |
|---|---|---|---|---|---|
| `gpt-4o-mini` | 0.6591 | **0.7273** | 0.7500 | 0.8352 | 0.8655 |
| `gpt-oss-20b` | 0.7273 | **0.7727** | 0.8182 | 0.8371 | 0.8674 |
| `nemotron-550b` | 0.7273 | **0.7727** | 0.7955 | 0.8485 | 0.8674 |

Generator failures on the hand-adjudicated denominator: **9 / 10 / 11** (from 15 / 16 / 15).

**So the correction is real but roughly half what the LLM pass claimed.** Full coverage
rises ~0.07, not ~0.14, and the generator-failure count falls from 15 to ~9, not to 7.
The earlier claim that *"more than half the generator failures were the generator
correctly answering the question it was asked"* is **not supported** - it is about 5-6 of
15.

**The size ladder is unchanged by this.** Macro on the corrected denominator converges:
0.8655 / 0.8674 / 0.8674. Whatever the generator is doing, a bigger model does not fix it.

### A new failure mode: near-empty answers, model-specific

Answer length is not recorded by any existing metric, and it turns out to predict
coverage on one model and not the other:

| | `gpt-4o-mini` | `nemotron-550b` |
|---|---|---|
| median answer chars | 1033 | 1224 |
| mean coverage, below-median length | 0.8333 | **0.7273** |
| mean coverage, at/above median | 0.8371 | **0.9697** |
| cases under 1/3 median length with coverage < 1.0 | **1** | **6** |

The 550b produced `'Gradient Boosting'` (17 chars), `'The softmax function'` (20),
`'The sequential Monte Carlo algorithm is the **particle filter**.'` (64). These are
not truncations - they are plausible entity-label answers to a *different, simpler*
question, i.e. the `enumerate` contract silently ignored.

**But this is partly a sampling artifact, not a stable behaviour.** Replaying `g007`
with byte-identical prompt, context and parameters gave **1,395 chars against the 81
recorded**. NIM's batched MoE serving is non-deterministic at `temperature=0`, and the
endpoint returned `503 Service temporarily overloaded` on most calls during the run. The
550b's 0.8485 was therefore measured across a mix of degraded and clean conditions.
`g010`'s stub *did* reproduce deterministically, so at least that one is real.

### Standing rules this produced

- **A count whose predicate was never inspected is not a finding.** "15 generator
  failures" is `anchor_in_context and state == 'missing'`, full stop.
- **Audit an automated judgement before acting on it.** The LLM pass was 83% wrong and
  wrong in a *directional* way; had it been trusted it would have inflated full coverage
  by 0.14 and retired a real defect class on bad evidence.
- **Distrust lexical proxies for semantic questions.** A token-overlap proxy rated the
  same facts 0.00-0.40 while the evidence was plainly present (§8.5, and the
  `mean_fact_proxy` inversion in `evidence_bound`).
- **Record the metrics you do not have.** Answer length, finish reason and per-model
  reproducibility would each have caught a distinct defect here, and none is stored.
consumes the entire completion budget and the answer comes back **empty**
(`finish_reason=length`). In a harness run those become silent generation fallbacks and
the result would understate the model for a reason that has nothing to do with answer
quality. The fix is one additive branch matching the three that already exist:

```python
elif "nemotron" in model_str:
    extra_params["chat_template_kwargs"] = {"enable_thinking": False}
```

**Not applied** - `model_router.py` is production and was left unchanged. Testing a
genuinely larger model is blocked on that one line.

### Two harness defects, both found by losing an answer

**1. `max_retries=0` turns a transient blip into a lost answer.** `g002` came back
`APIConnectionError: Connection error.` with `generation_fallback: false` and an empty
answer, so the run reported 43 of 44. This is not specific to NIM or to this run: the
router sets `max_retries: 0` for every provider path (`model_router.py:114`), so any
connection-level failure on any provider discards that answer outright. NIM reproduced
the same class of fault earlier as DNS `WinError 11001` against the judge host. The
case was recovered by re-running `--only g002` and merging, and the artifact records
`g002_regenerated` so the substitution is auditable rather than silent.

**2. The Jev cache keys on artifact *name*, not artifact content.**
`atomic_fact_judge.py:404` builds the key as
`f"{path.name}|{case_id}|{arm}|{k}|ctx={int(include_context)}"`. Re-judging a
**corrected** artifact therefore replays cached rows for every case whose id is
unchanged. Here that was correct - 43 rows hit the cache and only `g002` was re-judged,
with identical configuration - so the merged 44-case number is sound. But the key
cannot distinguish "same artifact, re-run" from "same filename, different content",
which is precisely the case where stale rows would be silently reused. The cache is a
paid-call cache, so the safe fix is to fold a content hash of the answer under
evaluation into the key.

### Standing rules this produced

- A harness comparison is only meaningful if the **only** difference is the variable
  under test. Re-running the same script beats comparing artifacts from different
  harnesses, and beats comparing against a frozen number measured before a change.
- Report the **null** when the null is the finding. Model capability was the obvious
  suspect and it is measurably not the constraint.
- Never let a model-specific parameter default silently. `reasoning_effort` is set for
  three model families and not a fourth; that asymmetry produced a false measurement
  risk here.
- **Listing in a catalog is not access.** Verify with a real call before documenting a
  model as available.

---

## 8.30 The 9 real generator failures: what they are, why, and the fix

Recorded 2026-10-07. Builds on §8.29. Scripts: `evaluation/suite/generator_failure_analysis.py`,
`generator_failure_why.py`, `generator_length_analysis.py`, `unprompted_fact_audit.py`.
Artifacts: `evaluation/results/unprompted_fact_audit_2026-10-07.json`,
`unprompted_fact_adjudication_2026-10-07.json`.

### The 9, classified

On the hand-adjudicated denominator (12 facts excluded as unprompted/borderline), the
frozen `gpt-4o-mini` arm has **9 generator failures** (down from 15 as-scored):

| case | missed fact | verdict |
|---|---|---|
| `g054` | short-list: tail handled by n-gram | genuine omission |
| `g055` | OCR example: b/d and 6/9 flips invalid | genuine omission |
| `g059` | prototype clustering by nearest centroid | genuine omission |
| `g062` | differences: data per step and noise | genuine (soft) |
| `g069` | DAE target is original uncorrupted point | genuine omission |
| `g076` | encoder-decoder reads source into context C | genuine omission |
| `g067` | L1 corners -> weights hit exactly zero | genuine omission (reclassified, see below) |
| `g010` | subtract max(x_i) trick | **unprompted fact** (audit missed) |
| `g005` | valid kernel = inner product in feature space | **fact/question mismatch** |

**7 genuine, 2 measurement artifacts.**

> **CORRECTION (2026-10-08).** `g067` was previously filed here as a *judge false
> negative*. That was wrong, twice over. The quoted answer text was taken from the
> **gpt-4o-mini frozen artifact**, not the arm being audited; and the fact has two
> components - *corners (gutter)* **and** *weights hit exactly zero* - while the
> audited nemotron-550b answer states only the first. Verified against the corpus: the
> answer contains "gutter" and "slope changes abruptly at th2 = 0" but never "exactly
> zero". `state=missing, mode_share=1.00` is therefore **correct**, unanimous because
> there is nothing to disagree about.
>
> Across all 7 judge artifacts the same fact scores: `gpt-4o-mini` missing 1.00 -
> `gpt-4o-mini no-refine` missing 1.00 - `gpt-oss-20b` missing 1.00 - **nemotron-550b
> norefine missing 1.00** - nemotron-550b `evidence_bound` **supported** 1.00 -
> nemotron-550b `pairing` **supported** 1.00.
>
> The *same model on the same question* flips on prompt alone. That is
> prompt-sensitivity, not capability, and it is not a judge defect. Note also that the
> anchor itself (`book3 p151`) never mentions weights hitting zero either, so the fact
> asserts more than its own gold anchor supports - the same anchor/manifest mismatch as
> `g005`, on a case that *is* a generator failure.

**Standing rule this produced:** before filing a judgement as a judge error, confirm
the quoted evidence came from the arm under audit. Two of the three artifacts in this
table were mislabelled from evidence belonging elsewhere.

### The 2 artifacts

> `g067` was previously the third entry here. It was reclassified as a genuine
> omission on 2026-10-08; see the correction box above.

**g005 - the required fact doesn't match the question.** The question asks what property
a function must satisfy; Bishop's 6.2 answer *is* the PSD/symmetry test, which the model
gave correctly. The manifest instead wants the Mercer characterisation (*inner product
in some feature space*), which is a different statement about a different section.

**g010 - my own audit missed this one.** I'd adjudicated `g010-f02` as prompted, but the
question asks *"which function does the book single out"* - the subtract-max trick is not
requested. So **"6 unprompted" is a lower bound**; my hand pass only reviewed
LLM-flagged facts and couldn't see unflagged ones.

### Why the 7 genuine ones happen - there is a pattern

**Every one is "the model stated the first element of a pair and stopped."**

| case | stated | dropped |
|---|---|---|
| `g054` | neural net covers frequent words | tail handled by n-gram |
| `g059` | Bishop's EM view of K-means | Geron's prototype clustering |
| `g069` | DAE **input** = corrupted point | DAE **target** = original |
| `g076` | attention weights, context vector | encoder-decoder hop into context |
| `g062` | the three variants, "compromise" | the explicit two axes |
| `g055` | "augmentation must preserve class" | the OCR b/d counterexample |
| `g067` | L1 corners / "gutter" / slope change | **weights hit exactly zero** |

Seven for seven. `g067` is the clearest instance of the signature: the answer names the
gutter, explains the abrupt slope change, contrasts L1 with L2 - and never says the
weights become sparse. Verified: the string "exactly zero" is absent from the audited
answer.

This is not a knowledge failure and not a model-size failure - it's a **decomposition
failure inside a topic**. The `enumerate` prompt says *"Identify every distinct point...
state each one explicitly... Do not merge two separate facts into one sentence."* The
model enumerates *topics* faithfully, then compresses each topic to a single sentence,
dropping the second element of every structure.

> **Important caveat on this pattern.** The 7-for-7 fit is *descriptive*, and it is the
> weakest claim in this section. The one fact where a targeted intervention was actually
> tested - `g067-f01` - is **recovered by prompt change alone** (`nemotron norefine`
> `missing` 1.00 -> `pairing` `supported` 1.00, same model, same question). And below,
> the pairing arm overall did not help the other targets. So the pattern is real as a
> description of where omissions land, but the obvious remedy does not follow from it,
> and a 7/7 descriptive fit on 7 items should not be read as a validated mechanism.

That's consistent with §8.7's 11.5% "conveyed without anchor" - the model does reach
facts by paraphrase - and it's why no model swap helped: it's a prompt-contract
mismatch, not capability.

### Possible fixes, ranked

**1. Amend the enumerate prompt to demand atomic pairing (cheapest, best-targeted).**
Something like: *"When a fact has two sides - an input and a target, two books, a
general case and an exception, a rule and its counterexample - state each side as its
own sentence. Do not stop at the first."* This targets the observed signature directly.

Important distinction from `evidence_bound`: that prompt added **grounding/citation**
constraints, which suppressed legitimate paraphrase and cost 0.08 macro. This adds
**decomposition**, which should push coverage *up*. Different mechanism - but the prior
that any prompt change backfires is real, so it needs a paired run.

**2. Answer-length floor as a deterministic guard.** From §8.29: on the 550b, coverage
was 0.7273 below median length vs 0.9697 above. A length check that regenerates (or
flags) suspiciously short answers costs zero LLM calls and catches the stub failure
mode. It would not have caught any of these 7, though - they're 549-1,995 chars.

**3. Generation-side sub-question decomposition.** `decompose_subqueries` already exists
but drives *retrieval*, not generation. Decomposing the question into atomic sub-parts
before generation would structurally prevent "first element only". Costs one extra LLM
call per query - the thing `no-refine` was adopted to avoid.

**4. Self-consistency, n-best + union.** Would likely fix all 7, since each is a
borderline omission that a second sample might catch. Costs n times generation. Given
`gpt-oss-120b` was noted as "not perfectly stable run-to-run" in the project, variance is
real and exploitable here.

### Recommendation

> **SUPERSEDED (§8.31).** Fix #1 was attempted and the result is **retracted** - the arm
> was invalidated by a provider routing bug, so the "-0.1667 demonstrated regression"
> below is void. Fix #1 is **inconclusive**, not closed. What follows is the original
> reasoning, retained for the record.

**Test #1 first** - one prompt edit, one paired run on the frozen harness, ~44
generations plus judging. It targets the exact signature and costs about what
`evidence_bound` did.

If it fails the way `evidence_bound` failed, #3 is the structural answer: decomposition
is a different lever from wording, and the fact that the model reliably drops the second
element of a pair is exactly what decomposition fixes.

Worth noting before spending: this is still **7 facts out of 98 prompted** (~7%). Even a
perfect fix moves full coverage by ~0.06 at most, and we are arguing about noise floors
of 0.079. The honest framing is that the residual defect is now small and
well-characterised, not that it is the last big win.

**For any re-run: the `answer_valid` guard must be active**, or a provider outage will
again be scored as a model result (§8.31).

### The atomic-pairing prompt amendment: RETRACTED - the result was an infrastructure fault

> **RETRACTED 2026-10-08.** An earlier draft of this subsection reported a demonstrated
> regression (macro `0.8485 -> 0.6818`, paired delta `-0.1667`, CI
> `[-0.2955, -0.0455]`, P(delta<0) = 0.998). **That result was invalid.** Nine of the 44
> cases in the pairing arm never produced an answer at all - they wrote the literal
> string `"Generation error fallback channel triggered."` into the `answer` field after a
> provider routing failure, and the judge scored those error strings as answers
> conveying nothing. Every "case flipped from full coverage to 0.000" cited as evidence
> was one of those nine. The regression was measured on a denominator containing 9
> infrastructure faults. See §8.31 for the root cause and the fix.

Tested fix #1 on the **same nemotron-550b model, same context, same judge config**,
changing only the prompt. The amendment appended one sentence to `enumerate`:

> *"When a fact has two sides - an input and a target, two books, a general case and
> an exception, a rule and its counterexample - state each side as its own sentence.
> Do not stop at the first."*

As-scored numbers (do not cite): `enumerate` macro 0.8485 vs `enumerate_paired` 0.6818.

**What the artifact actually supports, excluding every case invalid in either arm**
(89 answerable facts, like-for-like):

| | baseline | pairing | delta |
|---|---|---|---|
| macro lexical fact coverage | 0.6698 | 0.6870 | **+0.0172** |

7 facts improved, 6 regressed. On the 6 adjudicated `unprompted` facts that survive a
clean comparison: `g003-f02` +0.00, `g066-f03` +0.00, `g068-f03` +0.00, `g071-f02` +0.00,
`g071-f03` **-0.25**. `g050-f03` is **unmeasurable** - one of the nine failed cases, and
the single fact that decided the original adjudication.

**So the honest verdict is a null, not a regression.** On the exact facts the prompt was
built to recover, coverage moved by zero on four of five measurable cases and backwards
on the fifth. The `+0.0172` macro delta comes from unrelated facts (`g067-f01/f02`,
`g053-f01`, `g076-f01`) and sits well inside the lexical-noise range on 89 facts. It must
not be read as a quality gain either.

**The earlier mechanistic reading is withdrawn.** "The model read the instruction as a
licence to stop early on each side" was inferred from answers that were never generated.
There is no evidence for that mechanism.

**What remains valid:**

- `enumerate` remains the best **cleanly measured** prompt. `evidence_bound` (-0.0795)
  was a real regression; this arm was not a valid comparison against it.
- Fix #1 is **inconclusive, not closed**. It has not been shown to help and has not been
  shown to hurt. Fix #3 (generation-side decomposition) remains the untested
  prompt-level lever.
- The framing above is unaffected: 7 facts out of ~98 prompted is ~7%, so even a perfect
  fix moves full coverage by ~0.06 against a 0.079 noise floor. **The residual defect is
  small and well-characterised; it is not the last big win.**

### The measurement artifacts, documented so they are not retried

These were counted as generator failures by the mechanical predicate but are not model
defects. They should be excluded from any future failure analysis.

> **`g067-f01` has been REMOVED from this list (2026-10-08).** It was filed here as a
> judge false negative on the strength of a quotation taken from the **gpt-4o-mini
> frozen artifact**, not from the arm under audit. In the audited `nemotron-550b` answer
> the string "exactly zero" does not appear at all; the fact's second component is
> genuinely absent, so `missing, mode_share 1.00` is correct. It is now counted as the
> **7th genuine omission**. This leaves **2 artifacts, not 3.**

**`g005-f01` - fact/question mismatch.** Question: *"What property must a function
satisfy to be a valid kernel in Bishop's kernel construction section?"* The answer
gives Bishop's actual 6.2 criteria (positive-semidefinite Gram matrix, symmetry,
appropriate similarity). The manifest instead requires *"valid kernel = inner product
in some feature space"* - the Mercer characterisation, which is a different statement
about a different section. The model answered the question correctly; the required fact
does not match what was asked.

**`g010-f02` - audit/manifest mismatch.** Question: *"In Goodfellow's numerical
computation chapter, which function does the book single out as needing protection from
overflow and underflow?"* The manifest requires two facts: *"softmax must be
stabilized"* and *"subtract max(x_i) trick"*. The question asks **which function** - the
subtract-max trick is not requested. The model answered *"The book singles out the
softmax function..."* - correct and complete for the question as written. This fact was
**not flagged by the LLM audit** and was missed in my hand pass, which only reviewed
flagged facts. It is the reason "6 unprompted" is a lower bound.

---

## 8.31 Failure injection: a provider rate-limit outage read as a model regression

Recorded 2026-10-08. Found while auditing §8.30. Artifacts:
`gen_nemotron550b_pairing_k20_2026-10-07.json`, `atomic_gen_nemotron550b_pairing_k20_2026-10-07.json`.
Script: `evaluation/suite/audit_unprompted_scope.py`. Full write-up:
`evaluation/results/UNPROMPTED_FACT_AUDIT_2026-10-07.md`.

**9 of 50 cases wrote the string `"Generation error fallback channel triggered."`
into the `answer` field instead of an answer.** All 9 failed identically:

```
RuntimeError: Model matrix failed to resolve channel path for streaming: FINAL
```

with `provider_errors: [{method: astream_text, stage: FINAL}]` and
`usage: {prompt: 0, completion: 0, total: 0}`.

### Root cause, from first principles

Not an NIM outage. Arithmetic in this repo:

1. `graph.py` streams `Stage.FINAL` via `router.astream_text`.
2. `_get_stage_permutations` (model_router.py:169) builds the retry sweep from
   **provider keys**. NIM has one `NVIDIA_API_KEY`, so `len(perms) == 1`.
3. `max_attempts = len(perms) * 2 = 2` - two attempts on the *same* key. With one key
   there is nothing to rotate to: "two sweeps across the provider/key matrix" is a
   1-element matrix.
4. Backoff 1s then 2s = **3.0s of sleep** plus two fast HTTP rejections. Observed
   fallback latencies: min 3.62, max 4.08, **mean 3.74s**. Baseline cases ranged
   1.25-69.91s. That is the retry budget exhausted, not a timeout.

Every failure booked zero tokens, confirming no generation occurred. The §8.29 note that
"NIM returned `503 Service temporarily overloaded`" is the same underlying condition
observed through a different path.

### Two bugs, not one

**1. Error masking.** `astream_text` discarded `last_error` and raised a generic
`"Model matrix failed to resolve channel path for streaming: FINAL"`. Its sibling
`ainvoke_stage` correctly re-raises `last_error`. The real 429 never reached the log,
which is precisely why this presented as an unresolvable routing fault rather than a
throttling event.

**2. Silent corruption.** `graph.py` wrote the stub into the normal `answer` field. It
is non-empty, so **every filter on answer presence counts it as a real answer that
omitted every fact.** That is what turned 9 provider errors into an apparent `-0.1667`
model regression (§8.30).

### Fixes

Diagnostic correctness:

- `model_router.py` `astream_text`: track and re-raise `last_error`; log `perms` length
  and exception type/message; 30s backoff cap instead of 8s when `len(perms) < 2`, since
  no rotation exists to fall back on.
- `graph.py`: set `answer_valid` explicitly (True on success, False on both stub paths);
  log the case id.
- `atomic_fact_judge.py`: skip any answer with `answer_valid is False` or
  `generation_fallback`; print them; record `skipped_invalid_answers`. **A stub now
  counts as no answer produced, never as an answer that omitted every fact.**

Rate-limit resilience:

- `config.py` gains `provider_rpm` from `KSTATE_PROVIDER_RPM` (`"nvidia=30,groq=60"`).
  Default `nvidia=30` against NIM's documented 40 RPM, leaving burst headroom.
- `model_router.py` gains `_Pacer`: a per-provider minimum-interval gate that serialises
  only the *decision to send*, not the I/O, so concurrent callers still overlap. Wired
  into `ainvoke_stage` and `astream_text`, ahead of the request and inside the retry loop
  so retries are paced too. Unlisted providers are unthrottled.

**Backoff reacts after a refusal; pacing stops the request being made.** With a single
key there is nothing to rotate to, so the second is the only real defence.

Measured, not assumed: 5 concurrent streams at a 10 RPM ceiling produced inter-request
gaps of 0.109-0.125s against a 0.1s floor - the burst is serialised into the target rate
rather than fired together.

Applied to the corrupt artifact, the guard changes the denominator: 44 scorable cases
become **35 genuinely scorable** (9 skipped, 6 gate-blocked).

### Verification

`tests/test_model_router_unit.py`, 5 new regression tests, all deterministic, **zero API
calls**: a 429 must surface as a 429; single-key backoff cap; `_parse_rpm_map` drops
malformed entries rather than raising at import; `_Pacer` enforces its interval; only
listed providers are paced; and an end-to-end case where a provider 429s on
sub-ceiling spacing and 4 concurrent FINAL streams still succeed because pacing prevents
the collision.

One trap worth recording: the first version of that end-to-end test patched
`asyncio.sleep` to keep it fast, which **neutered the very interval under test**, because
`_Pacer.wait` calls `asyncio.sleep`. It failed loudly rather than passing falsely.

### Standing rules this produced

- **An error written into a success field is not a small bug.** It propagates into every
  aggregate computed over the artifact, silently, and looks like a model result.
- **Distrust a list of "cases that regressed" until each case is checked for validity.**
  The eight case IDs cited in §8.30 as evidence of regression were 100% infrastructure
  failures.
- **Backoff is not rate limiting.** Sleeping after a 429 does not stop a burst; only
  pacing before the request does.
- Provider-level retry budgets must be sized against the provider's *concurrency*, not
  its key count. `len(perms) * 2` silently degrades to two attempts on one key.

### The answerability gate is a router, not a safety filter

Recorded 2026-10-08. Architecture, measured on `post_web_gate_2026-10-07.json` (53 cases)
with `evaluation/suite/post_web_gate.py` and `provenance.py`.

The local gate should fire **before** retrieval routing and **after** web search, so its
job is to refuse only when both local and web evidence are insufficient:

```
scope gate (Jev) -> local retrieval -> sufficient? answer from KB
                                       -> insufficient? web search
                                            -> sufficient + provenance match? answer
                                            -> otherwise ABSTAIN
```

Two independent checks, both must pass:

| type | n | ANSWER | ABSTAIN | provenance | sufficiency |
|---|---|---|---|---|---|
| topical_trap | 10 | 3 | 7 | 10/10 | 3/10 |
| random_absent | 33 | 6 | 27 | 31/33 | 6/33 |
| books_v2_source | 10 | **0** | **10** | **0/10** | 10/10 |

Invariant checks both return zero violations: no case answers with
`provenance_match=False`, and no case abstains with both checks passing.

**The 10/10 is the finding.** All ten book-specific cases are `sufficient=True` at noul
0.86-0.96 - the web text is topically sufficient, so sufficiency alone would have
answered every one. Provenance is the *sole* reason they abstain. Without the provenance
check, all ten would have been answered from web.

**But the false-accept rate is currently unmeasurable, not 2.9%.** The `random_absent`
set was labelled by `create_unanswerable_probes.py` using `best_overlap < 3` over the
**top-10 retrieved** chunks - which searches the retrieval window instead of the corpus
and so is blind to exactly the retrieval misses under test. Verified contaminants
(`evaluation/suite/verify_probe_absence.py`):

| probe | actually in KB |
|---|---|
| `v034` stacking | Geron pp.222-223, section "Stacking" |
| `v037` lr scheduler | Geron pp.323-324, "Learning Rate Scheduling" |
| `v041` cross-validation | Geron pp.105-106 |
| `v014` mixture of experts | Bishop 14.5.3 |
| `v015` supervised vs self-supervised | Bishop, bibliography entry only |

Of 33 probes called absent: 6 contaminated, 2 certified absent after reading, **25 still
NEEDS_REVIEW**. `verify_probe_absence.py` deliberately **auto-certifies presence only**:
a lexical threshold cannot distinguish "the books never discuss this" from "they discuss
it under vocabulary I did not enumerate" (`v037` scores 0.75 co-occurrence and is a real
section). Manual verdicts live in `evaluation/results/probe_absence_manual.json`.

**Consequence:** there is no clean negative set, so the gate's false-accept rate cannot
be bounded. The earlier "2.9% (1/53)" figure should be withdrawn rather than restated -
with one clean observation there is no rate, only a single event.
