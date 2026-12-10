# K-STATE Evaluation â€” Current State

Canonical entry point for the evaluation harness. Everything below is measured,
not aspirational. Numbers carry the commit or artifact they came from, because
this harness has changed its dataset and index twice and stale comparisons are
the main hazard.

- Decisions log and handoff: internal, private (not shipped)
- Judge design and validation: private judge-protocol note (not shipped)
- Corpus provenance: `evaluation/datasets/books_v2_id_provenance.md`
- Phase reports: private run artifacts (not shipped)

---

## 0. Status, and the one gap that matters

| Area | State |
|---|---|
| Core RAG/CRAG system | ~95% |
| Dataset + KB audit/cleanup | ~95% (123/123 facts, 140 anchors, 0 pending) |
| Retrieval investigation | ~95%, finished â€” negative result, see Â§8.5/Â§8.8 |
| Evaluation/benchmarking | ~95% â€” locked metric, judge validated, cost-capped |
| Safety / abstention | rule ladder **not safe to ship** (Â§8.1); **Jev answerability gate 6/6 probes, 1/44 grader-side**, measured not wired (Â§8.12) |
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
| Tests | `pytest -q`, no ignores: **339 passed, 2 skipped** |

**gpt-4o is out of scope by owner instruction.** One run was attempted, failed
39/50 on a budget cap, and its artifacts were deleted â€” see
(private run artifact). No Python file references it.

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

---

## 8. Open items, ranked

**Read this first.** Section 8.7 changed the centre of gravity. Of all failed facts, **73.4% are generator failures and 26.6% are retriever omissions** (Section 8.7). Retrieval is not the bottleneck and never was; sections 8.2, 8.3, 8.5 and 8.8 are four independent confirmations. The remaining work is on the answer side.

> **Condensation note.** This public version keeps each §8 subsection's heading and lead finding; the full experiment chronicle (methods, tables, dead ends) is maintained in a private internal log. Section numbers are preserved so citations from `README.md` still resolve.

### 8.1 Production abstention wiring (F1/F2) â€” measured, not shipped

The eval harness refuses 6/6 unanswerable probes. That result does **not** transfer to the live path, and the reason is now measured. **F1, required-fact extraction â€” PASS.** TR8/TR11 operate on required facts, but production only ever sees a question, so the facts must be derived at inference or the gate is a label leak. Over all 50 cases the extractor is 100% declarative, emits 2.64 facts against 2.46 gold, and **107/132 derived facts (81%) retrieve a gold anchor**, covering all gold anchors in 37/50 cases.

### 8.2 Oracle upper bound â€” retrieval is not the ceiling

DIAGNOSTIC ONLY: the context is built from gold manifest anchors, which no production configuration may do. 44 answerable cases, `aicredits:openai/gpt-4o-mini`, judged in the same single-arm format as the baseline so the comparison is paired and the 0.079 noise floor applies. Split by whether the baseline retriever actually surfaced the gold evidence:

### 8.3 Context size A/B â€” 10 chunks vs 20 chunks

**SUPERSEDED by a private judge-protocol note Â§8.3.** The conclusion below was reached on the old soft `correct` metric, which had a 0.070 per-item noise floor and an arm-mean drift of up to 0.047 between runs. Rescored on the locked atomic metric, the same comparison is **+0.087 macro** (0.7311 â†’ 0.8182) and **+0.197 full coverage** (0.4091 â†’ 0.6061), which is far outside the old floor. The "no gain" reading was a measurement artifact. More context does help. The original run, for the record: `--top-k` parameterises the budget, the FINAL context is `top_k + 5`, so the treatment is a mean of 20.4 chunks against 10.4.

### 8.4 The atomic judge - corrective_prioritized was mis-ranked

Full detail in a private judge-protocol note section 8. The old soft `correct` metric ranked `corrective_prioritized` **last** of three (0.724 of 0.742). The locked atomic metric ranks it **first** in two independent runs (+0.040, +0.028 macro) with the highest agreement measured (0.9773). The frozen `final-eval-2026-09-26` arm ordering should not be used for decisions.

### 8.5 Fact R@10 measures anchor recall, not evidence sufficiency

Full detail in a private judge-protocol note section 8.5. Facts are credited as supported with 11-22% probability when their designated gold anchor is *absent* from the retrieved context, while the oracle's detectable-error rate is exactly 0.0000. The control validates the judge, so the gap is most likely the corpus carrying non-designated passages covering the same facts. That is why driving fact R@10 from 0.727 to 0.973 changed no answers: the model was already reaching those facts through other text. Treat R@10 and answer quality as separate axes.

### 8.6 Web recovery probe â€” the path is not noise, and its config is not safe

The CRAG web path (`rewrite_query â†’ web_search`) is the only production mechanism designed to rescue a retrieval miss, and it had **zero** evaluation coverage: the harness routes on dataset labels, so `web_search` is reachable only from the AMBIGUOUS density verdict and is never hit. It also connects directly to the Â§8.1 failure â€” the F2 false abstains were cases where fact extraction reported coverage 0, which in production is exactly what would trigger the web branch. **Probe design.** Zero LLM spend.

### 8.7 The instrument fix, and the finding that reframes the project

`unsupported_rate` was rebuilt to judge against the **retrieved context** rather than the gold facts alone (`atomic_fact_judge.py --include-context`). Without the context the judge scores gold-alignment and penalises correct elaboration drawn from retrieved-but-ungold text, which conflates retriever omission with generator hallucination. With it, the metric is a real faithfulness measure. The old instrument overstated unfaithfulness by **6-9Ã—**. The model is actually faithful in 86-93% of cases, and essentially never contradicts its context.

### 8.8 Local depth vs web rescue â€” a tie at k=30, and a hard ceiling

Pure retrieval, zero LLM. For the 13 miss cases, where do the missing gold anchors actually rank? (`evaluation/suite/local_depth_probe.py`) **At k=30 local depth exactly ties web rescue: 4/13 = 0.308 for both.** The hypothesis that local depth beats the web path is not supported at that depth. It is still ahead on cost â€” no network, no prose, no provenance risk â€” but it is a tie on coverage, not a win.

### 8.9 Plan B: context depth and two generator-side variants

**Best arm (harness):** no-refine + enumerate at k=20 — full coverage 0.6591 vs 0.4545 frozen reference (+0.2046), macro 0.8352 vs 0.7708, ~23% cheaper per arm; see the qualifier in §8.10 for the shipped production delta (+0.1137).

Cost first, because these are real credits. A hard ceiling was added to the gated benchmark (`--max-cost-inr`, preflight refuses to start and writes no artifact; HTTP 402 now aborts instead of degrading â€” see 8.6). Four runs, each capped individually: **Total actual spend INR 17.76 against a 17.70 combined ceiling and a 30 budget.** That total includes **INR 3.10 wasted** on the first enumerate run, which failed with `AttributeError: 'str' object has no attribute 'format_prompt'` â€” the router requires a `ChatPromptTemplate`, not a string. 44 of 44 answerable cases produced empty output; only the 6 gate-refused cases had text, which is how it was caught.

### 8.10 The pending decision: what to do about refine in production

[Qualifier: the +0.2046 full-coverage figure cited in §8.9/§8.10 context is the k=20 no-refine + enumerate *harness* arm versus the frozen k=10 reference. The shipped production delta was +0.1137 (0.4545 → 0.5682).]

This is the highest-value open item and it is a **deployment decision the evaluation cannot settle**, so it is written down rather than resolved. **What is measured.** The `refine` stage compresses retrieved context to a median of **6%** of its original length and drops 20.2% of failed facts before generation. Removing it (`no-refine`) is the single best change available: +0.0644 macro, **+0.2046** full coverage, and ~23% cheaper per arm because it makes one LLM call instead of two. Combined with the `enumerate` prompt, full coverage of required facts goes from 45% to 66% of answerable cases.

### 8.11 Per-chunk isolation refuted, and the CRAG target was never 85%

Two findings, both zero-cost, both of which change what the remaining work is. **A. Per-chunk grader isolation does not work - the premise was wrong.** a private permissiveness experiment note proposed isolating each chunk so Jev's permissiveness could not let irrelevant text read as entailment. Tested before spending the ~10x call cost, with a deterministic proxy (per_chunk_isolation_probe.py, INR 0, no grading calls) on the four cases the gate falsely abstains on:

### 8.12 Answerability gate: reframing the question, not swapping the model

**What was tried first.** Three OpenAI-compatible models were run as the DOC_GRADING reader on identical frozen context, 9-10 cases each: `gpt-4o-mini`, `gpt-4.1-nano`, `meta/muse-spark-1.2-contributor`. All are available on aicredits with no code change (the provider forwards any model string to the OpenAI-compatible base URL). **No model ever refused a supported case.** That is the load-bearing result: the F2 false-abstention problem is not model-specific. nano additionally false-accepted g077, a probe that must be refused.

### 8.13 Chunking structure: what the corpus actually looks like

Recorded 2026-10-03, from direct measurement of `chunks.pkl`. Relevant because several open items trace back to chunk geometry rather than to the grader or the ranking. **Pipeline** (`retrieval.py:55-109`). Two stages: section by markdown heading (`^(#{1,6})\s+(.+)`, title capped at 120 chars, body <40 chars dropped), then `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150, separators=["\n\n","\n",". "," "])` applied per section. Every piece is stamped `[book | section: TITLE | pp.A-B]` and carries `{source, page: A-1, page_end: B}`.

### 8.14 Fusion weighting refuted: the dense leg is the binding constraint

Recorded 2026-10-04. This is the direct test of the hypothesis behind the `rrf_k` sweep in `9e51136` ("the mis-scaling is real but not the binding constraint") — namely that RRF fusion was demoting semantically-relevant gold chunks, so reweighting the legs would recover them. Local only (FAISS + BM25 + production embedder on disk), no API spend. Script: `evaluation/suite/rrf_margin_decomposition.py`; result: (private run artifact).

### 8.15 Web path: what changed, and what is still unmeasured

Recorded 2026-10-04. Changes are uncommitted-to-main at the time of writing; see the commit that follows this section for the final diff. **1. `web_page_chars` is now actually applied, and applied by relevance.** Previously `_fetch_page_text` accepted `char_cap` and discarded it, so full extracted pages (~8.7k tokens/search, roughly 2× a 20-chunk local batch) reached the answerer — §8.6. Two changes:

### 8.16 Chunk geometry: the size/overlap axis is exhausted

Recorded 2026-10-04. Local only, Rs 0, no API spend. Script: `evaluation/suite/chunk_geometry_sweep.py`; result: (private run artifact). **Why this was run at all.** `chunk_size=1000 / chunk_overlap=150` was never chosen. `git log -S` shows both arrived in one multi-feature commit (`501270b`, "qwen migration, calibrated evaluator, md ingestion cutover, persistence, token streaming") with no sweep, ablation or recorded rationale. The overlap is the tell: the legacy pypdf path used 1000/**200** (the LangChain tutorial default), and the pymupdf_md rewrite copied the 1000 and wrote 150 fresh. Two unrelated numbers from two sources.

### 8.17 Parent-child expansion: a lead on a proxy, contradicted on the outcome

Recorded 2026-10-04. Local only, Rs 0. Scripts: `evaluation/suite/parent_child_probe.py`, `evaluation/suite/parent_child_budgeted.py`; results: (private run artifact). **The mechanism is aimed at our dominant loss.** 86% of multi-anchor facts fail, and a multi-anchor fact needs two passages *co-present*. Widening a window or resizing chunks co-locates them only by luck - and the tell is that §8.16 held multi-anchor co-occurrence at exactly 0.1429 across *every* arm. A metric that flat while you turn a knob is evidence the knob is wrong.

### 8.18 Scope gate: Jev replaces 4o-mini, and the old failure path was lying

Recorded 2026-10-04. Dataset `evaluation/datasets/domain_probe_set.json`; bake-off `evaluation/suite/domain_gate_bakeoff.py`. **There was no negative class.** `books_v2` is 44 answerable + 6 unanswerable and *every one is in-domain*, and the only out-of-domain case in the repository was one hand-written sports question in `golden_set.py`.

### 8.19 Generalization audit: which of today's decisions transfer

Recorded 2026-10-04. Script `evaluation/suite/generalization_check.py`; result (private run artifact). Asked directly: are these decisions fitted to their own sample? Two were, and they split.

### 8.20 Fusion weighting: closed, and the published 4:1 prior is wrong here

Recorded 2026-10-04. Local only, Rs 0, **no re-bake** — both legs are read from the shipped index through the production accessors and weighting is applied at fusion time. Script `evaluation/suite/fusion_weighting_probe.py`; result (private run artifact). **This is not a re-run of §8.14.** That varied `rrf_k`, the rank-smoothing constant, and found nothing to work on. Weighting is a different lever and was never tested: `_rrf_fusion` grants each leg exactly `1/(k+rank+1)` regardless of whether that leg is informative.

## 8.21 The answerability gate, measured where it actually runs: 40.9% false refusal

The gate shipped wired between `refine` and `generate` (`2fbd8d3`) on the strength of Exp B, which measured 6/6 refusal on unanswerable probes and 6/44 false abstains on answerable ones. Exp B ran against the **frozen local window**. The wired gate judges the **final** evidence set — local only for CORRECT, local **plus web** for AMBIGUOUS/INCORRECT — so it sees strictly more evidence, and the obvious inference was that it should abstain *less*. Measured at the wired placement across all 50 `books_v2` cases (`evaluation/suite/gate_wired_placement.py`, artifact (private run artifact)):

## 8.22 The scope threshold was fitted on one class and applied to another

`KSTATE_SCOPE_OOS_THRESHOLD=0.01` was taken from a sweep over `domain_probe_set.json` whose in-domain positives were only **5** `books_v2` questions, then applied to the real in-domain population of **44**. Observed live: it refused `g010`, a question the corpus answers. The error is §8.19's "metric fitted on the sample it is scored on", wearing different clothes. Refitted on **both** classes (`7db2184`, script `evaluation/suite/scope_threshold_both_classes.py`). That run's artifact (`scope_threshold_both_classes_2026-10-04.json`) still carries the **pre-relabel** population — 44 positives / 16 negatives, chosen threshold 0.288.

## 8.23 The last 12.5% false accept was a criteria gap **and** two of my own bad labels

After the both-class refit removed every false refusal, **12.5% false accept** remained. It came from exactly two probes, both scoring near zero: Two readings were available: the threshold was too low, or the criteria were wrong. Investigating the *content* of the two questions showed **both** were true, which is the part worth recording.

## 8.24 The multi-hour web smoke was two ordinary bugs, not a network hang

The web-path smoke probe had been logged as a multi-hour hang across several sessions and diagnosed as a network problem each time. Both diagnoses were wrong, and the real faults had nothing to do with latency. **(a) Stage 2 never ran.** It died on its first executed line with `NameError: cfg is not defined`: `run_forced_incorrect()` references `cfg` at module scope while the import was local to `main()`. The fix additionally had to be placed *after* the `sys.path` insertion, or `config` is unimportable at that point.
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
- **Credential-probe scripts are not tests.** `test_api_keys.py` is a manual
  script (its helper is not named `test_*`), so `pytest -q` needs no
  `--ignore` flags and no live provider keys.
