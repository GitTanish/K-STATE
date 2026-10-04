# Generation-Phase Approaches — Full Report

**Scope:** every approach tried to raise answer quality, why each was tried, what
it measured, and what it cost. Frozen reference for all comparisons:

| Baseline | macro | full-fact coverage | CRAG (answerable-only) |
|---|---|---|---|
| **Production graph, end-to-end** | 0.7652 | **0.5682** | **0.6932** |

All figures from `EVALUATION.md` §0.2, commit `5afb05b`, artifact
`production_graph_4omini_2026-09-27.json`. Judge: atomic per-fact, k=3, mode
vote, arm-mean drift 0.008–0.019. Retrieval fixed across every prompt variant
below, so prompt deltas are single-variable.

**Read §11 before treating 0.6932 as a quality claim.** Against Meta's published
CRAG results it is *above* every system ever benchmarked, best 50.6% — because
ours is a static 44-question set graded against our own gold facts, not CRAG.
It is an internal regression number, not a competitive one.

---

## 1. The diagnosis that redirected everything

Before any approach, two measurements set the agenda.

**The refine stage was destroying evidence.** `refine` compressed retrieved
context to a **median 6%** of its original length and dropped **20.2%** of
required facts *before* generation ran. The "generator had it and didn't use it"
finding was partly an artefact: in many cases the generator never received it.

**Then the failure mode split cleanly.** Over 330 facts:

| Outcome | Facts | Share |
|---|---|---|
| conveyed what was available | 198 | 60.0% |
| **generator failure** (had it, didn't state it) | 69 | **20.9%** |
| conveyed via non-designated text | 38 | 11.5% |
| **retriever omission** (never surfaced) | 25 | **7.6%** |
| contradicted | 0 | 0.0% |

Of all failures, **73.4% are generator-side**. Nothing about ranking or recall
addresses the larger share. Contradiction rate of exactly 0.0000 is the key
safety fact: the model omits, it does not fabricate.

---

## 2. Approach 1 — Remove abstractive refinement *(shipped)*

**Why:** the refine stage was a lossy hop by measurement, not by assumption.

**Change:** `config.refine_enabled = False`; `refine()` returns raw context
capped at `max_refined_chars`. One-flag revert via `KSTATE_REFINE=1`.

| Configuration | tokens/query | INR/q | full coverage | CRAG (50) |
|---|---|---|---|---|
| shipped, k=10 refine | 2,471 | 0.04629 | 0.4545 | 0.4600 |
| k=10 no-refine | **2,166** | **0.03705** | 0.6136 | 0.6000 |
| k=10 no-refine+enumerate | 2,348 | 0.04554 | **0.6818** | 0.6200 |

**Result: dominates on both axes.** Cheaper (one LLM call instead of two) and
+0.2273 full coverage at matched context size. Combined with `enumerate`, 27/50
perfect answers — the most of any configuration measured.

**Corrected a claim of my own:** I had said shipping "reduces cost", which held
only *within* the k=20 pair. Every no-refine measurement had been taken at k=20
while the shipped baseline was k=10 — a confounded comparison. The k=10 cell was
empty; filling it is what produced the dominance result.

**Caveat that survives:** the harness arms build per-fact queries from
`question["required_facts"]` — gold labels. That interleaving is an **oracle**
strategy. The shippable equivalent is the F1 inference-time extractor.

---

## 3. Approach 2 — Four prompt variants *(none shipped except the default)*

All four reuse the same retrieval, model and context. Criterion registered
before each run: beat 0.5682 full coverage **and** hold 0.6932 CRAG.

| Variant | full cov | unfaithful | CRAG | chars | verdict |
|---|---|---|---|---|---|
| `enumerate` (default) | 0.5682 | 0.1591 | **0.6932** | 1,075 | shipped |
| `fact_preservation` | **0.6591** | 0.3864 | 0.5909 | 2,143 | guardrail broken |
| slim enumeration (A) | 0.5227 | 0.1591 | 0.6818 | 908 | no coverage |
| evidence-bound (B) | 0.5682 | 0.1818 | 0.6364 | 2,162 | no coverage |

**The mechanism, which took three experiments to isolate.** Unfaithfulness
tracks answer length, and length is what buys coverage. Every constraint added to
the restatement pass hands the coverage back:

- **Drop the restatement (A)** → coverage collapses to 0.5227. So the coverage
  gain came from the second pass, *not* the requirement checklist.
- **Require per-item citation (B)** → unfaithful 0.3864 → 0.1818, but coverage
  returns to exactly baseline. The citation rule reintroduced the omissions.
- **Neither constraint** → +0.091 coverage and +0.227 unfaithful together.

So coverage and faithfulness are **coupled in verbosity, not separable by prompt
wording**. Nine of the thirteen relabelled cases in the fact-preservation run went
`perfect` → `acceptable` while keeping `fact_coverage` at exactly 1.000 — they
lost the label purely to `unsupported_claim`, not to lost facts.

**Conclusion: prompt wording is exhausted as a lever.** Four variants bracket the
trade-off with no dominant point.

---

## 4. Approach 3 — CRAG penalised truthfulness *(adopted as a metric)*

**Why:** `fact_coverage_macro` is coverage-only and cannot distinguish "I don't
know" from a confidently wrong answer. A system refusing everything scores
identically to one fabricating.

**Adopted from** Meta's Comprehensive RAG Benchmark (arXiv 2406.04744 §4):
perfect 1, acceptable 0.5, missing 0, incorrect −1. Label rules locked in the
module docstring *before* any result was inspected.

Reference points confirm the scale discriminates: refuse-everything **+0.12**,
answer-all-wrong **−0.88**, answer-all-perfect **+0.88**. Every real arm sits
0.46–0.69.

**A comparability error it caught.** The end-to-end run has no refusals, so its
50-case score (0.6932) is not comparable with harness arms that include 6
refusals at 0.0. Added an `answerable_only` column. On the comparable column
production is **tied** with the best harness arm (0.6932 vs 0.7045, inside judge
drift) — the apparent 0.114 gap exists only on full-fact coverage. That
materially resized the retrieval prize before it started.

---

## 5. Approach 4 — The atomic judge *(shipped, replaced a broken instrument)*

**Why:** the old holistic `correct` score had a 0.070 per-item noise floor and
mis-ranked arms. Four independent conclusions reversed when it was replaced.

**Design:** one categorical judgment per adjudicated required fact
(supported/missing/contradicted), mode vote over k=3, deterministic Python
aggregation. Deliberately *not* a weighted composite.

| Property | Old soft `correct` | New atomic judge |
|---|---|---|
| Per-item drift between runs | 0.070 | n/a (categorical) |
| Exact per-item agreement | 30/150 (20%) | case agreement 0.88–0.98 |
| Arm-mean drift | up to 0.047 | 0.008–0.019 |

Judged model pinned to `jev-1.13.0` after probe: every `typesafe/`-prefixed
variant returns HTTP 400 on this endpoint. Judge-only repeats cost **₹0**, so
replication is free — and was used to confirm the +0.16 CRAG gain exactly.

**Also fixed:** `unsupported_rate` was 0.727–0.796 because the judge never saw
the corpus and read elaboration as fabrication. With context supplied it is
0.068–0.136, and the valid/invalid flag is carried in every artifact.

**Validity checked against the index,** not trusted: facts credited as supported
whose gold anchor was absent from context, 11–22%. The oracle's detectable-error
rate is exactly 0.0000, which validates the instrument and shows the gap is mostly
legitimate paraphrase — so **fact R@10 measures anchor recall, not evidence
sufficiency**.

---

## 6. Approach 5 — The web rescue path *(measured, capped at ~31%)*

**Why:** the only production mechanism able to rescue a retrieval miss.

Judged support for the missing facts, with deterministic lexical scoring and no
LLM:

| | raw question | targeted |
|---|---|---|
| facts supported | 7/26 = 0.269 | 14/26 = **0.538** |
| facts contradicted | 0 | **0** |
| cases fully rescued | 2/13 | **4/13** |

**Zero contradictions** — safe but incomplete. Failures are systematic and
book-specific: `ln p = L(q,theta) + KL(q||p) (9.70)`, `r_nk`,
`hard 1-of-K assignments`, `L1 penalty has corners (gutter)`. The open web does
not contain these books' text. **Topical safety net, not a book-grounded one.**

A lexical-floor redesign was proposed, built, and **refuted**: with real contexts
the classes overlap (unanswerable 0.455–0.833 vs answerable 0.500–1.000). The
first version reported a clean 6/6 and 0/44 — an artefact of reading empty
context for gate-refused cases, caught before write-up.

**Two defects fixed with regression tests:** `web_page_chars` was dead config
(uncapped ~8.7k tokens/search; 5.7–7.5× cheaper once applied, ~1 lost hit) and
the cache key omitted `timelimit`.

---

## 7. Approach 6 — Abstention gate redesign *(refuted, twice)*

**Why:** F2 produced 7–9 false abstains among 44 answerable cases and is unsafe
to wire.

Offline sweep of every coverage-conditional variant of the rule ladder, against
saved decisions, ₹0:

| Candidate | true abstains | false abstains |
|---|---|---|
| F2 as shipped | 5/6 | 7/44 |
| G9a + G11 + G8 require coverage 0 | 4/6 | 4/44 |
| **G9a disabled** | **0/6** | 2/44 |

**No candidate passes both.** G9a cannot be relaxed — disabling it drops true
abstentions to 0/6. G9a carries 5 of 6 true refusals *and* 5 of 7 false ones.

**Conclusion: bounded by grader reliability, not the ladder.** Four cases
(g010, g055, g076, g083) survive every variant because the grader reported
coverage exactly 0.00 for evidence that *is* present. No threshold repairs a
grader that reports zero support for present evidence.

**This converges with the Jev-permissiveness work** — state dilution in a
10-chunk context is why the grader misses present evidence, and per-chunk
citation probing (D-048l) already showed isolation exposes cases holistic
evaluation got wrong. One problem, one remedy, and it is per-chunk evaluation.
Documented in `evaluation/JEV_PERMISSIVENESS_EXPERIMENT.md`; the proposed
experiment has two design flaws recorded before running: thresholds chosen on the
cases being measured, and Arm D confounding isolation with max-aggregation.

---

## 8. Retrieval approaches — three refuted, one confirmed

All four tested **offline at ₹0 with the index untouched**, against anchor
presence rather than R@k, because R@k has been proven not to predict answers.

| Approach | Mechanism | Result |
|---|---|---|
| **Author prefixing** (CHOP-style CNM signatures) | Add author token to every chunk so BM25 can match it | **0/38 — catastrophic** |
| **Book scoping** | Restrict candidates to the book the question names | **27/33 → 10/33, net −17** |
| **More context** (k=10 → 20) | Retrieve more candidates | 0.7102 vs 0.7708 — no gain |
| **Neighbour stitching** (±1) | Attach adjacent chunks to each selected chunk | **42/123 facts (34.1%) recoverable** |

**Why the first two failed — one shared cause.** Questions name authors
disproportionately: 38 of 44 answerable questions name one, and "goodfellow"
appears in **0 of 1,604** book3 chunks. But the author name is a **topic signal,
not a provenance signal**. `g077` names Bishop and asks for a post-2017 number
the books don't contain; `g010`/`g011` name Bishop but the supporting passage is
in Géron. Prefixing made a rare token universal, destroying BM25's IDF (0/38);
scoping discarded cross-book evidence (10/33).

**Why stitching is different and confirmed.** It adds evidence that was *never in
the context* — the other two changed which chunks were retrieved, not what text
was available. ±1 captures the entire effect; ±2/±3 recovers **zero** additional
facts. This also explains why k=20 bought nothing: it added more of the *same*
evidence, whereas adjacent chunks are *different* text.

**Why it is still not obviously worth doing:** 65.0% of facts are already in a
retrieved chunk and stitching would grow context ~3×. We have direct evidence
that 2× context (k=20) produced no coverage change. The bottleneck is not
evidence availability — **99.2% of gold facts are reachable within ±1 of
something we already retrieve.**

**Addendum 2026-10-04 — fusion weighting is closed as a lever.** Every approach
above changes *what is retrieved*. A separate decomposition
(`evaluation/suite/rrf_margin_decomposition.py`, ₹0) asked a narrower question:
for gold chunks that lose the graded window, was the chunk *present and demoted*,
or *never retrieved*? Result: of 4 anchors that lose the top-12, **0** had a
dense rank inside the window (mean dense rank 28.7), and 14 of 21 examined
anchors were absent from the fused-60 entirely. So fusion is not mis-ranking
these chunks — the dense leg does not surface them at all. `rrf_k` and per-leg
weights cannot help, which supplies the mechanism behind `9e51136`'s "not the
binding constraint". **The embedding model is the last untried retrieval lever.**

---

## 9. The arithmetic of the whole exercise

| Lever | Measured effect | Status |
|---|---|---|
| Remove refine | +0.2273 full cov, **cheaper** | shipped |
| Fact-preservation prompt | +0.0909 full cov, −0.1023 CRAG | not shipped |
| Atomic judge | reversed 4 conclusions | shipped |
| Web rescue | 4/13 cases, 0 contradictions | capped |
| Author prefixing | −38/38 | refuted |
| Book scoping | −17/33 | refuted |
| Neighbour stitching | +34.1% of facts reachable | confirmed, uneconomic |
| Gate redesign | no rule passes both invariants | refuted |
| Per-chunk isolation probe | +0.0000 on the 4 held-out cases | refuted |

**Production moved 0.4545 → 0.5682 full-fact coverage (+0.1137) and 0.4600 →
0.6932 CRAG (+0.2332), entirely from removing one LLM call.** The best
un-shipped prompt would add 0.0909 more coverage at the cost of the guardrail.

### 9.1 Per-chunk isolation — refuted, and it relabelled the blocker

The `JEV_PERMISSIVENESS_EXPERIMENT.md` design proposed per-chunk grading as the
one untested remedy for the gate's false abstains. A deterministic proxy
(`per_chunk_isolation_probe.py`, ₹0, no grading calls) tested it before spending
real calls on a 10× cost multiplier.

| Held-out case | Holistic | Isolated | Best single chunk |
|---|---|---|---|
| g010 | 1.0000 | 1.0000 | 1.000 / 0.333 |
| g055 | 1.0000 | 1.0000 | 0.500 / 0.600 |
| g076 | 1.0000 | 1.0000 | 0.625 / 0.125 / 0.286 |
| g083 | 1.0000 | 1.0000 | 0.571 / 0.400 |

**Mean 1.0000 → 1.0000. The hypothesis is dead.** Diluting evidence across
chunks was never the cause: every fact on all four cases is present in the full
context (`whole: true`), and dataset-wide the deterministic check scores 0.9811
against the LLM judge's much lower readings.

**This relabels the blocker.** The gate's 7–9 false abstains are not an
isolation problem at all — they are *grader reads-the-answer-as-absent*
failures, and a deterministic check already gets all four cases right at zero
cost. The remedy is not a better view of the evidence; it is a more reliable
reader. The proxy is not a fix either: it fails on symbolic facts (`g008`
"KL(q||p) >= 0", `g072` "ln p = L(q,theta) + KL(q||p)" — both `whole: false`,
`best_chunk: 0.0`), which is why it is a diagnostic, not a shipped gate.

### 9.2 A deterministic lexical gate — tested properly, and it loses

The obvious follow-up was a hybrid: deterministic check for evidence presence,
LLM for the rest. It looked attractive because the probe above scored the LLM
grader 0.00 on four cases a lexical check reads as 1.00.

**That first reading was wrong about the cause, twice.** The probe scored
`fact_manifest.json` statements, and for unanswerable cases those statements
assert absence — `'xgboost' absent from all three books (0 hits)` — so a
bag-of-content-tokens check trivially finds those words present. Six of six
reading 1.0 was a degenerate input, not proof the check cannot discriminate.

`deterministic_gate_discrimination.py` re-runs the signal over the distribution
production actually sees (F1-derived facts, cached for all 50 cases) and reports
the gate confusion instead of a normalised separation:

| Arm (facts scored) | best point catching ≥5/6 | false abstains / 44 | cost per probe |
|---|---|---|---|
| A — gold manifest statements | 5.5/6 @ 0.70 | 15.6 | 2.8 |
| **B — F1-derived (production)** | 5.2/6 @ 0.80 | 30.1 | **5.8** |
| C — F1-derived, absence claims dropped | 5.0/6 @ 0.80 | 29.6 | 5.9 |
| *shipped F2 `coverage == 0`* | *4/6* | *3* | ***0.75*** |

The check does discriminate. It also loses at every threshold: at a comparable
4/6 catch rate it costs 19.6 false abstains against 3. At floors 0.12–0.30 it
collapses to the degenerate always-answer rule — 0/6 caught, 0/44 false — which
is the `not answerable AND certainty ≥ 0.8` row already in §8.1 of
`EVALUATION.md`.

**The instructive part:** arm A costs 2.8 per probe and arm B costs 5.8. The
extractor's paraphrases are *worse* for a lexical check than the terse gold
shorthand, because paraphrasing strips the distinctive tokens overlap depends on.
So "improve fact extraction" cannot rescue this family — the better the facts get
in the sense that matters for grading, the worse they get for token matching.

Refuted, but for the opposite reason to the one first proposed. The scoring use
of the same check — annotating whether an answer covers a fact — is unaffected;
only the gating use is closed.


---

## 10. What is left, ranked

1. **A stronger embedding model — now the only untried retrieval lever.**
   Fusion, window size, lexical scoping, chunk geometry and reranking are all
   measured and refuted (§8 addendum, §9.1, §9.2, EVALUATION §8.14). The
   decomposition shows the residual misses are *dense-leg* misses, which is the
   one place a re-bake can help. Cost: full re-embed + re-bake + re-verify.
2. **Verify → repair (option C), ~₹3.** The only untested generator-side lever,
   aimed at the 15 remaining production generator failures. Four prompt variants
   have shown the verbosity coupling does not move; a structural
   generate→check→repair loop is a different mechanism, not a reword.
3. **A more reliable reader for the gate, not a more reliable view.** §9.1
   closed isolation. The measured failure is the grader calling present
   evidence absent, so the remaining lever is judge reliability (tiering,
   ensemble, or accepting a deterministic-plus-LLM hybrid), not context shaping.
4. **Neighbour stitching.** Confirmed available, but 3× context against
   measured 2×-context insensitivity. Only worth taking if context cost is
   revisited.
5. **RESOLVED — the suite is hermetic.** `test_mistral_api.py` and the Morph
   live-credential check were deleted in `f788420`; `pytest` no longer depends on
   a third-party outage.
6. **`config.top_k = 4` is a fallback, not the operative constraint** — the
   end-to-end run retrieved 30 candidates, graded 12, and sent 1,947–8,894 chars.
   The operative bound is `max_refined_chars`.

## 11. How our 0.6932 compares to the published CRAG frontier

External check against Meta's CRAG paper (arXiv 2406.04744) and the KDD Cup
2024 write-up, so the number is not read against an invented yardstick.

| System | Accuracy | Hallucination | Missing | Truthfulness |
|---|---|---|---|---|
| LLM-only GPT-4 | 33.5% | 13.5% | 53.0% | 20.0% |
| Straightforward RAG (GPT-4) | 43.6% | 30.1% | 26.3% | 13.5% |
| KDD Cup winner `db3` | 53.3% | 17.1% | 28.0% | 36.2% |
| KDD Cup runner-up `APEX` | 48.6% | 13.7% | 36.3% | 34.9% |
| Meta SG | 57.4% | 16.0% | 21.8% | 41.4% |
| Gemini Advanced | 65.9% | 16.6% | 12.5% | 49.3% |
| **Copilot Pro (best known)** | 68.5% | 17.9% | 7.8% | **50.6%** |

**The frontier is 50.6%, from 2,500 competitors and 5,600 submissions.** An
85% target is not a hard bar that was missed; it is roughly 1.7× the best
system ever built on this benchmark.

**Our 0.6932 sits above all of them, and that is a warning, not a result.** The
task differs along the axes that matter:

- **Retrieval difficulty.** Their web recall is 85% using all 50 pages, ~69% at
  top 5, and under 30% for KG questions. Ours is effectively 1.0 — 99.2% of
  gold facts sit within ±1 of something we already retrieve, from a 6,721-chunk
  local index. They fight recall; we do not.
- **Dynamism.** They report the steepest losses on real-time and
  fast-changing facts. Our corpus is static textbooks, so that entire axis is
  absent.
- **Grading.** Ours is per-fact against 123 adjudicated statements with a mode
  vote; theirs is answer-level correct/missing/incorrect.
- **Denominator.** Ours is `answerable_only` over 44 cases with zero refusals.

Two of our numbers are nonetheless directly comparable in spirit: our unfaithful
rate of **15.9%** is in line with the best systems (13.7–17.9%), and our
**contradiction rate is 0.0000** — a failure mode none of the published systems
report, because their scoring collapses it into hallucination.

The external result also **retroactively confirms the safety direction**: the
KDD Cup winners shipped "confidence estimation" as a hallucination-reduction
component. That is the same idea as our abstention gate, which we correctly
measure as *not yet shippable* (7–9 false abstains). Being on the right track
and being able to ship it are different claims.

**The one clean comparison available is CRAG Task 1** — retrieval
*summarization* from 5 provided pages, needing no web search, no mock APIs, and
no temporal reasoning. Our corpus-only generator can be run on it directly,
producing the first externally comparable number for this project. Every
internal number above 0.6932 is measured against 123 of our own gold facts and
cannot answer "is this system good at CRAG?".

## 12. Errors found and corrected

Recorded because each would have produced a false result:

- **k=20 vs k=10 confound** — every no-refine measurement used k=20 against a k=10
  baseline, making "shipping reduces cost" false at the baseline.
- **0/0 in the first author-prefix probe** — read `chunk_id` from
  `metadata`, but it lives on the DocumentStore id via `get_doc_hash`. Scored 0/0
  in both arms by construction, which looked like "no effect" rather than a bug.
- **`good_docs or docs` fallback** — reported a 60-chunk production context that
  the model never saw; the graph bounds FINAL context by `max_refined_chars`.
- **CRAG 50-case comparison** — compared an arm with no refusals against arms
  with 6, inflating the production baseline's apparent advantage.
- **Lexical-floor gate redesign** — scored refused cases against empty context
  strings, producing a clean 6/6 and 0/44 separation.
- **`context_precision` labelled "deterministic, ₹0"** — its signature requires an
  LLM and it costs ~₹4.70; it is the *expensive* metric, not the cheap one.
- **`git add -A` swept production `api.py`/`models.py`/`graph.py` changes** into
  an eval commit under a mismatched message. Split in `878d4cd`; the root cause
  was not checking `git status` first.
- **Per-chunk probe would have been reported as "no effect"** — a mean of
  1.0000 → 1.0000 reads as a null result. The signal is in the *disagreement*
  with the LLM judge (proxy 1.0, judge 0.0 on the same four cases), which is why
  the hypothesis was refuted for the right reason rather than dismissed.
- **Lexical-gate probe scored gold statements, not derived facts** — for
  unanswerable cases those assert absence, so 6/6 reading 1.0 measured the
  input's phrasing, not the check's discrimination. Reported at the time as "the
  check cannot discriminate"; the corrected run shows it discriminates and still
  loses. Same verdict, opposite reason.
- **Two bugs in the discrimination probe's own sweep, both self-inflicted.**
  The floor argument was ignored because it read a `present` flag precomputed at
  0.12, which made every row identical and looked like a flat, honest result.
  Then `caught` was computed as `u_rate * 6` when a probe is caught when the
  check says *no* evidence — inverting the confusion matrix. Both produced
  confident wrong numbers; caught only by checking that a "best separation"
  column should move when the threshold moves.
