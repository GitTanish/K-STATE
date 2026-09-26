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

1. **Oracle upper bound — the next experiment, ₹2.1.** Feed the model *only the
   gold anchor chunks*. It answers the question everything else circles: if
   perfect retrieval still scores ~0.75, the ceiling is the model reading the
   evidence plus the prompt, and retrieval work is finished permanently. If it
   scores ~0.9, selection — not recall — is still the lever. Label-using
   diagnostic arm; must never ship as a configuration.
2. **Judge noise is the binding constraint on every answer metric.** ~₹6 per
   repeat; 8 repeats ≈ ₹51 drops the floor to ~0.028. Only worth spending once
   item 1 says there is a real effect to resolve.
3. **g083 and three unreachable gold chunks** (positions 520, 3970, 5519).
   Budget-limited: 3970 ranks 8th in its per-fact list and round-robin
   interleaving across 2 facts cannot reach slot 8 in 10 chunks. Predicted before
   the run and confirmed: g083 scores 0.08–0.10 in every arm.
4. **Context budget untested properly.** 10 → 14 chunks was never A/B'd end to
   end at sufficient repeats; earlier evidence suggested no gain.
5. **Router-to-graph wiring.** TR8/TR11 are validated in the router and exercised
   by the harness, but `graph.py` does not consult the triage gate, so the
   production path still has no abstention. This is the largest product risk
   outstanding.
6. **g059 category label** is still `cross_document` although the case is now
   single-book, so per-category recall buckets describe the question rather than
   the evidence.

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
