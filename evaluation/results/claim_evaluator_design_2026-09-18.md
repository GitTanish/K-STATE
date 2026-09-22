# Claim-Level Evaluator — Design Document

- **Date**: 2026-09-18
- **Status**: implemented (standalone), benchmarked, production **not** rewired
- **Module**: `evaluation/suite/claim_evaluator.py`
- **Benchmark**: `evaluation/suite/claim_evaluator_benchmark.py`
- **Tests**: `tests/test_claim_evaluator.py` (32 tests)
- **Predecessor**: D-041 grader comparison (continuous-score → threshold was model-dependent)

## 1. Motivation

The legacy evaluator (`graph.eval_each_doc_node`) asked one LLM call to score each
chunk 0.0–1.0, blended the scores (`0.65*max + 0.35*mean(top3)`), and cut them at
`upper_th=0.7` / `lower_th=0.1`. Every verdict therefore depended on a continuous
scale the model alone controlled. D-041 showed the consequence: swapping the
reasoning LLM changed 8/26 verdicts (qwen 46.2% vs gpt-oss 57.7%), because the two
models placed the *same evidence* in different places on that scale.

The redesign moves every decision that can be made from discrete, checkable facts
into deterministic code, and reduces the LLM to one narrow, auditable question per
required fact.

## 2. Architecture

```
Retrieved evidence
      |
      v
[1] Deterministic evidence checks ............... no LLM  (availability, coverage,
      |                                                     relatedness, gold chunk)
      v
[2] Claim-level LLM verification ................ 1 LLM call: per-claim support,
      |                                            evidence ids + verbatim quote
      v
[3] Deterministic consistency constraints ....... no LLM  (identity, enum, index,
      |                                                     quote containment)
      v
[4] Deterministic aggregation ................... no LLM  (rules R0–R7)
      |
      v
CORRECT / AMBIGUOUS / INCORRECT / UNSUPPORTED
```

The LLM's remit is deliberately one question per claim: *does the supplied
evidence support / partially support / contradict / not address this required
fact?* It is forbidden to answer the question, use outside knowledge, or decide
the final verdict. It may not invent evidence: any positive claim must carry a
verbatim quote from a cited chunk, and code verifies that quote against the chunk.

## 3. Deterministic evidence checks (stage 1)

`compute_deterministic_signals()` — pure, no I/O, fully unit-tested:

| Signal | Meaning |
|---|---|
| `has_evidence` / `chunk_count` | retrieval produced usable chunks; empty → fail-closed |
| `empty_chunk_indexes` | chunks that are blank after normalization |
| `per_claim_best_coverage[i]` | max info-token coverage of claim *i* by any chunk |
| `best_question_coverage` | max info-token coverage of the question by any chunk |
| `related` (`related_value >= 0.25`) | related-but-not-answering material exists |
| `gold_chunk_present` / `gold_chunk_rank` | gold chunk known and in the candidate set |

`info_tokens()` keeps numbers, original-case tokens (acronyms/proper nouns such
as BN/GD/NFL/MAP) and long content words, and drops function words — so coverage
is driven by entities and numerics, the robust lexical signals, not by stopwords.
Normalization reuses the books_v2 ground-truth `squash` semantics (NFKC,
linebreak-hyphen fusion, alphanumeric squash) so quote and span checks are
space/PCB-artifact tolerant.

The `related` signal is the only remaining threshold (`RELATED_COVERAGE_THRESHOLD
= 0.25`). It is deterministic and model-independent: its sole job is to keep the
AMBIGUOUS band ("related material exists but nothing is grounded") instead of
collapsing everything unsupported to INCORRECT. It can never turn a positive
LLM verdict into CORRECT, and it can never raise a supported claim.

## 4. Claim verification (stage 2)

Structured contract (`BatchedClaimVerification`):

| Field | Constraint |
|---|---|
| `claim_id` | must be an input claim id (`c0`,`c1`,…) |
| `claim_text` | must echo the input claim |
| `status` | `SUPPORTED` \| `PARTIAL` \| `MISSING` \| `CONTRADICTED` |
| `evidence_chunk_ids` | zero-based indexes into the supplied chunks |
| `evidence_quote` | verbatim span from a cited chunk (required for positive status) |
| `confidence` | audit only — **never** used in aggregation |
| `reason` | short justification, audit only |

## 5. Deterministic consistency constraints (stage 3)

`constrain_claim_results()` — hard code checks that run before any verdict:

1. **Claim identity** — `claim_text` must match the input claim (normalized).
   A rewritten claim is discarded (`MISSING`, reason "echo mismatch").
2. **Status enum** — out-of-enum status → `MISSING`.
3. **Chunk-index validity** — out-of-range ids are dropped and flagged.
4. **Quote containment** — a `SUPPORTED`/`PARTIAL` claim must have a non-empty
   `evidence_quote` that literally occurs in a cited chunk (whitespace-normalized
   or squash-normalized). If not:
   - `SUPPORTED` → downgraded to `PARTIAL`
   - `PARTIAL` → downgraded to `MISSING`
   This is the anti-hallucination guard: the model cannot assert support it
   cannot point to in the text.
5. **Omissions** — a claim the verifier did not return is `MISSING` (audited as
   "not returned"), never silently supported.
6. **Phantoms** — ids/texts not in the input are rejected with an audit note.
7. **Fail-closed** — a parse/LLM error marks every claim unsupported; the verdict
   falls to INCORRECT exactly as the legacy node did.

## 6. Aggregation rules (stage 4)

`aggregate_claims()` — the single, explicit, testable verdict function.
Support per claim: `SUPPORTED=1.0`, `PARTIAL=0.5`, `MISSING=0.0`,
`CONTRADICTED=0.0`.

| Rule | Condition | Verdict |
|---|---|---|
| R0 | no claims supplied | INCORRECT (fail-closed) |
| R1 | no evidence chunks | INCORRECT (fail-closed) |
| R2 | all claims SUPPORTED, none contradicted | **CORRECT** |
| R3 | some claims supported (`0 < support < 1`), none contradicted | **AMBIGUOUS** |
| R4 | nothing supported but `related` evidence present | **AMBIGUOUS** |
| R5 | any claim CONTRADICTED | AMBIGUOUS (blocks CORRECT) |
| R6 | nothing supported, no related evidence, no contradiction | **INCORRECT** |
| R7 | question not answerable and nothing supported | UNSUPPORTED |

Notes on intentional choices:
- No confidence threshold, no score blending, no per-verdict magic number beyond
  `support == 1.0` / `support > 0`. The LLM's `confidence` is recorded but inert.
- CONTRADICTED is the LLM's semantic call; aggregation only uses it as a
  *blocker* (never CORRECT), consistent with the rule that contradiction cannot
  be reliably determined by code.
- UNSUPPORTED is reserved for the golden `answerability` gate; the 26-case
  synthetic benchmark does not exercise it (rule covered by unit test only).

## 7. Audit output

Every evaluation returns a `ClaimEvaluation` containing the verdict, the rule
that produced it, per-claim status/quote/verification, the deterministic
signals, and a human-readable `explain` list (e.g. *"support=0.00 … | related
evidence present (coverage 0.40 ≥ 0.25) but no claim supported | R4"*). The
benchmark persists the full record as JSON per model.

## 8. Reused vs new

- **Reused**: `ModelRouter`, `Stage.DOC_GRADING` policy stage (so `--model` /
  `STAGE_DOC_GRADING_MODEL` and `reasoning_effort=low` wiring are shared with
  the legacy grader), `squash` normalization semantics, benchmark case corpus.
- **New**: everything in §3–§7. `graph.py` and retrieval are untouched.

## 9. Ground-truth issues found (documented, NOT changed)

Per benchmark-integrity rules, the following were observed rather than silently
"fixed". All are in `evaluator_benchmark_v2.py`'s frozen cases.

1. **`inherited_clean_correct`, `inherited_all_good`, `inherited_mixed_majority`**
   carry `expected_verdict=CORRECT` but their supplied "correct" chunk
   (`EVID_CORRECT_GD`) is the sum-of-squares *error-function* span. It does not
   explain gradient descent's update rule, does not mention momentum
   (`inherited_all_good`'s actual question), and does not contain the step-size
   statement (`inherited_mixed_majority`). Four different graders across two
   architectures all score it as unsupported — the evidence does not support the
   labelled verdict. Flagged for separate owner review.
2. **`related_sparse_for_conv`, `tangential_gd_for_nfl`, `tangential_bias_for_pooling`**
   expect `AMBIGUOUS`, but all four grader configurations (legacy qwen/oss, new
   qwen/oss) return INCORRECT. The expected "tangential → AMBIGUOUS" band is not
   reproduced by any judge; flagged as label-debatable.
3. **`related_boosting_for_xgboost`** is a genuine boundary: its claim/evidence
   lexical coverage is 0.20, just under the deterministic 0.25 relatedness floor,
   so the new evaluator maps a debatable `AMBIGUOUS` label to INCORRECT.

## 10. Limitations

- Claim lists are required input. `books_v2` provides `required_facts`, but the
  26 synthetic cases do not; the benchmark adds a question-derived companion
  claims file (same 26 cases/evidence/expected verdicts, new input dimension).
- Semantic support remains the LLM's job by design, so the CORRECT boundary is
  still LLM-dependent; the redesign makes every *other* boundary deterministic
  (see analysis §11).
- `MAX_STAGE_TOKENS=2048` caps the batched claim output; fine for the benchmark
  (1 claim/case) and small claim sets, a consideration for questions with many
  required facts.
- `related` uses lexical overlap, which is a heuristic; documented, constant, and
  identical across models, but it is a heuristic.
