# Case adjudication record (2026-09-23)

The owner approved these first Phase 3 decisions, and they have been applied to
`books_v2.json` and the fact manifest. Dependent metrics still need refreshing.

Source: `evaluation/datasets/books_v2_case_adjudication_2026-09-23.json`.

## g060 — split the three-book requirement

**Proposed:** keep `answerable`, replace the composite third fact with separate
Bishop and Géron facts, and explicitly anchor Goodfellow's NFL and
task-preference facts.

| Fact | Source | Chunk position | Chunk ID |
|---|---:|---:|---|
| NFL / no universal best algorithm | book2 | 2823 | `a6aa7653-02f9-468f-92e8-eb9600ce4ecb` |
| Task-dependent regularization | book2 | 2827 | `19c8fb73-cee9-45ec-b1ca-d0056a579909` |
| Bishop bias-variance decomposition | book1 | 520 | `39f47eff-6b30-4254-8ff3-0dd9e7bcfeec` |
| Géron underfit/overfit bias-variance tradeoff | book3 | 5534 | `038e89f6-423d-4792-94d6-902fd6f7fff7` |

The current composite `"Geron/Bishop"` fact is the main schema problem. A
single citation must not stand in for both books.

## g069 — remove the unprompted constraint

**Proposed:** keep `answerable`, but remove:

```text
differs from plain undercomplete: no corruption
```

The question asks what the DAE corruption process feeds into the network. The
DAE source at book2 chunk position 4190 directly supports the two retained
facts. The undercomplete section at position 4166 exists in the KB but is not
needed to answer the literal question.

This removes the citation-unverified third facet that caused the evaluator
conflict in the prior union20 result.

## g083 — reclassify as answerable

**Proposed:** change `unanswerable` to `answerable`.

The model-compression section states that a smaller model is trained to match a
larger model's function and can copy its posterior distribution over incorrect
classes:

- position 3970: student matches teacher outputs;
- position 3971: student copies teacher posterior distribution.

The exact phrase “knowledge distillation” is absent, but the requested
teacher/student transfer mechanism is present. If accepted, the unanswerable
safety denominator changes from 7 to 6 and all affected safety metrics must be
recomputed.

## Review boundary

These decisions are now applied. The canonical labels, fact lists, and
fact-level anchors for g060/g069/g083 are updated; dependent D-044/D-048/D-050
metrics must be recomputed against the new 44/6 dataset split.
