# Evaluator consistency and citation audit (2026-09-23)

## Scope

This audit stops retrieval redesign and isolates evaluator behavior for g060 and
g069. It uses the saved union10/union20 contexts, then runs a separate
citation-level Jev choice probe. The first probe preserves the saved order; the
repeat deterministically shuffles candidate order. No generation calls and no
retrieval-policy changes were made.

- First citation probe: 12 Jev calls, 12/12 successful.
- Shuffled citation repeat: 12 Jev calls, 12/12 successful.
- Total: 24 Jev calls, 0 generation calls, 0 API/parsing failures.
- Citation answers are typed source selections, not free-text quotations.

Artifacts:

- `evaluation/results/evaluator_consistency_audit_2026-09-23.json`
- `evaluation/results/citation_level_probe_2026-09-23.json`
- `evaluation/results/citation_level_probe_shuffled_2026-09-23.json`

## g060: confirmed facet/global inconsistency

The saved union10 grade has all three required facets `SUPPORTED`, coverage
`1.0`, and direct support probabilities of approximately `0.96/0.94/0.79`.
Nevertheless, the same evaluator emits:

- `answerability_classification=INSUFFICIENT` (`SUFFICIENT` probability 0.25)
- `answerable=NO`
- route `TR9b`

The separate citation probe found a source for every required facet in both
union10 and union20:

| Required fact | Citation result | Saved-order confidence |
|---|---:|---:|
| No Free Lunch / no universal best algorithm | found | 0.72 |
| Regularization encodes task preferences | found | 0.94 |
| Bias/variance trade-off guides capacity | found | 0.94 |

The shuffled repeat also found a citation for every facet. The selected source
identity changed for two union20 facts, so source identity is order-sensitive,
but citation existence was stable.

**Conclusion:** g060 is an evaluator aggregation/global-label failure, not a
retrieval failure. The global classifier is contradicting its own successful
per-facet outputs and the citation probe.

## g069: citation missing despite sufficient/generate

The saved union10 grade is `INSUFFICIENT/RETRY_LOCAL`. The citation probe finds
sources for:

1. DAE input/corrupted-point evidence;
2. reconstruction of the original point;

but returns `NONE` for:

> differs from plain undercomplete: no corruption

The confidence for `NONE` is 0.70.

The saved union20 grade changes to `SUFFICIENT/answerable=YES/GENERATE`, but
the citation probe still finds the first two sources and still returns `NONE`
for the required undercomplete-autoencoder distinction. The `NONE` confidence
is 0.52. The shuffled repeat reproduces the same `NONE` outcome for the third
fact.

The local exact-term audit independently finds no candidate passage containing
`undercomplete`, `code dimension`, or `without corruption` in the saved
union20 candidate set. The passages discuss DAE corruption and reconstruction,
but do not explicitly establish the requested contrast.

**Conclusion:** g069 union20 is not a citation-verified retrieval success. The
global `SUFFICIENT`/`GENERATE` result is evaluator overacceptance or a
facet/global aggregation failure, and should not count as recovered evidence.

## Consistency rules exposed

The audit supports these evaluation-only checks:

1. A global `SUFFICIENT` result must not coexist with a required facet that is
   `PARTIAL`, `MISSING`, or citation `NONE`.
2. A `GENERATE` route must require a citation-level result for every required
   fact, not only high semantic support probabilities.
3. A facet/global disagreement must be recorded as an evaluator error rather
   than converted into a retrieval diagnosis.
4. Candidate-order changes may alter which source is selected, so citation
   identity needs an independent citation check; citation existence was stable
   for the two audited cases.

These checks are diagnostics only. No production gate or graph rule was
changed.

## Next move

Do not redesign retrieval now. First run a small evaluator-only adjudication:

- repeat g060/g069 citation probes with candidate order shuffled (completed);
- obtain an independent citation/answer adjudication for the conflicting
  global labels;
- test the deterministic “all required facets cited” consistency rule offline
  against the saved raw grades;
- treat g069 union20 as invalid until the missing contrast is cited.

Only after the evaluator is calibrated should retrieval expansion or union
composition be reconsidered.

## Decision

- g060: **evaluator/global-label conflict confirmed**.
- g069: **citation-missing false positive confirmed for the required
  undercomplete-autoencoder distinction**.
- Retrieval redesign: **deferred**.
- Production changes: **none**.
