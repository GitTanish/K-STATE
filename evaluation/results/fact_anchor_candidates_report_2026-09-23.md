# Pending fact-anchor candidates (2026-09-23)

`books_v2_fact_anchor_candidates_2026-09-23.json` contains deterministic lexical
candidate chunks for the 115 facts not yet adjudicated. It is explicitly
`candidates_only_not_gold`; no candidate was promoted automatically.

The miner:

- restricts candidates to the case's provisional `required_sources` when
  present;
- scores token overlap between the authored fact and chunk text;
- records source, physical page, page range, chunk position/hash, matched
  tokens, and an excerpt;
- retains multiple candidates per fact for independent review.

High-scoring candidates are not sufficient by themselves. For example, the
g063 candidates include the complete equivariance chunk at position 3592 and
continuation fragments around 3602/3621; those still require a human/source
adjudication to decide whether a fact is self-contained. The same caution
applies to g062, g074, and g076 candidates.

The next step is source-level adjudication of these candidates, not automatic
population of the canonical manifest.
