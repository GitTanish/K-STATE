# Phase 2 fact-level manifest scaffold (2026-09-23)

## Scope

The initial scaffold was non-destructive. After explicit approval, the three
adjudicated case records were applied to `books_v2.json`; IDs remain unchanged.

Files:

- Schema: `evaluation/datasets/books_v2_fact_manifest.schema.json`
- Manifest: `evaluation/datasets/fact_manifest.json` (canonical)
- Compatibility mirror: `evaluation/datasets/books_v2_fact_manifest.json`
- Builder: `evaluation/suite/build_fact_manifest.py`
- Validator: `evaluation/suite/validate_fact_manifest.py`
- Result: `evaluation/results/fact_manifest_validation_2026-09-23.json`

## Counts

- Cases: **50**;
- answerable cases: **44**;
- unanswerable cases: **6**;
- answerable required facts: **110**;
- unanswerable probe facts: **13**;
- total manifest facts: **123**;
- adjudicated fact anchors: **8**;
- pending fact anchors: **115**.

The original Phase 2 “108 facts” count was before adjudication. The approved
changes add one g060 fact, remove one g069 fact, and move g083’s two facts from
negative to answerable, yielding 110 answerable facts and 13 negative-probe
facts.

## Schema behavior

Each case now has:

- `case_id` and `case_type`;
- `answerability`;
- `required_sources`;
- `source_status`;
- one object per required fact;
- stable fact IDs such as `g062-f01`;
- `gold_anchors` populated only for the three adjudicated cases;
- `adjudication_status` is `adjudicated` for those eight facts and `pending`
  for the remaining 115;
- the legacy single anchor preserved under `legacy_anchor`.

Cross-document source lists are provisional:

- g057: book1 + book3;
- g058: book2 + book3;
- g059: book1 + book3;
- g060: book1 + book2 + book3;
- g062: book2 + book3.

The g060/g069/g083 anchors are now adjudicated; all other fact-level anchors
remain pending. The validator confirms structural validity, source-dataset hash
matching, 50 case IDs, 123 unique facts, 110 answerable facts, 13 negative
facts, 8 populated anchors, and 115 pending facts.

Both the existing environment and a clean temporary environment using the full
240-package lock pass the manifest validator. The manifest is now a partial
Phase 3 artifact; the remaining 115 facts still require adjudication and
re-anchoring. Candidate-only mining is recorded in
`evaluation/datasets/books_v2_fact_anchor_candidates_2026-09-23.json`.
