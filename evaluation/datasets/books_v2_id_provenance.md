# `books_v2` ID namespace and provenance

## Purpose

This document defines the `g` identifier namespace used by
`evaluation/datasets/books_v2.json` and records exactly how the records from
`g060` through `g083` were authored. The identifiers are stable dataset IDs; they
are not generated from a counter, not a continuous numeric range, and not a
renaming of the legacy `books_v1` IDs.

## Namespace inventory

The shipped `books_v2` file contains 50 records in this order:

| ID block | Count | Category |
|---|---:|---|
| `g001`–`g016` | 16 | `direct_retrieval` |
| `g049`–`g056` | 8 | `conceptual_synthesis` |
| `g057`–`g060`, `g062` | 5 | `cross_document` |
| `g063`–`g070` | 8 | `retrieval_discrimination` |
| `g071`–`g076` | 6 | `multi_hop` |
| `g077`–`g082` | 6 | `unanswerable` |
| `g083` | 1 | `direct_retrieval` (adjudicated from original `unanswerable`) |
| **Total** | **50** | |

The numeric-looking namespace has gaps: `g017`–`g048` and `g061` do not occur
in the shipped file or in the generator. No upstream question-ID mapping or
reason for the gaps is recorded. Do not synthesize `g061` or treat the missing
numbers as failed/retired cases without new source evidence.

The slice written as `g060–g083` is therefore **23 records**, not 24:

- `g060`;
- `g062`–`g076` (15 records);
- `g077`–`g082` (6 records);
- `g083` (1 record, now answerable after adjudication).

It is a contiguous **file-order tail** beginning at `g060`, but it is not a
continuous numeric interval because `g061` is absent.

## How the records were created

The authoritative authoring source is
`evaluation/suite/generate_books_v2.py`. The previously observed encoding drift
in 18 evidence literals and five reference answers has been repaired; the
read-only full-field alignment gate now passes. The generator still does not
add the later `gold_chunk_*` enrichment fields, so do not overwrite the shipped
JSON with a raw generator run.

1. The script opens the three source PDFs (`book1`, `book2`, `book3`) with
   PyMuPDF and derives printed pages from measured offsets:
   `book1 +19`, `book2 +15`, `book3 +21`.
2. It initializes an empty `CASES` list. Every question is supplied as a
   literal `case(...)` call; `case()` appends the supplied ID and fields. There
   is no automatic numbering, question-bank import, sorting, ID-range filter,
   or conversion from `books_v1`.
3. The literal calls define the question wording, category, answerability,
   expected book, physical PDF page indices, source-evidence anchor,
   `required_facts`, reference answer, difficulty, and insufficient-evidence
   behavior.
4. Before writing `books_v2.json`, the generator verifies each answerable
   record's `expected_evidence` on its declared physical PDF pages. For each
   unanswerable record, it checks that the declared probe phrase is absent from
   the normalized text of **all three** books. A failed check stops generation.
5. The generator writes all accumulated cases only after those checks and its
   40–60-record size gate pass. It does not select records based on retrieval
   results.
6. Later, `evaluation/suite/enrich_chunk_ids_v2.py` adds durable
   `gold_chunk_ids`, `gold_chunk_pos`, status, and reason fields. This is an
   offline index-enrichment pass; it does not create, renumber, filter, or
   reorder IDs.

The automated generator verifies the declared `expected_evidence` anchor. It
does not independently verify every item in a multi-fact `required_facts` list;
those facts remain authored dataset labels and are evaluated separately by the
benchmarks.

## Exact `g060`–`g083` construction map

Page values below are the generator's physical `evidence_pages_pdf` indices,
not printed page numbers. The source call ranges are in
`generate_books_v2.py`.

| ID | Call lines | Category / answerability | Declared book and physical pages | Creation details |
|---|---:|---|---|---|
| `g060` | 283–289 | `cross_document` / answerable | `book2`, `[131, 135]` | Three-book synthesis: NFL, task-dependent regularization, and bias/variance capacity. |
| `g062` | 291–297 | `cross_document` / answerable | `book3`, `[136]` | Maps Geron batch/mini-batch/SGD variants to Goodfellow's first-order taxonomy. |
| `g063` | 301–308 | `retrieval_discrimination` / answerable | `book2`, `357` | Pooling invariance versus convolution equivariance. |
| `g064` | 310–317 | `retrieval_discrimination` / answerable | `book3`, `194` | CART Gini default versus entropy alternative. |
| `g065` | 319–326 | `retrieval_discrimination` / answerable | `book1`, `443` | K-means nearest-prototype assignment versus EM responsibilities. |
| `g066` | 328–335 | `retrieval_discrimination` / answerable | `book2`, `131` | NFL averaging scope and real-world assumptions. |
| `g067` | 337–344 | `retrieval_discrimination` / answerable | `book3`, `[152, 153]` | Lasso L1 geometry versus Ridge L2 shrinkage. |
| `g068` | 346–353 | `retrieval_discrimination` / answerable | `book2`, `274` | Hidden dropout rate `0.5` versus input rate `0.8`. |
| `g069` | 355–362 | `retrieval_discrimination` / answerable | `book2`, `525` | DAE corruption/reconstruction versus plain undercomplete AE. |
| `g070` | 364–371 | `retrieval_discrimination` / answerable | `book3`, `[213, 216]` | AdaBoost reweighting versus gradient-boosting residual fitting. |
| `g071` | 375–381 | `multi_hop` / answerable | `book1`, `[664, 554]` | Particle filter linked to Bishop's earlier SIR formalism. |
| `g072` | 383–389 | `multi_hop` / answerable | `book1`, `[469, 470]` | EM lower bound, KL gap, and monotonic likelihood improvement. |
| `g073` | 391–397 | `multi_hop` / answerable | `book1`, `[443, 469]` | K-means hard assignments as the EM/GMM limit. |
| `g074` | 399–405 | `multi_hop` / answerable | `book2`, `[154, 135]` | MAP prior linked to weight decay and regularization. |
| `g075` | 407–413 | `multi_hop` / answerable | `book2`, `[462, 464]` | Cascade-of-classifiers capacity/speed trade-off. |
| `g076` | 415–421 | `multi_hop` / answerable | `book2`, `[489, 490]` | Attention weights combined with encoder-decoder context. |
| `g077` | 425–434 | `unanswerable` / unanswerable | `book3`, `304` | Missing post-2017 ImageNet benchmark number; related BN result supplied. |
| `g078` | 436–445 | `unanswerable` / unanswerable | `book2`, `274` | Layer normalization absent; batch normalization is related context. |
| `g079` | 447–456 | `unanswerable` / unanswerable | `book2`, `490` | Transformer/self-attention architecture absent; RNN attention is related context. |
| `g080` | 458–467 | `unanswerable` / unanswerable | `book3`, `187` | SVM exercise prompt exists, but its accuracy solution is absent. |
| `g081` | 469–478 | `unanswerable` / unanswerable | `book3`, `257` | Kaggle competition score absent; cross-validation scores are related context. |
| `g082` | 480–489 | `unanswerable` / unanswerable | `book3`, `216` | XGBoost/early-stopping details absent; gradient boosting is related context. |
| `g083` | 491–500 | original `unanswerable`; current `direct_retrieval` / answerable | `book2`, `463` | Original negative probe was reclassified after model-compression evidence was adjudicated as teacher/student output transfer. |

For `g077`–`g083`, the original literal calls set
`verdict="UNSUPPORTED"`, `answerability="unanswerable"`, an absent probe, and a
related passage. The current canonical dataset has since applied the approved
adjudications: g083 is answerable `direct_retrieval`; the other six negative
probes remain unanswerable.

## Benchmark selection after creation

Dataset authorship and experiment selection are separate:

- The D-044 claim benchmark historically loaded `books_v2` and removed the seven
  negative records by design. Its 43-case results predate the approved g083
  reclassification; the current dataset has 44 answerable and 6 unanswerable
  records.
- The D-045/D-050 triage benchmark historically loaded all 50 records,
  including the original `g077`–`g083` negative block. Any new run must use the
  current labels and recompute safety denominators.
- The D-048 corrective pool is not a range. It is the historical 14 rows whose
  D-050 Jev decision was `RETRY_LOCAL`:

  `g059, g060, g062, g063, g069, g071, g072, g074, g076, g077, g078, g079, g082, g083`.

- The failure deep dive is a six-case analysis slice:
  `g060, g062, g063, g069, g074, g076`.
- The citation-level probes are a two-case analysis slice: `g060` and `g069`.

Therefore, phrases such as “the g060–g083 dataset” or “the 50-question
continuous range” are incorrect. Use “the `g060`–`g083` file-order tail” or
name the actual experiment pool.

## Other ID namespaces

Do not merge these namespaces:

- `q001`–`q050`: legacy `evaluation/datasets/books_v1.json`.
- `g001`–`g083` with gaps: shipped `books_v2` dataset.
- Numeric `1`–`30`: `tests/golden_set.py` unit-test questions.
- Named cases such as `correct_nfl_question`: evaluator benchmark fixtures.
- `A`–`H`: the focused D-049 answerability probe; these are not `books_v2`
  records.

Benchmark artifacts copy an existing dataset ID into a `cid` field; they do
not assign new IDs.

## Source locations

- Dataset schema and records: `evaluation/datasets/books_v2.json`
- Composition and source-verification notes: `evaluation/datasets/analysis_v2.md`
- Literal case construction: `evaluation/suite/generate_books_v2.py`
- Chunk-ID enrichment: `evaluation/suite/enrich_chunk_ids_v2.py`
- Dataset validator: `evaluation/validate_dataset_v2.py`
- D-044 answerable-only loader: `evaluation/suite/books_claim_benchmark.py`
- D-045/D-050 full-set triage: `evaluation/suite/triage_router_benchmark.py`
- D-048 RETRY pool: `evaluation/suite/retry_local_validation.py`
