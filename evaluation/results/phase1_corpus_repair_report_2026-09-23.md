# Phase 1 corpus freeze and deterministic repair (2026-09-23)

## Scope

This phase freezes the corpus/toolchain, repairs deterministic source/normalization
 defects, and restores page provenance. It does not change chunk geometry,
 schema, queries, routing, or generation behavior.

## Toolchain and input freeze

- Direct package lock: `evaluation/requirements-phase1.lock.txt`
- Full transitive lock: `evaluation/requirements-phase1.full.lock.txt`
- Manifest: `evaluation/results/phase1_manifest_2026-09-23.json`
- Python: 3.11.14
- Key locked versions: `pymupdf4llm/PyMuPDF 1.28.2`,
  `langchain 1.2.17`, `langchain-core 1.4.9`,
  `langchain-community 0.4.1`, `langchain-text-splitters 1.1.2`,
  `faiss-cpu 1.13.2`, `sentence-transformers 5.4.1`.
- The manifest includes SHA-256 hashes for the PDFs, dataset, generator,
  retrieval code, production and alternate index artifacts, and Phase 1
  scripts.

## Generator repair

The generator contained 18 mojibake `expected_evidence` values and five
additional mojibake `reference_answer` values relative to the shipped JSON.
Only those exact fields were repaired. The read-only gate
`evaluation/suite/verify_generator_alignment.py` now reports:

```text
50 generator cases
50 shipped cases
expected_evidence_mismatches: []
other_field_mismatches: []
```

A raw generator run is still not a replacement for the shipped file because it
does not add the later `gold_chunk_*` enrichment fields.

## g076 normalization repair

The persisted Markdown index contains a repaired attention/context-vector chunk
at position 4073, while the raw PDF anchor contains fused `context vectorc`
text. `enrich_chunk_ids_v2.py` now has a narrowly scoped g076 fallback that
matches the repaired Markdown representation and records the match mode.

Current result:

- matched answerable anchors: **43/44**;
- unmatched: g004 only;
- g076: position 4073, reason recorded as compact fused-token normalization;
- g083: two adjudicated model-compression anchors.

## Page provenance repair

`retrieval.py` now:

- prefers one-based `metadata.page_number`;
- supports legacy one-based `metadata.page`;
- rejects missing or invalid page metadata instead of silently assigning page 1;
- leaves chunk-size, overlap, section, and body geometry unchanged.

The corrected alternate index was built and verified before promotion:

- 6,721 chunks;
- BM25 documents: 6,721;
- FAISS vectors: 6,721;
- docstore entries: 6,721;
- position mappings: 6,721;
- zero page-range errors;
- zero docstore/content mismatches;
- identical ordered body hash before and after page repair.

The verified alternate artifacts were promoted to production after approval.
The previous production artifacts are preserved in
`phase1_backup_2026-09-23/`. Gold chunk IDs were re-enriched after promotion.

## Verification

- `evaluation/validate_dataset_v2.py`: **PASS** — 50 records, 44 answerable
  anchors, 6 corpus-wide absent probes;
- `evaluation/suite/verify_generator_alignment.py`: **PASS**;
- `evaluation/suite/verify_phase1_index.py`: **PASS**;
- clean temporary environment from the full 240-package lock: **PASS**;
  zero package mismatches and `pymupdf4llm` page probe returned physical page
  number 132 for zero-based PDF index 131;
- focused repository tests: **102 passed**;
- production page metadata: 627 distinct physical page values; no longer all
  `page=0/page_end=1`;
- post-promotion evidence-only baseline after the approved adjudications
  (`retrieval_metrics_v2.py`): weak same-book R@1 90.9%, strong-hit 72.7%,
  chunk-grounded R@1 34.9% (15/43), R@3 58.1% (25/43), R@5 69.8% (30/43),
  R@10 76.7% (33/43), MRR@10 0.486; g083 is now included and only g004 is
  excluded from the gold denominator.

## Boundary

Phase 1 did not perform fact-level adjudication or new retrieval experiments.
The Phase 2/3 manifest now contains eight adjudicated anchors for g060, g069,
and g083; 115 facts remain pending, and the new Groq benchmark remains gated.
