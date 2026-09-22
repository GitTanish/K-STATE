# Retrieval investigation: 11 no-anchor cases + cross-document coverage (2026-09-18)

Captured from `diag_summary.py` / `diag_sections.py`. Method: production
`hybrid_retriever` k=60 (NOT tuned), retrieved doc -> position via
`get_doc_hash`, gold chunk section parsed from `[book | section: ... | pp.x-y]`
content prefix. Full analysis: `evaluation/datasets/analysis_v2.md` section I.

## 11 no-anchor cases (gold chunk absent from hybrid top-10)

| id | category | gold_chunk | gold section in top-3 | top-10 | gold@k=60 | top-10 evid word ov |
|---|---|---|---|---:|---:|---|
| g004 | direct_retrieval | (unmatched) | - | - | - | 1.00 |
| g006 | direct_retrieval | [1413] | True | True | 15 | 0.85 |
| g058 | cross_document | [2890] | False | True | 11 | 0.80 |
| g059 | cross_document | [1413] | True | True | None | 0.75 |
| g060 | cross_document | [2823] | False | True | 21 | 0.33 |
| g062 | cross_document | [5507] | False | False | None | 0.55 |
| g063 | retrieval_discrimination | [3602] | False | True | None | 0.60 |
| g065 | retrieval_discrimination | [1413] | True | True | 25 | 0.65 |
| g070 | retrieval_discrimination | [5702] | False | False | 31 | 0.65 |
| g072 | multi_hop | [1505] | False | True | None | 0.73 |
| g076 | multi_hop | (unmatched) | - | - | - | 0.39 |

Summary over 9 matched: gold section in top-10 = 7/9; exact gold chunk within
k=60 = 5/9. Dominant failure mode is exact-chunk ranking, not topical retrieval.

## Cross-document book coverage (top-10)

| id | books in top-10 |
|---|---|
| g057 | book1, book2, book3 |
| g058 | book1, book2, book3 |
| g059 | book1, book2 |
| g060 | book1, book2, book3 |
| g062 | book2, book3 |

Confirmed cross-document gap: g059 never surfaces book3 (Geron).