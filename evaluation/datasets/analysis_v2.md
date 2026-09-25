# Books v2 — corpus-grounded golden dataset: analysis report

Status: pre-dataset analysis, written BEFORE any retrieval run. Gold evidence was
established from direct PDF inspection (PyMuPDF text extraction on the three source
PDFs), never from RAG/retriever output.

## ID namespace and construction

`books_v2` uses a sparse, stable `g` namespace rather than a continuous numeric
range. The shipped inventory is `g001`–`g016`, `g049`–`g060`, and `g062`–`g083`:
50 records total, with `g017`–`g048` and `g061` absent. The `g060`–`g083` slice
is a 23-record file-order tail, not a 24-record continuous dataset.

The authoritative construction source is `evaluation/suite/generate_books_v2.py`.
A current read-only AST comparison finds zero remaining field mismatches
between the generator cases and shipped JSON. The generator still omits the
later `gold_chunk_*` enrichment fields, so a raw generator run must not
overwrite the shipped dataset. Questions are literal `case(...)` calls appended
to an initially empty `CASES`
list; there is no automatic counter, question-bank import, sorting, or renaming
from `books_v1`. The generator opens the three source PDFs, records physical
`evidence_pages_pdf` indices and printed-page ranges, verifies the declared
answerable evidence anchors, and checks each unanswerable probe against all
three normalized books before writing. A later enrichment pass adds gold chunk
locators without changing IDs. See
[`evaluation/datasets/books_v2_id_provenance.md`](books_v2_id_provenance.md) for
the exact `g060`–`g083` call map and experiment-selection rules.

## Dataset/KB audit status (2026-09-23)

The offline audit found that the current 44 answerable records contain 110
required facts, 43 legacy single-string anchors, and 8 newly adjudicated
fact-level anchors; 40 cases are multi-fact and per-book completeness is not
fully represented. Before Phase 1,
the persisted 6,721-chunk index had `page=0`/`page_end=1` for every chunk; the
corrected promoted index now has physical page provenance. The g063/g069/g076
focus cases show boundary, contract, or normalization effects. See
`evaluation/results/golden_dataset_kb_root_cause_2026-09-23.md` and
`golden_dataset_kb_audit_2026-09-23.json`. The current post-adjudication
baseline is chunk-grounded R@1 34.9% (15/43), R@3 58.1% (25/43), R@5 69.8%
(30/43), R@10 76.7% (33/43), MRR@10 0.486.

## Fact-level migration status (2026-09-23)

The fact-level manifest now represents all 50 cases, 110 answerable facts, and 13
unanswerable probe facts. Eight facts have adjudicated anchors for g060, g069,
and g083; 115 remain pending. Validate it with
`evaluation/suite/validate_fact_manifest.py`; the canonical dataset and manifest
are kept separate.

## A. Corpus coverage

| Book | Title | PDF pages | Offset (pdf idx = printed + N) | Chunks in production index |
|---|---|---:|---:|---:|
| book1 | Bishop, *Pattern Recognition and Machine Learning* (2006) | 758 | 19 | 2,437 |
| book2 | Goodfellow, Bengio & Courville, *Deep Learning* (2016) | 801 | 15 | 2,680 |
| book3 | Géron, *Hands-On ML with Scikit-Learn & TensorFlow*, 1st ed. (2017) | 564 | 21 | 1,604 |

Major topics represented in the index: probability/distribution theory and EM/variational
inference (book1), optimization/regularization/convnets/autoencoders (book2), practical
scikit-learn pipelines/ensembles/deep nets/RL (book3).

## B. Dataset composition (final, as shipped)

| Category | Shipped | Examples |
|---|---:|---|
| direct_retrieval | 17 | sum-of-squares error (b1 p5), softmax stabilization (b2 p81), precision (b3 p85), model-compression transfer (b2 p448) |
| conceptual_synthesis | 8 | dropout≈bagging, BN train/test stats, Lasso geometry, n-gram lookup |
| cross_document | 5 | bias-variance (b1+b3), MAP weight decay (b2+b3), K-means (b1+b3), NFL (b2+b1/b3), GD variants (b3+b2) |
| retrieval_discrimination | 8 | pooling vs conv, Gini vs CART, K-means vs EM, NFL scope, L1 geometry, dropout rates, DAE vs undercomplete, AdaBoost vs GB |
| multi_hop | 6 | particle filter→SIR, EM bound mechanics, K-means/EM bridge, MAP→regularization, cascade, attention+enc-dec |
| unanswerable | 6 | BN 2018 benchmark number, layer normalization, Transformer, exercise-solution values, Kaggle score, XGBoost |

Total: 50 (17+8+5+8+6+6). Books: book1 15, book2 25, book3 10.
Difficulty: easy 17, medium 17, hard 16.

## C. Ground-truth methodology

1. Every positive case: pick candidate fact → locate it by direct PDF page reading (fitz
   `get_text()` on computed index, never the retriever) → copy a verbatim 60–250 char
   span of prose (avoid formulas/figures where extraction fuses symbols) → record
   printed page, computed physical index, section.
2. Multi-passage/cross-document cases are intended to require multiple source
   locations. The legacy record still stores one `expected_evidence` anchor;
   the fact-level manifest now supplies explicit anchors for the adjudicated
   g060/g069/g083 cases, with the remaining cases still pending.
3. Negative cases: phrase verified ABSENT by whole-corpus text search (all three PDFs,
   normalized matching) AND at least one related-but-insufficient passage recorded.
4. Verdict labels follow the CRAG contract: CORRECT (local evidence suffices),
   AMBIGUOUS/INCORRECT → corrective web merge acceptable, UNSUPPORTED (domain gate)
   for out-of-scope questions. Unanswerable items expect insufficient-evidence flow,
   not a fluent hallucinated answer.

## D. Potential leakage (wording that makes retrieval artificially easy)

- Four questions quote distinctive verbatim phrases in the authoring source;
  only g001 is currently marked `leakage_risk: medium` in the shipped JSON.
  The other records are marked `low`, so the leakage annotation is not a
  reliable count of distinctive questions.
- "How does X do Y?" phrasing reuses the section's own vocabulary; expected —
  corpus terminology is the correct probe — but flagged where the question is
  nearly a restatement of a heading.
- Cross-document questions name both books' concepts, which legitimately
  retrieves both; this is by design, not leakage.

## E. Ambiguity review

- Verdict prediction for sparse-evidence items (e.g. ELBO-style partial coverage) is
  model-tier dependent: local-only vs web-merge can be defensible. The intended
  mitigation is multiple `accept_verdicts`, but the shipped v2 records currently
  have one verdict each; do not assume the multi-end-state contract is present.
- "Unanswerable" requires the negative evidence to be stable; where a topic is
  partially covered (e.g. transformers appear only as named references in book2
  ch10.12/15.18-era content but no mechanism), the item states exactly which fact is
  missing so graders judge the missing piece, not the topic presence.
- Difficulty labels are heuristic (easy = verbatim definition; hard = multi-hop or
  adversarial distractor), not psychometrically calibrated.

## F. Dataset limitations

- Measures retrieval + evaluator routing behavior, not end-answer quality: no
  reference-answer LLM judge in the offline layer.
- Strong-evidence matching depends on the PDF text layer; ~46% of spans are
  verbatim-recoverable per D-030 — item selection favored recoverable prose, which
  slightly biases toward cleaner pages.
- Verdict expectations are contracts, not guarantees: model swaps change grader
  behavior; only offline retrieval labels are model-independent.
- 50 items cannot cover all 2,123 PDF pages; tail chapters (graphical models,
  sampling details, RL extras) are underrepresented by design to keep the suite
  finite and maintainable.

## G. Validation results (post-build)

- `evaluation/validate_dataset_v2.py`: structural pass; all 44 current
  answerable **single evidence anchors** verbatim-verified on declared PDF
  pages (0 review); all 6 current unanswerable probes verified absent
  corpus-wide; related-but-insufficient passages recorded for each. This does
  not verify every required fact or every named source in a cross-document
  question.
- `evaluation/suite/enrich_chunk_ids_v2.py` (historical 2026-09-18 run):
  41/43 answerable records matched to gold chunks; g004 and g076 were
  unmatched at that time. **Phase 1/3 update (2026-09-23):** g076 matches at
  position 4073, g083 is now answerable with two fact-level anchors, and g060
  has four source-specific anchors. The current count is 43/44 matched; g004
  remains unmatched. Older metric tables retain their pre-adjudication values
  and must not be silently recomputed. Fail-closed round-trip check
  (pos -> uuid -> content) passes.
- `evaluation/suite/retrieval_metrics_v2.py` (hybrid RRF, k=10): weak
  same-book Recall@1 90.7% / R@3 100% / MRR@10 .953 remain book-proximity
  signals only. **Chunk-grounded** Recall@1 36.6% (15/41), R@3 61.0%,
  R@5 70.7%, R@10 78.0%, MRR@10 0.504 — the honest evidence-chunk numbers.
  Strong-hit (verbatim span, first 120 chars) 74.4% sits between the two and
  is missing for g004/g076 by construction. No evidence is silently dropped:
  g004/g076 (unmatched) are excluded from the chunk denominator but listed;
  11 weak/strong-triage cases are printed.
- Legacy `books_v1` audit: 29/50 evidence strings failed verbatim matching
  (hallucinated spans); the validator's hardcoded book2 offset (18) was wrong
  by 3 pages — measured offset is +15 (footer "1" on pdf idx 16). Both fixed;
  v1 questions retained for history but superseded by books_v2 for scoring.
- Unit suite after changes: 62 passed. No RAG implementation files modified.

## H. 2026-09-18 audit vs golden-dataset specification

The H/I tables below are historical pre-adjudication snapshots. The current
composition and fact counts are recorded in sections B and the 2026-09-23
updates above.
Deliverable #1-#4 of the K-State evaluation task (audit before dataset work).

**H.1 Coverage of the requested question taxonomy** (50 shipped):

| Requested type | Existing category | Count |
|---|---:|
| direct factual retrieval | `direct_retrieval` | 17 |
| conceptual questions | `conceptual_synthesis` | 8 |
| multi-chunk questions | `multi_hop` (+ multi-page synthesis) | 6 (+5) |
| cross-book questions | `cross_document` | 5 |
| retrieval-distractor / near-miss | `retrieval_discrimination` | 8 |
| insufficient-evidence / unanswerable | `unanswerable` | 6 |

Every record already carries: question, category, answerability,
expected_book / chapter / expected_page_ranges (PRINTED) /
evidence_pages_pdf (PHYSICAL pdf index), required_facts, expected_verdict,
accept_verdicts, reference_answer, expected_insufficient_behavior,
difficulty, leakage_risk, insufficient_supporting_passage.

**H.2 Schema gap found (historical):** gold chunk IDs were NOT present. The
production index (6,721 chunks, pymupdf_md) had `metadata.page=0` on every
chunk before Phase 1, so the only stable chunk-level locators were (a) FAISS
docstore UUIDs (durable) and (b) position-0-based order within `all_chunks`
(verified: `index_to_docstore_id` order == `all_chunks` order).
`evaluation/suite/enrich_chunk_ids_v2.py` attaches `gold_chunk_ids` /
`gold_chunk_pos` / `gold_chunk_status` / `gold_chunk_reason`.

**H.3 Chunk-level evidence recoverability (historical 43-answerable run, offline, no LLM):**
41/43 evidence spans are verbatim-recoverable inside a chunk (squash-normalized,
full span, >=25 chars). Unrecoverable: g004 (formula "(bias)2" fuses ligatures)
and g076 (fused "vectorc") — both genuine PDF-text-layer damage, not dataset
error. Evidence spans appearing in >1 chunk: g011, g014, g068.

**H.4 Problems in the previous retrieval scoring** (fixed by the chunk-grounded
metric below):
1. Weak hit == any same-book chunk among top-k → Recall@3/5/10 = 100% is
   inflated; carries no evidence-level signal.
2. Strong-hit matched only the first 120 chars of the evidence span, so
   fused-word cases (g004/g076) were uncountable and the metric could not say
   whether the *gold chunk* itself was retrieved.
3. All `metadata.page=0` makes v1-style page-adjacency judging impossible;
   only same-source signal is available.
4. Chunk-grounded Recall@1/3/5/10 / MRR were unmeasured (they are the Honest
   number for CRAG routing). No silent exclusions: unmatched cases are
   triaged explicitly, never dropped from the report.

## I. 2026-09-18 no-anchor & cross-document investigation

Built after freezing chunk-grounded metrics (H.4), per owner directive: do NOT
tune; investigate the 11 cases where the gold chunk was absent from hybrid
top-10, then freeze retrieval evaluation. Method: `hybrid_search k=60`,
map retrieved doc -> position via `get_doc_hash`; compare gold chunk position
and gold chunk SECTION (parsed from the `[book | section: … | pp.x-y]` prefix).

**I.1 Cause classification of the 11 no-anchor cases**

| id | category | gold_chunk | gold section in top-3 | top-10 | gold@k=60 | top-10 evid word ov | cause |
|---|---|---|---|---:|---:|---:|---|
| g004 | direct | (unmatched) | - | - | - | 1.00 | PDF text-layer damage: `(bias)2` fused ligatures, no verbatim chunk (H.3) |
| g076 | multi_hop | (unmatched) | - | - | - | 0.39 | PDF text-layer damage: fused `vectorc` (H.3) |
| g006 | direct | [1413] | yes | yes | 15 | 0.85 | Rank near-miss: same section retrieved, exact chunk @15 |
| g058 | cross_document | [2890] | no | yes | 11 | 0.80 | Rank near-miss: section 5.6.1 MAP in top-10, exact chunk @11 |
| g059 | cross_document | [1413] | yes | yes | >60 | 0.75 | Gold chunk deep, but section 9.1/9.3.2 K-means/EM present; book3 (Géron) absent from top-10 (I.2) |
| g060 | cross_document | [2823] | no | yes | 21 | 0.33 | Rank near-miss: NFL + bias-variance sections from multiple books in top-10 |
| g062 | cross_document | [5507] | no | no | >60 | 0.55 | Genuine miss: batch-GD chunk buried; SGD/AdaGrad + book2 4.3/8.3 retrieved instead |
| g063 | discrim | [3602] | no | yes | >60 | 0.60 | Section 9.3 pooling handled by adjacent 9.4 conv+pooling chunks; exact 3602 deep |
| g065 | discrim | [1413] | yes | yes | 25 | 0.65 | Rank near-miss: K-means section retrieved, exact chunk @25 |
| g070 | discrim | [5702] | no | no | 31 | 0.65 | Same-section neighbors 5703/5704 in top-10 (strong ov); exact chunk @31 |
| g072 | multi_hop | [1505] | no | yes | >60 | 0.73 | EM-general chunks in top-10; exact 1505 chunk deep |

Summary over the 9 matched no-anchor cases:
- gold **section** recovered in top-10: **7/9** (top-3: 3/9) — the dominant failure
  mode is *exact-chunk ranking*, not topical retrieval failure.
- exact gold chunk recovered within k=60: only **5/9** — so "no-anchor in
  top-10" is a mix of near-misses (ranks 11-31) and genuinely deep misses (>60).
- genuine misses (>60 even): g059, g062, g063, g072. Of these only g062 lost
  its *section* too; the other three still recover the correct section.
- g070 is the strongest "miss" in substance: chunks 5703/5704 (adjacent in the
  same section) are in top-10 with evidence-word overlap 0.65/0.47 — the answer
  is reachable, the exact anchor chunk just ranks 31st.
- Implication for CRAG: the corrective layer usually receives *the right
  section* even when it does not receive the *right chunk*. The 36.6% chunk R@1
  is the honest routing ceiling; section-level evidence sufficiency is far higher.

**I.2 Cross-document book coverage (top-10, needed-books analysis)**

| id | question ask | books in top-10 | result |
|---|---|---:|---|
| g057 | bias-variance (b1+b3) | book1, book2, book3 | all present |
| g058 | MAP/ridge (b2+b3) | book1, book2, book3 | all present |
| g059 | K-means EM (b1+b3) | book1, book2 | **book3 (Géron) absent** — the genuine cross-doc gap |
| g060 | NFL/bias-var (b2+b1/b3) | book1, book2, book3 | all present |
| g062 | GD variants (b3+b2) | book2, book3 | both present |

Only one confirmed cross-document failure: g059 never surfaces Géron's book3
(top-10 was book1 x9 + book2 x1). Root cause candidate (unverified, NOT tuning):
book2 Goodfellow §5.8.2 "K-means clustering" outranks book3's prototype-based
clustering essay for the "k-means"-heavy question; no intervention made.

**I.3 Freeze declaration (retrieval evaluation)**

Per owner instruction, retrieval evaluation is now FROZEN at:
- Config: production `hybrid_retriever` (BM25 + dense RRF), k=10, unmodified.
- Metric set: chunk-grounded Recall@1/3/5/10 + MRR@10 (Honest routing numbers,
  41 matched / 2 unmatched-with-reason), same-book weak rows (book-level proxy),
  strong-hit (74.4%). All captured in `evaluation/results/retrieval_metrics_v2_output.txt`.
- No retriever/index/embedding tuning before the evaluator-benchmark rerun.
  Any future change to retrieval must re-run `enrich_chunk_ids_v2.py` (gold_chunk_pos
  is order-sensitive) and reopen this freeze.
