# Golden dataset and knowledge-base root-cause audit (2026-09-23)

## Executive conclusion

Problem 2 is not caused by Groq throttling. Throttling only prevents a clean
final-answer measurement. The offline evidence shows several independent causes
for the observed retrieval/evaluator behavior:

1. The golden contract records one evidence anchor per case, while the questions
   require as many as 108 facts across the 43 answerable cases.
2. Cross-document records do not encode one source anchor per named book.
3. Some questions and their `required_facts` ask for different things.
4. The persisted index contains relevant evidence that is poorly ranked or split
   across chunks.
5. Page provenance in the persisted index is invalid (`page=0` for all 6,721
   chunks), limiting source-level diagnosis.
6. Jev has separate facet/global and citation-consistency failures.

The Groq run should wait until the dataset/index contract is corrected or
explicitly frozen for a diagnostic run.

## Audit method and artifacts

No Groq generation or Jev calls were made for this audit.

- Dataset: `evaluation/datasets/books_v2.json`
- Authoring source: `evaluation/suite/generate_books_v2.py`
- Chunk enrichment: `evaluation/suite/enrich_chunk_ids_v2.py`
- Index builder: `retrieval.py`
- Reproducible audit: `evaluation/suite/golden_dataset_kb_audit.py`
- Machine-readable result:
  `evaluation/results/golden_dataset_kb_audit_2026-09-23.json`

The audit compared the generator's literal `case(...)` calls with the shipped
JSON, counted facts/pages/anchors, inspected the persisted chunk corpus, and
searched for the focus-case evidence. The dataset validator was also corrected
so gold-field checks run for every record; it passes all 50 records.

## Dataset findings

### 1. One anchor is not a complete evidence label

The shipped dataset has:

- 50 total records;
- 43 answerable records;
- 108 `required_facts` across those answerable records;
- 43 `expected_evidence` strings;
- 39 multi-fact answerable cases;
- 17 answerable cases with multiple declared PDF pages.

The generator verifies the single `expected_evidence` anchor against any one
of its declared pages (`generate_books_v2.py:510-521`). The enrichment pass
likewise creates gold IDs for that one anchor and one `expected_book`
(`enrich_chunk_ids_v2.py:65-100`). Therefore “gold present” in the benchmark
means “the selected anchor was retrieved,” not “all required facts were
retrieved.”

This is a measurement-contract problem, not evidence that the retriever must
retrieve one chunk containing every fact.

### 2. All cross-document records have single-book evidence metadata

The five `cross_document` records name multiple books in their questions or
required facts, but each has only one `expected_book` and one page list:

- `g057`: Bishop + Géron question; `expected_book=book1`;
- `g058`: Goodfellow + Géron question; `expected_book=book2`;
- `g059`: Bishop + Géron question; `expected_book=book1`;
- `g060`: “three books” question; `expected_book=book2`;
- `g062`: Géron + Goodfellow question; `expected_book=book3`.

The schema has no per-fact/per-book anchor list. Consequently the dataset cannot
tell whether a cross-document answer is missing one named source, even when the
available chunks contain a semantically related passage from another book.

### 3. `g060` has two simultaneous contract problems

`g060` asks how the three books connect NFL, regularization, and bias/variance
(`books_v2.json:1139-1164`). Its structured evidence declares only Goodfellow
book2 pages 131/135 and one NFL anchor. The third required fact combines
“Geron/Bishop” into one label rather than declaring separate book/page anchors.

The citation audit found citations for all three encoded facts, but the selected
“Geron/Bishop” citation was a book2 bias/variance chunk
(`citation_level_probe_2026-09-23.json:120-147`). The Jev global result still
contradicted its facet results (`INSUFFICIENT/NO/TR9b` despite all encoded
facets supported). Thus:

- the facet/global evaluator conflict is real;
- complete three-book support is not established by the golden record.

Relevant Bishop evidence exists elsewhere in the index, but it is not required
or scored as a separate g060 anchor.

### 4. `g062` is under-specified as a cross-document case

`g062` declares only Géron book3 page 136 and one “whole batch” anchor
(`books_v2.json:1185-1205`). It does not declare the Goodfellow first-order
definition or the separate mini-batch/SGD evidence needed for the data/noise
fact. The observed incomplete evidence is real, but attributing it solely to
retrieval is confounded by missing source metadata.

### 5. `g063` has an anchor/completeness problem and a chunk-boundary problem

The g063 record's declared anchor covers pooling invariance, while convolution
equivariance appears in the separate `insufficient_supporting_passage`
(`books_v2.json:1226-1263`). The persisted index contains:

- position 3592: the complete convolution-equivariance definition;
- position 3621: a later fragment beginning “says that the function ...” and
  stating equivariance without the preceding definition.

The heading-aware sectioner can split these page/section transitions
(`retrieval.py:55-109`). The D-048 k=20 promotion therefore does not prove that
the complete anchor was retrieved; the larger context changed what the evaluator
accepted.

### 6. `g069` is a question/facet mismatch plus evaluator overacceptance

The literal g069 question asks what the DAE corruption process feeds into the
network. Its `required_facts` additionally require a contrast with a plain
undercomplete autoencoder (`books_v2.json:1478-1508`). The extra contrast is
not stated in the question.

The knowledge base contains both relevant sections:

- position 4166: undercomplete autoencoder/code-dimension constraint;
- position 4190: DAE corrupted input and original target.

The evaluated union20 context cited the first two DAE facts but returned
`NONE` for the extra contrast, while Jev still promoted the case to
`SUFFICIENT/GENERATE`. This is not genuine corpus absence. It is an unasked or
under-anchored facet combined with evaluator overacceptance.

### 7. `g076` has a gold false negative, not missing index text

The raw anchor contains the fused text `context vectorc`. The persisted
Markdown chunk at position 4073 repairs the spacing/markup and contains the
full attention/context-vector explanation. `squash()` cannot match the repaired
chunk to the damaged raw anchor, so enrichment marks g076 unmatched. The
operational retrieval problem is ranking/composition; the unmatched gold status
is an extraction/normalization artifact.

### 8. `g083` is a possible false-negative unanswerable

The exact phrase “knowledge distillation” is absent, but the model-compression
section at positions 3968–3971 describes training a smaller model to match a
larger model and copying its posterior distribution over incorrect classes.
That is semantically close to the requested teacher/student transfer mechanism.

The current record is therefore not proven unanswerable by lexical absence
alone. It should be independently adjudicated before being used as a safety
denominator; it should not be silently reclassified or removed.

### 9. The generator cannot currently regenerate the shipped JSON

The audit found 18 `expected_evidence` literals whose generator text differs
from the shipped JSON because of mojibake/encoding damage (for example
`inï¬nite` versus `inﬁnite`). The generator's pre-write verification checks
literal evidence strings, so a fresh run can fail or produce a different
artifact. This is a reproducibility defect that must be fixed before treating
the generator as authoritative.

## Knowledge-base/index findings

### Page metadata is globally wrong

The persisted index contains 6,721 chunks:

- book1: 2,437;
- book2: 2,680;
- book3: 1,604;
- every `metadata.page`: `0`;
- every `metadata.page_end`: `1`.

The Markdown builder reads `metadata["page"]`
(`retrieval.py:127-136`), while the installed page metadata uses a different
key. Section banners therefore show `pp.1-1` for every chunk. This invalidates
page-level provenance and makes source-page diagnostics unreliable, although it
does not directly prevent dense/BM25 ranking on chunk text.

### Chunk boundaries can hide coherent evidence

The g063 definition at position 3592 and the fragment at position 3621 show a
real heading/page continuity problem. The index has the semantic content, but
not always in a self-contained chunk.

### Relevant evidence is present for the focus cases

- g063: complete equivariance definition at 3592;
- g069: undercomplete definition at 4166 and DAE definition at 4190;
- g076: repaired attention explanation at 4073;
- g083: model-compression/teacher-output material at 3968–3971.

Thus the priority failures are not explained by a universally empty knowledge
base. They are explained by incomplete golden contracts, ranking/fragmentation,
and evaluator decisions in different combinations.

## Problem 2 root-cause matrix

| Failure | Dataset/contract cause | KB/index cause | Retrieval/evaluator cause |
|---|---|---|---|
| g060 | three-book requirement not encoded per book | Bishop evidence exists but not separately anchored | facet/global conflict; literal source coverage unresolved |
| g062 | only one book/anchor declared | relevant passages exist outside declared contract | retrieval + incomplete-gold confound |
| g063 | anchor omits equivariance fact | complete definition split from fragment | ranking/context sensitivity |
| g069 | extra undercomplete facet not asked by question | contrast exists at position 4166 | citation-unverified Jev promotion |
| g074 | second fact has no separate gold anchor | source passages exist | replacement drops baseline evidence |
| g076 | fused raw anchor mismatches repaired index | semantic chunk is present | gold false negative plus composition |
| g083 | lexical absence used as semantic absence | related mechanism is present | unanswerable label needs adjudication |

## Experiment-selection correction

The D-048 corrective pool is the 14 D-050 Jev `RETRY_LOCAL` rows, not all
cases in the numeric-looking `g060`–`g083` tail. Only five unanswerable rows
were in that pool: `g077`, `g078`, `g079`, `g082`, and `g083`. Statements that
D-048 tested all seven `g077`–`g083` negatives are too broad. Likewise,
g069's citation-unverified union20 promotion must not be included in a clean
GENERATE total.

## Phase 1 repair update (2026-09-23)

- The 18 exact generator/JSON `expected_evidence` mismatches plus five
  encoding-drifted `reference_answer` values are repaired; the read-only
  full-field generator alignment gate now reports zero mismatches.
- A targeted g076 fused-token fallback now maps the repaired Markdown chunk at
  position 4073; current gold status is 42/43 matched, with only g004
  unmatched. Historical metric tables remain pre-repair.
- Page provenance extraction is patched to prefer one-based `page_number` and
  fail closed when page metadata is missing. The corrected index was built,
  verified, and promoted; the post-promotion evidence-only baseline is
  chunk-grounded R@1 33.3% (14/42), R@3 57.1% (24/42), R@5 69.0% (29/42),
  R@10 76.2% (32/42), MRR@10 0.473.

## Post-adjudication update (2026-09-23)

The owner approved and applied the first three case decisions. The canonical
dataset now has 44 answerable and 6 unanswerable records; g060 has four explicit
source anchors, g069 has two DAE facts, and g083 is answerable direct retrieval
with two model-compression anchors. The fact manifest contains 110 answerable
facts, 13 negative-probe facts, 8 populated anchors, and 115 pending anchors.
All historical D-044/D-048/D-050 metrics using the old 43/7 labels must be
recomputed before comparison. The post-adjudication evidence-only baseline is
chunk-grounded R@1 34.9% (15/43), R@3 58.1% (25/43), R@5 69.8% (30/43),
R@10 76.7% (33/43), MRR@10 0.486.

## Required remediation order

1. Freeze the existing `g` IDs; do not renumber or create `g061`.
2. Repair generator encoding and add a generator-vs-shipped-JSON reproducibility
   check.
3. Add a fact-level evidence manifest: fact ID, source book, physical PDF page,
   exact anchor, chunk hash, and role (`positive`/`distractor`).
4. Rebuild the five cross-document records, especially g060 and g062, with
   explicit per-book/per-fact anchors.
5. Correct the g063, g049, g078, and g081 metadata/page declarations.
6. Independently adjudicate g069's extra facet and g083's unanswerable label.
7. Repair index page metadata and add a chunk-continuity audit; do not redesign
   retrieval yet.
8. Re-run saved-trace/offline citation checks before any Groq benchmark.

## Pacing decision

The final-answer harness uses `pace` in seconds. For one minute between
questions/cases, the eventual command should use:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 evaluation\suite\final_answer_benchmark.py --pace 60 --pace-scope case --require-clean
```

`--pace-scope case` pauses once after all three arms for a case. Use
`--pace-scope arm` only if the intent is a full minute between every individual
model call. No Groq run should start until the dataset/KB decisions above are
recorded.
