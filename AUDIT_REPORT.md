# Audit Report — knowledge base, evaluation, test suite

Date: 2026-09-27
Scope: full re-verification from zero of the three areas named in the request.
Baseline artifacts re-checked against the numbers documented in `EVALUATION.md`
§0.2 and `evaluation/APPROACHES_REPORT.md`.
Result: **2 fixed, 2 open (need a decision), 3 verified clean.**

---

## 1. Fixed in this audit

### 1.1 `answerable_only` was never persisted to the CRAG artifact

**Where:** `evaluation/suite/crag_truthfulness.py:143` computes the column,
line 157 prints it, but the dict written at lines 149–155 omitted it.

**Impact.** `EVALUATION.md` §0.2 publishes a four-row `answerable_only`
column (production 0.6932, shipped 0.5227, harness 0.7045 ×2) and
`APPROACHES_REPORT.md` §4 says "Added an `answerable_only` column". **None of
those values existed in the committed artifact** — they had only ever reached
stdout. The comparability fix that resized the retrieval prize was
unreproducible from the file that documents it.

**Fix.** Added `answerable_only` and `n_answerable_labelled` to the output dict,
regenerated the artifact. The regeneration is **purely additive: 24 insertions,
0 deletions, and not one pre-existing value changed**, which independently
confirms the artifact was reproducible and the fix is safe. Every documented
number now reproduces exactly:

| Arm | truthfulness | answerable_only |
|---|---|---|
| PRODUCTION BASELINE (end-to-end) | 0.6932 | 0.6932 |
| k=10 corrective (SHIPPED) | 0.4600 | 0.5227 |
| k=10 no-refine+enumerate | 0.6200 | 0.7045 |
| k=20 no-refine+enumerate | 0.6200 | 0.7045 |

### 1.2 `test_morph_direct_http` could not fail, and called a live endpoint

**Where:** `tests/test_morph_api.py:53`.

**Four defects in one test:**
- no skip guard — `MORPH_API_KEY` defaulted to `""` and the request was issued
  regardless, so every ordinary suite run hit `api.morphllm.com`;
- `requests.post(...)` had **no `timeout=`**, so it could hang the suite;
- a non-200/402 status just printed and **passed** (lines 82–83);
- any exception was caught and **passed** (lines 84–85).

On a 402 it also triggered a *real paid OpenRouter call* from inside the test
suite. The test reported green while being incapable of detecting a failure.

**Fix.** Skips when the key is absent, and additionally requires
`RUN_LIVE_API_TESTS=1` for any live call; 30 s timeout; unexpected statuses and
the 402 fallback now fail loudly with guidance. Suite result moved from a
vacuous pass to an explicit `SKIPPED [1] MORPH_API_KEY not set`.

---

## 2. Open — needs a decision, not auto-fixed

Both are gold-data/ingestion issues where the obvious one-line fix would
invalidate frozen artifacts. Detail is given so the call can be made
deliberately.

### 2.1 Systematic page off-by-one between `metadata.page` and the provenance header

`retrieval.py:107` stores `"page": p_start - 1`, i.e. **0-based**, while the
provenance header embedded in the chunk text writes `pp.N` **1-based**
(`retrieval.py:132-134` region, `_chunk_markdown_pages`).

Measured across the whole KB:

- **all 6,721 chunks** have `metadata.page` exactly one less than the `pp.N` in
  their own header — 6,721 of 6,721, no exceptions;
- **all 140 gold anchors** carry `page = chunk_start − 1`; 0 of 140 fall inside
  their own chunk's page range.

Which side is wrong was disambiguated against the dataset's independent
`evidence_pages_pdf` field, which agrees with the **header**:

| Case | anchor page | header `pp.` | `evidence_pages_pdf` |
|---|---|---|---|
| g001 | 23 | 24–32 | [24] |
| g002 | 43 | 44–48 | [46] |
| g083 | 462 | 463–464 | [463] |

So the **header is correct and `metadata.page` is off by one low**.

The codebase is already inconsistent about compensating for this:
`retrieval_metrics.py:66,97,121` and `retriever_ablation.py:68,86` correctly add
`+1  # loader pages are 0-based`, while `neighbour_stitch_probe.py:51` and the
anchor `page` field do not.

**A concrete consumer that is silently broken:**
`evaluation/suite/build_fact_anchor_candidates.py:81`

```python
priority = 2 if position in legacy_positions else 1 if doc.metadata.get("page") in evidence_pages else 0
```

This compares 0-based `metadata.page` against the 1-based `evidence_pages_pdf`
set. Controlled test: for the 140 *known-correct* anchored chunks the page rule
fires for only **62/140 = 44%**, consistent with pure coincidence under the
off-by-one. If the conventions matched it would be 140/140.

**Why not auto-fixed.** The one-line fix (`+ 1`) changes anchor candidate
ranking, so anchors would need re-mining, all 140 re-validated, and every
judged artifact re-scored. That invalidates the frozen baseline and costs money.
This is a re-bake decision, not a bug fix.

**Do NOT "fix" `retrieval.py:259`.** `get_doc_hash` folds `metadata.page` into
the chunk-id signature. Changing the page convention changes every chunk id and
would invalidate all 140 anchors and the whole evaluation. That line is
self-consistent and must stay as-is.

### 2.2 Four of 140 `anchor_text` values are paraphrases, not verbatim spans

`fact_recall_decomposed.py:33-38` documents `anchor_text` as "the verbatim
source span the anchor was adjudicated from" and cites **g083** specifically as
the motivating case for needing it. Four anchors violate that contract —
zero common prefix with their own chunk, i.e. not a formatting difference:

| fact_id | stored `anchor_text` |
|---|---|
| g060-f01 | `averaged over all possible data generating distributions every classification algorithm has the same error rat` |
| g060-f04 | `a high bias model is most likely to underfit the training data` |
| g069-f02 | `trained to predict the original uncoruncated data point` |
| g083-f01 | `train the new smaller model to match` |

All four come from the hand-authored `ANCHOR_TEXT` map in
`evaluation/suite/apply_case_adjudications.py:15,53`. The other 136 anchors are
verbatim.

**Impact is contained.** `atomic_fact_judge.py:82,223` keys on `chunk_id` /
`gold_chunk_ids` and never reads `anchor_text`, so the frozen production
baseline (0.5682 / 0.6932) and every CRAG number are unaffected. Only
`fact_recall_decomposed.py:40` consumes it, so this **understates fact R@k for
exactly the four facts the metric was introduced to help**.

**Verified replacement spans** (extracted verbatim from each anchored chunk with
the project's own `promote_fact_anchors.select_anchor_text`, over the chunk body
with the provenance header stripped):

- `g060-f01` → `the entire problem. The **no free lunch theorem** for machine learning (Wolpert, 1996) states that, averaged over all possible data generating distributions, every c…`
- `g060-f04` → `as a high-degree pol‐ ynomial model) is likely to have high variance, and thus to overfit the training data.…`
- `g069-f02` → `The **denoising autoencoder** (DAE) is an autoencoder that receives a corrupted data point as input and is trained to predict the original, uncorrupted data point as…`
- `g083-f01` → `We then train the new, smaller, model to match _f_ ( **_x_** ) on these points.`

Note on `g083-f01`: the automatic selector initially returned a **wrong** window
(it matched a spurious bag-of-words overlap in a sentence about generative
models). The value above was chosen by reading the actual chunk, which is
book2 §12.1.4 *Model Compression*:

> `… simply by applying _f_ to randomly sampled points **_x_** . We then train the new, smaller, model to match _f_ ( **_x_** ) on these points.`

This is why the auto-generated span was not accepted blindly. **Why not
auto-fixed:** it rewrites gold adjudication data and changes the published
fact-R@k numbers, so it needs sign-off.

---

## 3. Verified clean

### 3.1 Knowledge base — internally consistent

| Property | Measured | Expected |
|---|---|---|
| `chunks.pkl` count | 6,721 | 6,721 (matches docs) |
| median / mean chars | 857 / 781 | 857 documented |
| empty content | 0 | 0 |
| duplicate content | 0 | 0 |
| FAISS `ntotal` / dim | 6,721 / 384 | == chunk count |
| BM25 `corpus_size` | 6,721 | == chunk count |
| per-book split | 2,437 / 2,680 / 1,604 | book1/2/3 |

The critical invariant — **FAISS vector *i* aligned to `chunks.pkl[i]`** — was
verified by resolving `index_to_docstore_id[i]` and comparing document text on
50 sampled positions: **0 mismatches**. The `pypdf_legacy` artifacts are a
different backend (5,918 chunks) and are correctly unused by production.

### 3.2 Dataset and manifest

`books_v2.json` 50 cases / **44 answerable + 6 unanswerable**; manifest
`required_facts` **123**, status `complete_fact_adjudication`; **140 anchors**,
matching the documented count exactly. `validate_fact_manifest.py` passes with
zero errors and `complete: true`. All 140 `chunk_id` anchors resolve against the
FAISS docstore (0 unresolved), and every `chunk_position` maps to the correct
text (0 mismatches).

### 3.3 Production config and documented metrics

`production_graph_4omini_2026-09-27.json` config matches the documentation
exactly: `refine_enabled=False`, `final_prompt_style=enumerate`,
`max_refined_chars=16000`, `top_k=4`, 44 cases, 511 s wall clock. All CRAG
figures in §1.1 reproduce.

### 3.4 Test suite

258 tests collected; **256 passed, 2 skipped**, both skips explicit and correct
(`MISTRAL_API_KEY rejected — HTTP 401`, `MORPH_API_KEY not set`). The suite pins
the production defaults that were changed recently, which is good coverage:

- `test_graph_unit.py:457` asserts `final_prompt_style == "enumerate"`
- `test_graph_unit.py:417-433` asserts `refine_enabled` defaults to False
- `test_graph_unit.py:493-495` asserts `DEFAULT_STAGE_MODEL` is
  `aicredits:openai/gpt-4o-mini` **and** that every stage has not drifted
- `test_graph_unit.py:506` asserts all five prompt styles are registered

---

## 4. Minor hygiene (no action taken)

- **~30 MB of byte-identical duplicates.** `chunks_alt.pkl`,
  `bm25_index_alt.pkl` and `faiss_index_alt/` are **MD5-identical** to the
  production artifacts. Unused, but they invite accidental use of the wrong path.
- **`*_pypdf_legacy.*` are stale** (5,918 chunks vs 6,721). Correctly unused, but
  nothing prevents accidental selection because `config.py` is gitignored and
  `ingest_backend` is a local-only setting.
- **1,400 chunks exceed the nominal `chunk_size=1000`** (max 1,129). Expected
  artefact of heading-aware markdown section chunking, not a defect.
- **`tests/test_api_keys.py` is not a test.** It is a `__main__` script
  contributing 0 collected tests; misnamed, and it prints masked key prefixes
  (`key[:8] + "..." + key[-4:]`) to stdout.
- **`test_mistral_api.py` still makes a live HTTP call** whenever the key is
  present, and is now inconsistent with the new `RUN_LIVE_API_TESTS` gate. It
  currently 401s and skips cleanly, so it costs nothing — flagging for
  consistency rather than changing deliberate behaviour.
- **pytest collection takes ~44 s**, indicating heavy import-time work.

---

## 5. Not covered by this audit

- No live end-to-end production run (costs money); §3.3 is an artifact review.
- The RAGAS branch was left untouched and unaudited, per the standing rule that
  it must not affect shared artifacts.
- Test *coverage* was not measured — only correctness of what exists.
- `2.1` and `2.2` were deliberately left unfixed; each needs a re-bake decision
  that would invalidate frozen artifacts.