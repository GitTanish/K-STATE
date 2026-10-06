# Audit Report — knowledge base, evaluation, test suite

Date: 2026-09-27
Scope: full re-verification from zero of the knowledge base, the evaluation
artifacts, and the test suite.
Independently cross-verified by a second agent; **three of my original claims
were refuted by that check and are corrected in §2 below.**

Result: **2 fixed, 1 real open defect, 3 verified clean.**

---

## 1. Fixed

### 1.1 `answerable_only` was never persisted to the CRAG artifact

`evaluation/suite/crag_truthfulness.py` computed the column and printed it, but
the dict written to disk omitted it. Every `answerable_only` value published in
`EVALUATION.md` §0.2 and `evaluation/APPROACHES_REPORT.md` §4 — the comparability
fix that resized the retrieval prize — existed **only on stdout** and was
unreproducible from the artifact documenting it.

Fixed and regenerated. The cross-verification strengthened this: stripping the
two added keys from the new artifact reproduces the old file **byte-for-byte**,
and all 12 arms were independently re-derived from `per_case` labels. Every
documented figure reproduces:

| Arm (artifact key) | truthfulness | answerable_only |
|---|---|---|
| `k=10 corrective (SHIPPED)` | 0.4600 | 0.5227 |
| `PRODUCTION BASELINE (end-to-end)` | 0.6932 | 0.6932 |
| `k=10 no-refine+enumerate (NEW)` | 0.6200 | 0.7045 |
| `k=20 no-refine+enumerate` | 0.6200 | 0.7045 |

### 1.2 `test_morph_direct_http` could not fail, and called a live endpoint

Four defects in one test: no skip guard (issued requests with an empty key), no
`timeout=`, non-200/402 statuses merely printed, and a bare `except Exception`
that also passed. Proven empirically with a stubbed transport — HTTP 500, 404,
429, 401 and a raised exception **all passed**, with `Authorization='Bearer '`
sent to a live third-party host. A 402 also triggered a *paid* OpenRouter call
from inside the suite.

Now gated on both the key and `RUN_LIVE_API_TESTS`, 30 s timeout, and failures
are loud. Suite: explicit `SKIPPED`, zero network calls.

---

## 2. Corrections — claims from my first pass that were wrong

Recording these because each would have sent the re-bake decision in a bad
direction.

### 2.1 RETRACTED — "systematic page off-by-one across all 6,721 chunks"

**I was wrong.** `retrieval.py:107` stores `page = p_start - 1` while the header
at line 101 writes `pp.{p_start}`. These are **the same physical page in two
conventions** (0-based vs 1-based), not a defect. `p_start` is the same integer
in both expressions. Supporting: `retrieval.py:56` documents the input as
`[(page_no(1-based), md_text)]`, and `retrieval.py:141-142` validates `pg >= 1`.
Verified: header `pp.A == metadata.page + 1` holds **6,721 / 6,721**.

### 2.2 RETRACTED — "`build_fact_anchor_candidates.py:81` is off-by-one; `+1` fixes it"

**Wrong on both counts**, and my proposed fix would have made things worse.

- `evidence_pages_pdf` is **not** a 1-based PDF index. It is the **printed book
  page number**, which drifts from the PDF index by a per-book front-matter
  offset spanning roughly −124 to +166. This is documented in the codebase at
  `evaluation/suite/retrieval_metrics.py:88-90`: *"Dataset page labels are PRINTED
  book numbers; PDF indices differ by a drifting front-matter offset. Locate each
  evidence snippet's REAL PDF page(s) once, then judge against ground truth
  instead of labels."* The project already deliberately bypasses these labels.
- Measured, my "fix" is **backwards**: current `page in evidence_pages_pdf` scores
  **62/140**; `page + 1` scores **48/140**. No constant shift can reach 140/140.
- My premise that "`evidence_pages_pdf` agrees with the header" was **false** —
  my own report table disproved it: g002 header is `pp.44-48`, `evidence_pages_pdf`
  is `[46]`.
- **The rule is unreachable anyway.** `build_fact_anchor_candidates.py:109` does
  `if fact["adjudication_status"] == "adjudicated": continue`, and all **123/123**
  facts are adjudicated. The script scores zero facts, so I was measuring a 44%
  fire rate on dead code.

The 140 anchor `page` fields are themselves **correct and self-consistent**:
`anchor.page == metadata.page` for **140/140**. They were never a victim.

### 2.3 DOWNGRADED — "4 of 140 anchors are paraphrases"

I called these paraphrases. They are **punctuation-only drift**, verified by
re-testing with punctuation stripped:

| | count |
|---|---|
| verbatim | 136 |
| whitespace-only | 0 |
| **punctuation-only** | **4** |
| semantic paraphrase | **0** |

Examples: `high bias` vs `high-bias`, `new smaller model` vs `new, smaller,
model`. The "verbatim span" contract in `fact_recall_decomposed.py:33-38` is
technically violated, but **retrieval semantics are unaffected** — punctuation
does not meaningfully change BM25 or embedding behaviour. Severity: cosmetic.

### 2.4 CORRECTED — `refine_enabled` default is *not* asserted by tests

I claimed test coverage. It is not asserted. `test_graph_unit.py:424-425`
*sets* the value and restores it; only the `getattr` fallback is tested
(`test_graph_unit.py:472-483`, deleting the attribute and checking
`graph.py:597`). `config.py:52` derives the real default from
`os.getenv("KSTATE_REFINE","0")`, so **shipping `KSTATE_REFINE=1` fails no test**.

Genuinely pinned, with locations: `final_prompt_style == "enumerate"`
(`test_graph_unit.py:457`), `DEFAULT_STAGE_MODEL == "aicredits:openai/gpt-4o-mini"`
(`:493`), no stage drift (`:494-495`), five registered prompt styles (`:506-507`).

---

## 3. Mixed page bases — FIXED 2026-10-04

### Was: two conventions in one metadata dict

`retrieval.py:107` wrote `"page": p_start - 1` (0-based) **and** `"page_end": p_end`
(1-based). The evidence, from the pre-fix `chunks.pkl`:

| Metric | Before | After |
|---|---|---|
| chunks where `page_end == page` (single-page) | **0** | **525** |
| chunks where `page_end - page == 1` | 525 | 0 |
| chunks where `page_end < page` (impossible) | 0 | 0 |
| `pp.2-3` recorded as | page=1, page_end=3 → claims 3 pages | page=1, page_end=2 → 2 pages |

Zero chunks could have `page == page_end`, which is impossible for a single-page
section. **Every chunk overstated its span by exactly one page.** The 525 that
yielded delta exactly 1 were precisely the `pp.A-A` single-page chunks, and the
corrected corpus now yields 525 chunks with `page == page_end` — an independent
confirmation from a count this fix never referenced.

### The validator could not see it

`verify_phase1_index.py` guarded with `page_end <= page`. Because the keys disagreed
by one, that condition was **unsatisfiable for valid data**, so it never fired and
the validator passed a corpus carrying the very defect it was meant to catch. The
guard is now `page_end < page` in a single base, which can fire.

### The test locked it in

`tests/test_retrieval_unit.py` asserted `page == 6` (correct, 0-based) **and**
`page_end == 7` (the defect) in the same test body. Half of that test was pinning the
bug. Now `page_end == 6`, plus a new invariant test that a section printed pp.7-9 is
0-based 6..8 with span 2.

### Cost: none of the predicted cost

This section previously predicted: *"Re-baking would require re-mining anchors and
re-validating all 140."* **That was wrong, and the reason is worth recording.**
`page_end` appears only in chunk metadata — never in `page_content`, never in
`get_doc_hash` (which hashes `source | page | page_content`), and never in an anchor
record (anchors store `page` and `chunk_position`). So the fix is **metadata-only**:

| Artifact | Action | Why |
|---|---|---|
| `chunks.pkl` | rewritten | carries the corrected integer |
| `faiss_index/index.pkl` | docstore metadata patched in place, 6,721/6,721 | the docstore holds metadata **copies**; leaving them stale would make the validator report a mismatch on a correct corpus |
| `faiss_index/index.faiss` | **untouched** | vectors depend only on `page_content`, unchanged |
| `bm25_index.pkl` | **untouched** | tokenises `page_content` only |
| 140 anchors / `books_v2.json` / `fact_manifest.json` | **untouched** | store `page` and `chunk_position`, neither of which moved |

Verified after promotion: chunk count 6,721; `page_content` sequence byte-identical;
`page` unchanged everywhere; production docstore consistent with `chunks.pkl` across
all 6,721 positions with 0 metadata and 0 content mismatches; 284 tests pass;
retrieval unaffected.

Preconditions were *proved before* promotion rather than assumed
(`evaluation/suite/page_base_rebake_check.py`), and backups were written to
`chunks.pkl.pre_pagebase` and `faiss_index/index.pkl.pre_pagebase` since these
artifacts are gitignored.

### The frozen alt corpus

`chunks_alt.pkl` is the D-030 bake-off artifact and is deliberately **not** rebuilt,
so its `page_end` values are still pre-fix. It has 0 single-page sections against
production's 525. `verify_phase1_index.py` now *detects* this condition rather than
reporting 73 out-of-range findings as if they were a code defect, and scopes its page
checks accordingly. `body_geometry_identical` is still `true`, which is the point of
that comparison.

### Inherited contracts, unchanged

`enrich_chunk_ids_v2.py:96` (`doc.metadata["page"] != anchor["page"]`) remains an
implicit 0-based contract with no direct test coverage. `neighbour_stitch_probe.py:51`
and `promote_fact_anchors.py:144` inherit the same convention. Keeping `page`
0-based means none of them needed to change — which is why that option was chosen
over normalising both keys to 1-based.

---
## 4. Verified clean

**Knowledge base.** 6,721 chunks / 6,721 FAISS vectors (d=384) / 6,721 BM25 docs.
0 empty, 0 duplicate `page_content`, median 857 chars (matches docs). The
invariant that matters — **vector *i* ↔ `chunks.pkl[i]`** — was verified across
the **full 6,721 positions with 0 mismatches**. All 140 anchor `chunk_id`s resolve.
`faiss_index_alt/` is byte-identical to production (same SHA-256).

**Dataset/manifest.** 50 cases (44 answerable / 6 unanswerable), 123 facts,
**140 anchors** — all matching documented counts. `validate_fact_manifest.py`
passes with zero errors.

**Production config.** `production_graph_4omini_2026-09-27.json` matches the
documentation exactly: `refine_enabled=False`, `final_prompt_style=enumerate`,
`max_refined_chars=16000`, `top_k=4`, 44 cases.

**Test suite.** 258 collected; **256 passed, 2 skipped**, reasons explicit
(`MISTRAL_API_KEY rejected — HTTP 401`, `MORPH_API_KEY not set`).

---

## 5. Minor hygiene

- **The `_alt` artifacts are NOT redundant — do not delete.** `chunks_alt.pkl`,
  `bm25_index_alt.pkl` and `faiss_index_alt/` are byte-identical to production
  *right now* because the last bake produced the same corpus, which is the
  expected state. `verify_phase1_index.py` exists specifically to validate that
  pair, and `build_alt_index.py`, `build_alt_faiss_from_chunks.py`,
  `run_metrics_alt.py`, `build_fact_manifest.py` and `phase1_manifest.py` all
  read it. `DECISION.md:243` documents them as a deliberate config-flip bake-off
  mechanism. All are untracked, so they cost disk, not repo size.
- **`phase1_backup_2026-09-23/` is NOT a usable rollback.** Measured: `max(page)=0`,
  `max(page_end)=1` for every chunk, and **0 / 6,721** chunks share
  `page_content` with production. It is a degenerate stub generation, not a prior
  bake of this KB. Its matching 6,721 count is coincidence.
- **Nine `.pkl` files, not six.** The `index.pkl` inside each FAISS dir is
  separate from the chunk/BM25 pickles: 3 production, 3 `_alt`, 3
  `pypdf_legacy`. Only the `pypdf_legacy` triple is genuinely different
  (5,918 chunks, built 2026-07-23 from the old `pypdf` backend). Nothing loads
  it, so it is the only deletion candidate (~126 MB), but `config.py` is
  gitignored and `ingest_backend` is a local-only setting, so a local `pypdf`
  switch would silently serve the wrong-backend corpus.
- **`neighbour_stitch_probe.py:51`** uses `metadata.get("page", 0) or 0`, so a
  chunk on physical page 1 is treated as having no page. Affects **1 chunk** —
  negligible, but the probe's own "usable page number" stat is off by that one.
- **`tests/test_api_keys.py` is not a test** — a `__main__` script contributing 0
  tests, and it prints masked key prefixes to stdout.
- **pytest collection is slow** (~22–44 s observed across runs; the figure is
  machine- and load-dependent), indicating heavy import-time work.

### Resolved since first written

- `test_mistral_api.py` and `test_morph_api.py` **deleted**. Both were credential
  probes, not unit tests; neither asserted anything about the system under test.
  The suite is now hermetic: 260 tests, 0 skips, 0 outbound HTTP calls.
- `WORKFLOW_POLICY` env-after-import **fixed** (`policy.py` now re-reads the
  environment per lookup). This was making runtime model overrides silently
  inert while the stage cache replayed one model's result under fresh keys.
- `verify_dataset_pipeline.py` `anchor_count` **fixed**: it reported 840 because
  `len(anchor)` on a dict returns its key count. Now reports 140/140.

---

## 6. Not covered

- No live end-to-end production run (costs money); §4 is artifact review.
- Test *coverage* not measured — only correctness of what exists.
- The RAGAS branch was left untouched and unaudited, per the standing rule that
  it must not affect shared artifacts.
- The §3 re-bake was deliberately not performed; it needs a decision.
- The Jev answerability gate (6/6 probes, §8.12 of `EVALUATION.md`) is measured
  but **not wired** into `evidence_gate.py`.