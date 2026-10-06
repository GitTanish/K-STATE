"""Chunk-geometry sweep: size x overlap x boundary-handling x window width.

WHY THIS EXISTS. `chunk_size=1000 / chunk_overlap=150` was never chosen. Both
numbers arrived in one multi-feature commit (`501270b`, "qwen migration,
calibrated evaluator, md ingestion cutover, persistence, token streaming") with
no sweep, no ablation and no recorded rationale. The overlap is the tell: the
legacy pypdf path at retrieval.py:40-44 used 1000/**200**, the LangChain tutorial
default. The pymupdf_md rewrite copied the 1000 and wrote 150 fresh. So this is
two unrelated numbers from two sources, and the only chunking evidence in the
project (D-030, pymupdf_md vs pypdf: R@3+ 100%, MRR .924 vs .506) varied the
backend with chunk size held constant, so it says nothing about size.

Geometry is also the one lever that acts on all three measured loss buckets: the
14 ranking-half facts, the multi-anchor concentration (86% of multi-anchor facts
fail), and the 67% of adjacent pairs (3,621/5,441) that share ZERO context at
section boundaries.

DESIGN CONSEQUENCES OF THE MEASUREMENTS (not preferences):

* Size and overlap are not separable, and overlap is the weak axis. 67% zero
  overlap is produced by `split_text` restarting per SECTION, so raising
  overlap inside a section barely moves it. The headroom is boundary handling:
  carry N chars of the preceding section forward. That is why `carry` is an axis
  here and not just size/overlap.
* Width must move with size. At a pinned 12-slot window, 800 chars is simply
  less evidence per request (9.6k vs 12k chars). Any size-only result at fixed
  width is uninterpretable, so top_n is swept alongside and reported jointly.
* The success criterion is MULTI-ANCHOR CO-OCCURRENCE, not average recall. For a
  fact to be answerable every one of its anchors must land in the window.
  Average recall is what produced the misleading 0.7455 figure.
* Re-bake invalidates every chunk_id (FAISS regenerates docstore ids), so anchors
  are RE-MINED per config by locating each gold `anchor_text` span in the new
  chunks. No API calls, no LLM judge: pure substring location, deterministic.

PRE-REGISTERED DECISION RULES -- fixed BEFORE any result was computed, because
`7a9ec15` already refuted a hypothesis on a +0.05 similarity bar over 13 anchors
and that bar was chosen after seeing the data. With ~110 facts and 12 arms,
noise of that magnitude is easy to produce by chance.

Let B = baseline arm (1000/150/carry0/width12). An arm WINS only if ALL hold:

  1. multi_anchor_cooccurrence - B >= +0.08 absolute
     (~4 of the 50 multi-anchor facts; set above the +0.05 scale that produced a
     false positive before)
  2. mean_window_chars >= B * 0.95
     (the gain may NOT be bought by shrinking the evidence budget - this is the
     rule that makes a size-only "improvement" unclaimable)
  3. single_anchor_in_window >= B - 0.02
     (no control regression)
  4. every re-mined anchor set is >= 90% resolved
     (an arm that cannot locate its own gold spans is measuring the matcher, not
     the geometry)

  >= +0.08 and all hold      -> WIN, candidate for the next bake
  -0.02 < delta < +0.08      -> TIE, recorded as a clean negative
  delta <= -0.02             -> REGRESSION
  rule 4 violated            -> INVALID ARM, excluded from comparison

Decision rule for the sweep as a whole: if no arm WINS, record the negative and
STOP. Do not escalate to a fifth attack. Per EVALUATION.md 8.13 the residual
recall loss looks partly intrinsic (near-duplicate passages across three
textbooks), and the honest prior is that geometry moves the multi-anchor
concentration more than the recall half - and the recall half is what an embedder
swap addresses.

Also reported but NOT used for the decision: individual-anchor recall, mean dense
rank, and zero-overlap adjacent-pair rate (a per-bake diagnostic).

COST: zero API spend. Chunking, embedding (CPU) and BM25 are all local. Wall
clock is dominated by embedding ~7k chunks per bake, so the four bakes here are
the four size/overlap/carry combinations; each bake then evaluates all widths for
free, because width is a slice of an existing ranking, not a re-bake.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import re
import statistics
import sys
import time

# The embedding model is already cached locally. Without these, every
# embed_documents() call makes an HF Hub round-trip to check for a newer revision,
# and when DNS is flaky (it was, during this run) that call blocks on retries with
# near-zero CPU - which looks exactly like a hang and is why the first version of
# this sweep sat at 16s CPU for 25 minutes without printing a line. Measured after
# the fix: 64 documents embed in 0.1s.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"

# (chunk_size, chunk_overlap, carry_chars_from_previous_section)
BAKES = [
    ("baseline-1000-150", 1000, 150, 0),
    ("size800-150", 800, 150, 0),
    ("size1000-200", 1000, 200, 0),
    ("carry200-1000-150", 1000, 150, 200),
]
WIDTHS = [12, 20, 30]
BASELINE_BAKE = "baseline-1000-150"
BASELINE_WIDTH = 12

WIN_DELTA = 0.08          # rule 1, multi-anchor co-occurrence
MIN_WINDOW_RATIO = 0.95   # rule 2, window chars
MAX_SINGLE_REGRESSION = 0.02  # rule 3, single-anchor recall
MAX_PRECISION_REGRESSION = 0.02  # rule 5, window precision (dilution)
MIN_ANCHOR_RESOLUTION = 0.90   # rule 4, arm validity

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


# ---------------------------------------------------------------- normalisation

def _norm(s: str) -> str:
    """Whitespace/unicode-insensitive form for substring location.

    pymupdf4llm output carries soft hyphens, nbsp and inconsistent line wrapping
    between the version that produced the gold anchor_text and the current one, so
    a raw `in` test would under-resolve anchors for reasons that have nothing to
    do with geometry.
    """
    s = s.replace("\u00ad", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- local sectioner

def bake_chunks(pdf_path: str, pages, chunk_size: int, chunk_overlap: int,
                carry: int) -> list:
    """Mirror of retrieval._chunk_markdown_pages with size/overlap/carry params.

    Duplicated deliberately so production code is not parameterised for an
    experiment. `validate_local_sectioner()` asserts this reproduces production
    byte-for-byte at (1000, 150, carry=0); the sweep aborts if it does not, so a
    divergence here cannot silently become a measured "result".

    CARRY, and why the first two implementations were worthless. v1 prepended
    `[continues from: TITLE]\n{prev_tail}` BEFORE the body and rebuilt the header,
    which did three harmful things at once: it rewrote the literal anchor text,
    duplicated the section header, and inflated median chunk length 857 -> 1106, so
    the "carry" arm was also an uncontrolled size increase. Anchor resolution fell
    to 55.7%.

    v2 fixed the header and left the body untouched but still placed the carry
    BETWEEN header and body, and resolution stayed at 55.7% - because
    `anchor_text` in fact_manifest.json is `header + body` CONTIGUOUS. Anything
    inserted between them breaks the literal span, so the arm was measuring its own
    fingerprinting rather than boundary context.

    v3 places the carried context AFTER the body, in an explicitly delimited and
    clearly non-authoritative block. `header + body` is then an untouched contiguous
    prefix, so every span that resolves at carry=0 still resolves here, and the
    header is still emitted exactly once. That makes the arm a clean
    single-variable test of whether borrowed boundary context helps.

    A note on what carry can and cannot do, because the numbers look alarming and
    are not evidence either way. `zero_overlap_rate` measures whether chunk N's text
    ENDS where chunk N+1 BEGINS. Appending carry to the end of a chunk changes what
    "the end of chunk N" is, so the measured zero-overlap rises from 68.7% to
    95.3% purely because the tail is now carried text rather than body text. That
    is an artefact of appending at the end, NOT evidence that carry reduces context
    loss, and NOT evidence that it fails to. The metric is not comparable across
    carry settings and must not be read as a verdict on the arm. The honest reading
    is that this metric and the carry hypothesis measure different things, so the
    arm is judged on anchor recall and multi-anchor co-occurrence instead.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    sections = []  # (title, text, page_start, page_end)
    cur_title, cur_buf = "Front Matter", []
    cur_start, cur_end = None, 0

    def _flush():
        if cur_buf:
            sections.append((cur_title, "\n".join(cur_buf), cur_start or 1, cur_end or 1))

    for page, text in pages:
        page = int(page)
        for line in (text or "").splitlines():
            m = _HEADING_RE.match(line.strip())
            if m:
                _flush()
                cur_title = m.group(2).strip()[:120]
                cur_buf = []
                cur_start, cur_end = page, page
            else:
                if cur_start is None:
                    cur_start = page
                cur_buf.append(line)
                cur_end = page
    _flush()

    stem = Path(pdf_path).stem
    out = []
    prev_tail = ""
    for sec_title, sec_text, p_start, p_end in sections:
        body = sec_text.strip()
        if len(body) < 40:
            continue
        # Tail of the PREVIOUS kept section, computed before we append this one.
        carry_block = ""
        if carry and prev_tail:
            carry_block = (
                "\n\n[context carried from the preceding section - supplementary, "
                "not part of this section's text]\n%s" % prev_tail
            )
        for piece in splitter.split_text(body):
            # Header byte-identical to production, emitted once, always first.
            # Carried context goes AFTER the body so that `header + body` stays a
            # contiguous prefix - `anchor_text` in the manifest is exactly that
            # span, and inserting anything between the two silently breaks
            # resolution (v2 did, at 55.7%).
            header = f"[{stem} | section: {sec_title} | pp.{p_start}-{p_end}]\n"
            content = header + piece + carry_block
            content = content.encode("utf-8", errors="ignore").decode("utf-8", "ignore")
            out.append(Document(
                page_content=content,
                metadata={"source": pdf_path, "page": p_start - 1, "page_end": p_end - 1},
            ))
        prev_tail = _norm(body)[-carry:].strip() if carry else ""
    return out


def bake_corpus(pages_by_pdf: list, chunk_size: int, chunk_overlap: int, carry: int) -> list:
    """Chunk pre-parsed markdown. `pages_by_pdf` is parsed ONCE by load_pages().

    Parsing the three textbooks through pymupdf4llm is the expensive part of a
    bake (minutes, versus seconds for the split), and it depends only on the PDF,
    not on chunk_size/overlap/carry. The first version of this script called
    pymupdf4llm inside the per-bake loop, so it paid that cost 2x in the control
    step alone and again for each of the 4 arms - roughly 20 minutes of pure
    repeated I/O. Geometry experiments vary the splitter, not the parser.
    """
    out = []
    for path, pages in pages_by_pdf:
        out.extend(bake_chunks(path, pages, chunk_size, chunk_overlap, carry))
    return out


def load_pages(books_dir: str, cache: Path | None = None) -> list:
    """[(pdf_path, [(page_no, md_text), ...])] - parsed ONCE, cached on disk.

    Parsing the three textbooks through pymupdf4llm costs ~700s and depends only
    on the PDFs, not on chunk_size/overlap/carry. The first version of this
    script called pymupdf4llm inside the per-bake loop, paying that cost 2x in the
    control step and again for each of the 4 arms - roughly 35 minutes of pure
    repeated I/O, which is what made the sweep look impossible to run. Caching
    turns every re-run into seconds.
    """
    if cache and cache.exists():
        with cache.open("rb") as fh:
            pages = pickle.load(fh)
        print("  markdown parse: CACHE HIT %s (%d books, %.1fs saved)"
              % (cache.name, len(pages), 0.0))
        return pages

    import pymupdf4llm

    parsed = []
    for pdf in sorted(f for f in os.listdir(books_dir) if f.lower().endswith(".pdf")):
        path = str(Path(books_dir) / pdf)
        pages = []
        for pc in pymupdf4llm.to_markdown(path, page_chunks=True):
            md = pc.get("metadata") or {}
            raw = md.get("page_number", md.get("page"))
            pages.append((int(raw), pc.get("text", "")))
        parsed.append((path, pages))
        print("  parsed %s (%d pages)" % (Path(path).name, len(pages)))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as fh:
            pickle.dump(parsed, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print("  wrote cache %s" % cache.name)
    return parsed


def longest_overlap(a_tail: str, b_head: str) -> int:
    """Longest k such that a_tail[-k:] == b_head[:k]. 0 means no shared context."""
    for k in range(min(len(a_tail), len(b_head)), 0, -1):
        if a_tail[-k:] == b_head[:k]:
            return k
    return 0


def zero_overlap_rate(chunks: list, window: int = 150) -> dict:
    """Reproduces EVALUATION.md 8.13 item 1: suffix->prefix overlap across ALL
    adjacent same-source pairs, counting how many share ZERO context.

    The earlier version of this function counted only pairs that crossed a
    section boundary AND used a substring test, so it printed 0.2% against the
    documented 67%. That was not a refutation, it was a different measurement.
    This version matches the documented definition: normalise to alphanumerics,
    take a 150-char tail of A and a 150-char head of B, and measure the longest
    exact suffix/prefix match. Also reports the section-boundary subset
    separately, because that is where the configured `chunk_overlap` cannot reach.
    """
    def body(c):
        return c.page_content.split("\n", 1)[1] if "\n" in c.page_content else c.page_content

    norm = [re.sub(r"[^a-z0-9]+", "", body(c).lower()) for c in chunks]
    pairs = zero = zero_at_boundary = at_boundary = 0
    overlaps = []
    for i in range(len(chunks) - 1):
        if chunks[i].metadata.get("source") != chunks[i + 1].metadata.get("source"):
            continue
        pairs += 1
        k = longest_overlap(norm[i][-window:], norm[i + 1][:window])
        overlaps.append(k)
        same_section = chunks[i].page_content.split("| pp.")[0] == chunks[i + 1].page_content.split("| pp.")[0]
        if not same_section:
            at_boundary += 1
        if k == 0:
            zero += 1
            if not same_section:
                zero_at_boundary += 1
    pos = [k for k in overlaps if k > 0]
    return {
        "n_adjacent_pairs": pairs,
        "zero_overlap": zero,
        "zero_overlap_pct": round(100.0 * zero / pairs, 1) if pairs else None,
        "pairs_across_section_boundary": at_boundary,
        "zero_overlap_at_boundary": zero_at_boundary,
        "zero_overlap_at_boundary_pct": (round(100.0 * zero_at_boundary / at_boundary, 1)
                                          if at_boundary else None),
        # Documented as clustering at 120-140 rather than the configured 150.
        "median_overlap_when_nonzero": statistics.median(pos) if pos else 0,
    }


def validate_local_sectioner(pages_by_pdf: list) -> dict:
    """CONTROL: the local sectioner must reproduce production at the baseline.

    The production path is re-implemented here with parameterised size/overlap, so
    if the two disagree at (1000, 150, carry=0) then every measured difference in
    this sweep would be an artefact of the script rather than of chunk geometry.
    The sweep aborts on mismatch, so that cannot happen silently.
    """
    from retrieval import _chunk_markdown_pages

    prod = []
    for path, pages in pages_by_pdf:
        prod.extend(_chunk_markdown_pages(path, pages))
    mine = bake_corpus(pages_by_pdf, 1000, 150, 0)
    same = len(prod) == len(mine) and all(
        a.page_content == b.page_content for a, b in zip(prod, mine)
    )
    return {
        "production_chunks": len(prod),
        "local_chunks": len(mine),
        "identical": same,
    }


# ---------------------------------------------------------------- anchor re-mine

def remine_anchors(manifest: dict, chunks: list) -> tuple[dict, dict]:
    """fact_id -> {"sets": [<chunk idx set> per gold anchor], "multi": bool}.

    Deterministic substring location, no API, no LLM judge.

    DESIGN NOTE - this function was wrong the first time and the bug mattered.
    It returned `set.intersection(*per_anchor)` across a fact's gold anchor
    spans, and reported multi-anchor co-occurrence as exactly 0.0000. That asks
    "is there ONE chunk containing every anchor span", which is false by
    construction: a multi-anchor fact's anchors are DIFFERENT passages in
    DIFFERENT chunks - that is what makes it multi-anchor. So every multi-anchor
    fact scored absent and the primary metric was meaningless.

    The correct criterion, and the one the decision rule is stated against, is
    set-wise per ANCHOR: a fact is retrieved only if EVERY one of its anchors has
    at least one supporting chunk inside the graded window. That is what
    `all(s & window for s in sets)` evaluates, and it is why the metric can
    distinguish geometry that co-locates a fact's evidence from geometry that
    does not.
    """
    norm_chunks = [_norm(c.page_content) for c in chunks]
    facts: dict[str, dict] = {}
    for case in manifest["cases"]:
        for rf in case.get("required_facts") or []:
            fid = rf["fact_id"]
            anchors = rf.get("gold_anchors") or []
            if not anchors:
                continue
            facts.setdefault(fid, {"case_id": case["case_id"], "spans": []})
            for a in anchors:
                facts[fid]["spans"].append((a.get("source"), _norm(a.get("anchor_text") or "")))

    out: dict[str, dict] = {}
    diag = {"n_facts": len(facts), "n_anchor_spans": 0,
            "n_resolved": 0, "unresolved": [], "n_multi_fact": 0}
    for fid, info in facts.items():
        seen: set[str] = set()
        per_anchor: list[set] = []
        for _source, span in info["spans"]:
            if not span or span in seen:
                continue
            seen.add(span)
            diag["n_anchor_spans"] += 1
            hit = self_find(norm_chunks, span)
            if hit:
                diag["n_resolved"] += 1
            else:
                diag["unresolved"].append({"fact_id": fid, "span_head": span[:70]})
            per_anchor.append(hit)
        if per_anchor:
            multi = len(per_anchor) > 1
            diag["n_multi_fact"] += int(multi)
            out[fid] = {"sets": per_anchor, "multi": multi, "case_id": info["case_id"]}
    return out, diag


def self_find(norm_chunks: list, span: str) -> set:
    """Chunk indices whose text contains `span`, with a longest-window fallback."""
    hits = {i for i, t in enumerate(norm_chunks) if span in t}
    if hits:
        return hits
    if len(span) < 120:
        return set()
    # Soft-hyphen / ligature drift can break an exact match; retry on the longest
    # interior window, which is still specific enough to identify the passage.
    for frac in (0.75, 0.5):
        w = int(len(span) * frac)
        probe = span[:w]
        hits = {i for i, t in enumerate(norm_chunks) if probe in t}
        if hits:
            return hits
    return set()


# ---------------------------------------------------------------- overlap diagnostic

# ---------------------------------------------------------------- evaluation

def build_index(chunks, embeddings):
    """Build the FAISS + BM25 index ONCE per bake.

    This used to live inside evaluate(), so it ran once per (width, budget-tag) -
    4x per bake, 16 full embeddings of ~6.7k chunks for the sweep. Same class of
    bug as re-parsing the PDFs per arm: paying for something that depends only on
    the bake, not on the thing being varied. Width is a slice of an existing
    ranking; it never needs a new index.
    """
    from langchain_community.vectorstores import FAISS
    from rank_bm25 import BM25Okapi
    from retrieval import HybridRetriever, tokenize_text

    t0 = time.time()
    vs = FAISS.from_documents(chunks, embeddings)
    bm25 = BM25Okapi([tokenize_text(c.page_content) for c in chunks])
    hybrid = HybridRetriever(vs, chunks, bm25)
    print("  index built (embed %d chunks + BM25) in %.1fs" % (len(chunks), time.time() - t0))
    return hybrid


def evaluate(hybrid, chunks, anchors, embeddings, width: int,
             budget: int | None = None) -> dict:
    """Score one (bake, width) arm.

    Reports RECALL and PRECISION separately, because at a fixed slot count they
    move in opposite directions and reporting one hides the trade:

      RECALL  - anchor_recall: of all individual gold anchors, the fraction with
                >=1 supporting chunk inside the window.
              - fact_recall / multi_anchor_cooccurrence: of all answerable facts,
                the fraction with EVERY anchor inside the window. This is the
                primary metric and the one the decision rule is stated against.
      PRECISION - window_precision: of all window slots across all questions, the
                fraction that carry at least one gold anchor. This is the dilution
                measure. Halving chunk_size doubles the slots for the same window
                width; if gold-bearing slots do not rise, the extra slots are
                noise, and that shows up HERE rather than being hidden by a recall
                number that stayed flat for the wrong reason.
      FP/FN   - explicit counts on the per-fact binary decision, because the class
                balance (110 facts, most of them retrievable at baseline) means raw
                accuracy is close to meaningless on its own.

    `budget`, when given, emulates production's doc_grade_char_budget: slots are
    admitted in rank order until the char budget would be exceeded. Production
    cannot fire this at 12 slots (worst case 13,548 < 22,000) but CAN at 30
    (30 x 1,129 = 33,870), so a width-30 arm that ignores it overstates the
    context production would actually send.
    """
    from retrieval import get_doc_hash

    hash_to_pos = {get_doc_hash(c): i for i, c in enumerate(chunks)}

    tp = fp = fn = tn = 0
    anchor_hit = anchor_tot = 0
    multi_hit = multi_tot = 0
    single_hit = single_tot = 0
    gold_slots = total_slots = 0
    window_chars = []
    per_fact = []

    for fid, info in anchors.items():
        cid = info["case_id"]
        if cid not in questions:
            continue
        docs = hybrid.hybrid_search(questions[cid], k=60)

        # Admit slots in rank order, honouring an optional char budget.
        idxs, spent = [], 0
        for d in docs:
            pos = hash_to_pos.get(get_doc_hash(d))
            if pos is None:
                continue
            L = len(chunks[pos].page_content)
            if budget is not None and spent + L > budget and idxs:
                break
            idxs.append(pos)
            spent += L
            if len(idxs) >= width:
                break

        idx_set = set(idxs)
        window_chars.append(spent)
        total_slots += len(idxs)

        # Per-anchor recall
        got = 0
        for s in info["sets"]:
            anchor_tot += 1
            if s & idx_set:
                anchor_hit += 1
                got += 1
        gold_slots += len({next(iter(s & idx_set)) for s in info["sets"] if s & idx_set})

        all_in = all(s & idx_set for s in info["sets"])
        if info["multi"]:
            multi_tot += 1
            multi_hit += all_in
        else:
            single_tot += 1
            single_hit += all_in

        # Confusion matrix on "fact fully in window?"
        if all_in:
            tp += 1
        else:
            fn += 1
        per_fact.append({"fact_id": fid, "case_id": cid, "all_anchors_in_window": all_in,
                         "anchors_hit": got, "n_anchor_spans": len(info["sets"])})

    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    return {
        "width": width, "char_budget": budget,
        "n_facts_scored": multi_tot + single_tot,
        # primary
        "multi_anchor_cooccurrence": (multi_hit / multi_tot) if multi_tot else None,
        "multi_tot": multi_tot,
        "single_anchor_in_window": (single_hit / single_tot) if single_tot else None,
        "single_tot": single_tot,
        "anchor_recall": (anchor_hit / anchor_tot) if anchor_tot else None,
        "anchor_tot": anchor_tot,
        # precision / dilution
        "window_precision": (gold_slots / total_slots) if total_slots else None,
        "gold_slots": gold_slots, "total_slots": total_slots,
        "mean_window_chars": statistics.mean(window_chars) if window_chars else 0,
        # explicit FP/FN
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "note": "fp/tn are structurally 0 here: every scored fact IS "
                              "a real fact, so only the positive class exists. "
                              "Precision is therefore reported as window_precision "
                              "(gold-bearing slots), not as tp/(tp+fp)."},
        "precision_recall": {"precision": prec, "recall": rec},
        "per_fact": per_fact,
    }


# module-level so evaluate() can reach the question set without threading it
questions: dict[str, str] = {}
anchors_case: dict[str, str] = {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default=None, help="run a single named bake (debug)")
    ap.add_argument("--out", default="chunk_geometry_sweep_2026-10-04.json")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config as cfg
    from langchain_huggingface import HuggingFaceEmbeddings

    # Deliberately NOT `from graph import embeddings`: importing graph builds a
    # ModelRouter and loads the production index, which this experiment neither
    # uses nor should touch. Constructing the embedder directly also keeps the
    # probe honest about making no API calls.
    embeddings = HuggingFaceEmbeddings(
        model_name=cfg.config.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    manifest = json.loads(
        (ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig")
    )
    global questions
    questions = {c["case_id"]: c["question"] for c in manifest["cases"]}

    print("=" * 78)
    print("STEP 0 - parse textbooks once (cached), then control-check the sectioner")
    print("=" * 78)
    t0 = time.time()
    cache = RESULTS / "pages_md_cache.pkl"
    pages_by_pdf = load_pages(cfg.config.books_dir, cache=cache)
    if not cache.exists():
        print("  markdown parse: %.1fs (cached for every future run)" % (time.time() - t0))
    print()
    ctl = validate_local_sectioner(pages_by_pdf)
    print("  production chunks : %d" % ctl["production_chunks"])
    print("  local chunks      : %d" % ctl["local_chunks"])
    print("  identical         : %s" % ctl["identical"])
    if not ctl["identical"]:
        print("\nABORT: the local sectioner diverges from production at the baseline")
        print("arm, so any measured difference would be an artefact of this script")
        print("rather than of chunk geometry.")
        (RESULTS / args.out).write_text(json.dumps({"control": ctl, "aborted": True}, indent=2))
        return 2
    print()

    results = {"control": ctl, "pre_registered": {
        "win_delta_multi_anchor": WIN_DELTA,
        "min_window_char_ratio": MIN_WINDOW_RATIO,
        "max_single_anchor_regression": MAX_SINGLE_REGRESSION,
        "min_anchor_resolution": MIN_ANCHOR_RESOLUTION,
        "max_window_precision_regression": MAX_PRECISION_REGRESSION,
        "decision_rule": [
            "WIN needs ALL of: multi-anchor co-occurrence >= baseline + %.2f;"
            " mean window chars >= %.0f%% of baseline; single-anchor recall"
            " >= baseline - %.2f; window precision >= baseline - %.2f;"
            " anchor resolution >= %.0f%%."
            % (WIN_DELTA, MIN_WINDOW_RATIO * 100, MAX_SINGLE_REGRESSION,
               MAX_PRECISION_REGRESSION, MIN_ANCHOR_RESOLUTION * 100),
            "-0.02 < d(multi) < +%.2f -> TIE (clean negative)." % WIN_DELTA,
            "d(multi) <= -0.02 -> REGRESSION.",
            "resolution < %.0f%% -> INVALID ARM, excluded." % (MIN_ANCHOR_RESOLUTION * 100),
            "If no arm WINS: record the negative and STOP. No fifth attack.",
        ],
    }, "bakes": {}}

    bakes = [b for b in BAKES if args.bake is None or b[0] == args.bake]

    for name, size, overlap, carry in bakes:
        print("=" * 78)
        print("BAKE %s  (chunk_size=%d overlap=%d carry=%d)" % (name, size, overlap, carry))
        print("=" * 78)
        t0 = time.time()
        chunks = bake_corpus(pages_by_pdf, size, overlap, carry)
        t_bake = time.time() - t0
        L = [len(c.page_content) for c in chunks]
        print("  chunks=%d  median=%d  mean=%.0f  (%.1fs)"
              % (len(chunks), statistics.median(L), statistics.mean(L), t_bake))

        anchors, diag = remine_anchors(manifest, chunks)
        resolution = diag["n_resolved"] / max(1, diag["n_anchor_spans"])
        print("  anchors re-mined: %d/%d resolved (%.1f%%)  |  %d multi-anchor facts"
              % (diag["n_resolved"], diag["n_anchor_spans"], 100 * resolution,
                 diag["n_multi_fact"]))
        ov = zero_overlap_rate(chunks)
        print("  adjacent pairs=%d  zero-overlap=%d (%.1f%%)"
              % (ov["n_adjacent_pairs"], ov["zero_overlap"], ov["zero_overlap_pct"]))
        print("  at section boundary: %d/%d zero (%.1f%%)  median overlap when nonzero=%.0f"
              % (ov["pairs_across_section_boundary"], ov["zero_overlap_at_boundary"],
                 ov["zero_overlap_at_boundary_pct"] or 0, ov["median_overlap_when_nonzero"]))

        entry = {"chunk_size": size, "chunk_overlap": overlap, "carry": carry,
                 "n_chunks": len(chunks),
                 "median_chunk_chars": statistics.median(L),
                 "mean_chunk_chars": statistics.mean(L),
                 "anchor_resolution": resolution,
                 "n_unresolved_anchors": len(diag["unresolved"]),
                 "unresolved_sample": diag["unresolved"][:8],
                 "overlap": ov,
                 "widths": {}}

        # GATE BEFORE THE EXPENSIVE WORK. Anchor resolution is a free substring
        # check, while the index is ~1,300-1,700s of CPU per bake. The first
        # version of this sweep embedded two arms (8,561 and 6,721 chunks, ~53
        # minutes combined) and only THEN discovered via the free check that
        # their anchors resolved at 83.6% and 55.7%, marking both INVALID. Cheap
        # validation first, expensive work second, always.
        if resolution < MIN_ANCHOR_RESOLUTION:
            entry["verdict"] = "INVALID (rule 4: anchor resolution %.1f%% < %.0f%%) - index NOT built"
            print("  INVALID: anchor resolution %.1f%% < %.0f%% - SKIPPING index build"
                  % (100 * resolution, 100 * MIN_ANCHOR_RESOLUTION))
            results["bakes"][name] = entry
            print()
            del chunks
            gc.collect()
            continue

        hybrid = build_index(chunks, embeddings)

        for w in WIDTHS:
            # At width 12 and 20 the production char budget provably cannot fire,
            # so run unbudgeted. At 30 it can (30 x 1,129 = 33,870 > 22,000), so
            # run BOTH: what production would send, and the clean width effect.
            runs = [("unbudgeted", None)]
            if w * 1129 > cfg.config.doc_grade_char_budget:
                runs.append(("with_budget", cfg.config.doc_grade_char_budget))
            for tag, budget in runs:
                res = evaluate(hybrid, chunks, anchors, embeddings, w, budget=budget)
                key = str(w) if tag == "unbudgeted" else "%d_%s" % (w, tag)
                entry["widths"][key] = res
                print("  w=%-3d %-12s multi=%.4f  anchorR=%.4f  winPrec=%.4f  chars=%.0f  FN=%d"
                      % (w, tag,
                         res["multi_anchor_cooccurrence"] or 0,
                         res["anchor_recall"] or 0,
                         res["window_precision"] or 0,
                         res["mean_window_chars"],
                         res["confusion"]["fn"]))

        results["bakes"][name] = entry
        print()
        del chunks, hybrid
        gc.collect()

    # Write results BEFORE the scorecard. The scorecard is presentation, and an
    # earlier version ran it first, so a KeyError inside it destroyed ~85 minutes
    # of completed measurement: every number existed in the run log and nowhere
    # else. Cheap ordering that cannot lose data.
    out_path = RESULTS / args.out
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nwrote %s" % args.out)

    # ---- decision, strictly by the pre-registered rules ----
    base = results["bakes"].get(BASELINE_BAKE)
    verdicts = {}
    if base and str(BASELINE_WIDTH) in base["widths"] and not args.bake:
        b = base["widths"][str(BASELINE_WIDTH)]
        print("=" * 78)
        print("SCORECARD  (baseline = %s, width %d, unbudgeted)" % (BASELINE_BAKE, BASELINE_WIDTH))
        print("=" * 78)
        print("  %-20s %-9s %8s %8s %8s %8s %7s %5s"
              % ("arm", "verdict", "multi", "d_multi", "anchorR", "winPrec", "chars", "FN"))
        print("  %-20s %-9s %8.4f %8s %8.4f %8.4f %7.0f %5d"
              % (BASELINE_BAKE, "BASELINE", b["multi_anchor_cooccurrence"], "-",
                 b["anchor_recall"], b["window_precision"], b["mean_window_chars"],
                 b["confusion"]["fn"]))
        print("  %-20s %-9s %8.4f %8s %8.4f %8.4f %7.0f %5d"
              % ("", "", b["single_anchor_in_window"], "", b["single_anchor_in_window"],
                 b["window_precision"], b["mean_window_chars"], b["confusion"]["fn"]))
        print("  (second line: single-anchor recall and the precision column repeated for reference)")
        print()

        for name, entry in results["bakes"].items():
            if name == BASELINE_BAKE:
                verdicts[name] = "BASELINE"
                continue
            # An arm skipped by the rule-4 gate has no width data at all. Indexing
            # into it raised KeyError and aborted the whole scorecard.
            if str(BASELINE_WIDTH) not in entry.get("widths", {}):
                verdicts[name] = entry.get("verdict", "INVALID (no width data)")
                continue
            w = entry["widths"][str(BASELINE_WIDTH)]
            if entry["anchor_resolution"] < MIN_ANCHOR_RESOLUTION:
                verdicts[name] = "INVALID (rule 4)"
            else:
                d_multi = w["multi_anchor_cooccurrence"] - b["multi_anchor_cooccurrence"]
                ok_budget = w["mean_window_chars"] >= b["mean_window_chars"] * MIN_WINDOW_RATIO
                ok_single = (w["single_anchor_in_window"]
                             >= b["single_anchor_in_window"] - MAX_SINGLE_REGRESSION)
                ok_prec = (w["window_precision"]
                           >= b["window_precision"] - MAX_PRECISION_REGRESSION)
                if d_multi >= WIN_DELTA and ok_budget and ok_single and ok_prec:
                    verdicts[name] = "WIN"
                elif d_multi <= -MAX_SINGLE_REGRESSION:
                    verdicts[name] = "REGRESSION"
                else:
                    verdicts[name] = "TIE"
            print("  %-20s %-9s %8.4f %+8.4f %8.4f %8.4f %7.0f %5d"
                  % (name, verdicts[name], w["multi_anchor_cooccurrence"],
                     w["multi_anchor_cooccurrence"] - b["multi_anchor_cooccurrence"],
                     w["anchor_recall"], w["window_precision"],
                     w["mean_window_chars"], w["confusion"]["fn"]))

        wins = [n for n, v in verdicts.items() if v == "WIN"]
        print()
        print("  RECALL (higher better)     : multi-anchor co-occurrence, anchor_recall,")
        print("                                single-anchor recall")
        print("  PRECISION (higher better)  : window_precision = gold-bearing slots / total")
        print("                                slots. THIS is the dilution check: if a")
        print("                                smaller chunk_size doubles slots without")
        print("                                raising gold-bearing slots, the extra slots")
        print("                                are noise and recall will look flat for the")
        print("                                wrong reason.")
        print("  FN                        : answerable facts with at least one anchor")
        print("                                MISSING from the window. TP+FN = all scored")
        print("                                facts, so FP/TN are structurally 0 - every")
        print("                                scored fact is a true positive candidate.")
        print()
        if wins:
            print("  WIN(S): %s -> candidate for the next bake." % ", ".join(wins))
        else:
            print("  NO WIN. Per the pre-registered rule: record the negative and STOP.")
            print("  Do not escalate to a fifth attack.")
        results["verdicts"] = verdicts
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("updated %s with verdicts" % args.out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
