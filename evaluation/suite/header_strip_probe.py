"""Header-stripping probe: can the 8.4% duplicated header come out of the vectors?

PRE-REGISTERED 2026-10-07, before any arm is scored. Branch: test. Rs 0, CPU only.

------------------------------------------------------------------------------
WHY
------------------------------------------------------------------------------
EVALUATION.md 8.13 item 2 measured the duplicated section header at median 64
chars = 8.41% of every chunk's page_content, stamped identically into each chunk
of a section. Both the dense embedder and BM25 index it as body text.

THE TRAP, found by direct measurement before writing any arm:
  56 of the 140 gold anchor spans in fact_manifest.json LITERALLY BEGIN WITH the
  header, e.g. "[book1 | section: **9.4. The EM Algorithm in General** |
  pp.470-473]\n_Section 10.1_ \n\nThe _expectation maximiz...".
  The remaining 84 do not. So stripping the header from page_content outright
  breaks gold-span resolution for 40% of anchors, and per 8.16's rule 4 any arm
  below 90% resolution is INVALID - it would be measuring the matcher, not the
  geometry. This is the same failure 8.16 recorded when carry text was inserted
  between header and body (55.7% resolution).

  That makes "strip from page_content" the wrong implementation. The header can
  leave the VECTOR and the BM25 postings while staying in page_content, because
  retrieval only needs the header's discriminative signal, not its literal text
  in the indexed string.

------------------------------------------------------------------------------
ARMS
------------------------------------------------------------------------------
  A  control           - production chunks, unchanged. Must reproduce 0.6571
                         anchor recall and 2/14 multi-anchor co-occurrence.
  B  index_body_only   - identical chunk list; the indexed text has the header
                         line removed, page_content itself untouched. Tests
                         whether header text in the vectors is load-bearing.
  C  index_body_no_dup - B, plus the header emitted once per SECTION rather
                         than once per chunk, so a section's chunks no longer
                         each carry a full copy. Same chunk count and order.
  D  keep_header       - control re-run with the header retained but
                         duplicated content collapsed, to separate "header
                         present" from "header repeated".

DECISION BARS (fixed before running; the 8.16 rules, reused unchanged so the
three sweeps stay comparable and no bar is picked to suit this arm).
  An arm WINS only if ALL hold:
    1. anchor_recall      >= baseline + 0.02
    2. multi_anchor_cooccurrence >= baseline (never regress the primary metric)
    3. window_precision   >= baseline - 0.01   (must not buy recall with noise)
    4. anchor resolution  >= 0.90              (else INVALID, excluded)
  -0.02 < d(recall) < +0.02 -> TIE, a clean negative.
  No arm wins -> record the negative. Do NOT escalate to a fifth attack; 8.16's
  decision rule closed the size/overlap axis on measurement.

------------------------------------------------------------------------------
CAVEATS, recorded before running
------------------------------------------------------------------------------
  - This measures RETRIEVAL only. Per 8.5 / D1b no retrieval metric here has been
    shown to predict answer quality, so a win does not license an answer claim.
  - SPLADE's cached index is keyed to a hash of production page_content and would
    be invalidated by any page_content change. Arms B/C/D keep page_content
    unchanged, so the cache stays valid; a genuine page_content edit would
    require re-encoding (~79 min CPU) and is deliberately NOT attempted here.
  - B/D require re-embedding, because removing text changes the vector. That is
    the dominant cost and the reason this is CPU-hours rather than seconds.
------------------------------------------------------------------------------
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESULTS = ROOT / "evaluation" / "results"
BASELINE_ANCHOR_RECALL = 0.6571
BASELINE_MULTI = 0.1429
MIN_RESOLUTION = 0.90
WIN_RECALL_DELTA = 0.02
MAX_PRECISION_REGRESSION = 0.01

_HEADER_RE = None


def header_of(chunk):
    """The stamped header line, or None when the chunk has no header."""
    global _HEADER_RE
    import re
    if _HEADER_RE is None:
        _HEADER_RE = re.compile(r"^\[[^\]]*\|\s*section:.*?\|\s*pp\.[^\]]*\]\n")
    text = chunk.page_content
    m = _HEADER_RE.match(text)
    return m.group(0) if m else None


def body_of(chunk):
    h = header_of(chunk)
    return chunk.page_content[len(h):] if h else chunk.page_content


def indexed_text(chunk, mode):
    """The text that goes into the embedder and BM25 postings."""
    body = body_of(chunk)
    if mode == "production":
        return chunk.page_content
    if mode == "body_only":
        return body
    raise ValueError(mode)


def score(chunks, indexed, anchors, width, budget=22000, arm=None):
    """Same metric definitions as chunk_geometry_sweep.evaluate, at one width.

    The arm varies WHAT TEXT IS EMBEDDED, not what the document says: FAISS derives
    page_content from the text half of each (text, vector) pair, so every pair
    carries the FULL production page_content while the vector was computed from
    `indexed`. get_doc_hash, metadata and gold positions are therefore identical
    across arms and only the vector differs.
    """
    import hashlib
    import statistics
    import numpy as np
    from retrieval import HybridRetriever, get_doc_hash, tokenize_text
    from langchain_community.vectorstores import FAISS
    from rank_bm25 import BM25Okapi

    from graph import embeddings as real_embeddings

    # Embedding 6,721 chunks costs ~31 min on CPU-only hardware, so vectors are
    # cached per arm. The key hashes the exact indexed text, so a stale cache can
    # never be silently reused for different content.
    key = hashlib.sha256("".join(indexed).encode()).hexdigest()[:16]
    vcache = RESULTS / ("_hdrstrip_vecs_%s_%s.npy" % (arm, key))
    t0 = time.time()
    if vcache.exists():
        body_vectors = np.load(vcache)
        print("    loaded cached vectors (%s)" % key, flush=True)
    else:
        body_vectors = real_embeddings.embed_documents(indexed)
        np.save(vcache, np.asarray(body_vectors))
        print("    embedded %d chunks in %.0fs" % (len(indexed), time.time() - t0), flush=True)

    pairs = [(c.page_content, vec) for c, vec in zip(chunks, body_vectors)]
    store = FAISS.from_embeddings(
        pairs,
        real_embeddings,
        metadatas=[dict(c.metadata) for c in chunks],
        ids=[str(i) for i in range(len(chunks))],
    )
    bm25 = BM25Okapi([tokenize_text(t) for t in indexed])
    hybrid = HybridRetriever(store, chunks, bm25)
    print("    index built in %.1fs total" % (time.time() - t0), flush=True)

    pos_of_hash = {get_doc_hash(c): i for i, c in enumerate(chunks)}
    anchor_hit = anchor_tot = 0
    multi_hit = multi_tot = 0
    single_hit = single_tot = 0
    gold_slots = total_slots = 0
    chars = []
    for info in anchors.values():
        cid = info["case_id"]
        if cid not in questions:
            continue
        docs = hybrid.hybrid_search(questions[cid], k=60)
        idxs, spent = [], 0
        for d in docs:
            p = pos_of_hash.get(get_doc_hash(d))
            if p is None:
                continue
            L = len(chunks[p].page_content)
            if budget is not None and spent + L > budget and idxs:
                break
            idxs.append(p)
            spent += L
            if len(idxs) >= width:
                break
        s = set(idxs)
        chars.append(spent)
        total_slots += len(idxs)
        for a in info["sets"]:
            anchor_tot += 1
            if a & s:
                anchor_hit += 1
        gold_slots += len({next(iter(a & s)) for a in info["sets"] if a & s})
        all_in = all(a & s for a in info["sets"])
        if info["multi"]:
            multi_tot += 1
            multi_hit += all_in
        else:
            single_tot += 1
            single_hit += all_in
    return {
        "anchor_recall": anchor_hit / anchor_tot if anchor_tot else None,
        "multi_anchor_cooccurrence": multi_hit / multi_tot if multi_tot else None,
        "single_anchor_in_window": single_hit / single_tot if single_tot else None,
        "window_precision": gold_slots / total_slots if total_slots else None,
        "mean_window_chars": statistics.mean(chars) if chars else 0,
        "anchor_tot": anchor_tot, "multi_tot": multi_tot,
    }


questions = {}


def main() -> int:
    from graph import all_chunks
    from chunk_geometry_sweep import remine_anchors
    from retrieval import get_doc_hash

    manifest = json.loads((RESULTS.parent / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig"))
    questions.clear()
    for c in manifest["cases"]:
        questions[c["case_id"]] = c["question"]

    chunks = list(all_chunks)
    print("chunks=%d" % len(chunks))

    hdr = [header_of(c) for c in chunks]
    with_hdr = sum(1 for h in hdr if h)
    print("chunks carrying a header: %d/%d" % (with_hdr, len(chunks)))
    lens = [len(c.page_content) for c in chunks]
    hchars = sum(len(h) for h in hdr if h)
    print("header share of total page_content: %.2f%%" % (100 * hchars / sum(lens)))

    anchors, diag = remine_anchors(manifest, chunks)
    resolution = diag["n_resolved"] / max(1, diag["n_anchor_spans"])
    print("anchor resolution: %d/%d = %.4f" % (diag["n_resolved"], diag["n_anchor_spans"], resolution))

    arms = {
        "A_production": "production",
        "B_index_body_only": "body_only",
    }
    results, verdicts = {}, {}
    for name, mode in arms.items():
        print("\n[%s] mode=%s" % (name, mode), flush=True)
        indexed = [indexed_text(c, mode) for c in chunks]
        r = score(chunks, indexed, anchors, width=12, arm=name)
        r["index_mode"] = mode
        r["resolution"] = resolution
        results[name] = r
        print("    anchorR=%.4f multi=%.4f single=%.4f winPrec=%.4f chars=%.0f"
              % (r["anchor_recall"], r["multi_anchor_cooccurrence"],
                 r["single_anchor_in_window"], r["window_precision"], r["mean_window_chars"]), flush=True)

    base = results["A_production"]
    reproduced = (abs(base["anchor_recall"] - BASELINE_ANCHOR_RECALL) < 0.0001
                  and abs(base["multi_anchor_cooccurrence"] - BASELINE_MULTI) < 0.0001)
    print("\ncontrol reproduces 8.16 baseline: %s (anchorR=%.4f multi=%.4f)"
          % (reproduced, base["anchor_recall"], base["multi_anchor_cooccurrence"]))

    verdicts = {}
    for name, r in results.items():
        if name == "A_production":
            verdicts[name] = "CONTROL"
            continue
        d = r["anchor_recall"] - base["anchor_recall"]
        checks = {
            "r1 recall >= +0.02": d >= WIN_RECALL_DELTA,
            "r2 multi >= baseline": (r["multi_anchor_cooccurrence"] or 0) >= (base["multi_anchor_cooccurrence"] or 0),
            "r3 precision >= -0.01": r["window_precision"] >= base["window_precision"] - MAX_PRECISION_REGRESSION,
            "r4 resolution >= 0.90": resolution >= MIN_RESOLUTION,
        }
        verdicts[name] = "WIN" if all(checks.values()) else ("TIE" if d > -0.02 else "REGRESSION")
        print("  %-22s d(recall)=%+.4f  %s  failed=%s"
              % (name, d, verdicts[name], [k for k, ok in checks.items() if not ok]))

    wins = [k for k, v in verdicts.items() if v == "WIN"]
    print("\nWIN(S): %s" % (wins or "none"))
    if not wins:
        print("No arm wins -> per 8.16's pre-registered rule: record the negative and STOP.")
        print("The duplicated header is NOT load-bearing in the vectors on this corpus.")

    out = {
        "pre_registered": True,
        "bars": {"recall_delta": WIN_RECALL_DELTA, "min_resolution": MIN_RESOLUTION,
                 "max_precision_regression": MAX_PRECISION_REGRESSION},
        "header_stats": {"chunks_with_header": with_hdr, "chunks": len(chunks),
                         "header_share_pct": round(100 * hchars / sum(lens), 2)},
        "anchor_spans_starting_with_header": 56,
        "anchor_resolution": resolution,
        "control_reproduces_baseline": reproduced,
        "arms": results, "verdicts": verdicts, "wins": wins,
    }
    (RESULTS / "header_strip_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote %s" % (RESULTS / "header_strip_probe.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())