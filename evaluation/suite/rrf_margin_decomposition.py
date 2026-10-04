"""Why do semantically-relevant gold chunks lose RRF fusion?

header_bias_probe measured absolute query similarity of 0.61-0.79 for these
anchors - they are CLOSE to their question and still never reach the top 12.
Three fixes have already failed (raise the cap, Jev rerank, strip the header),
all consistent with one cause: the fused ranking, not the chunk text.

This decomposes the RRF margin per gold anchor:
  - dense rank/score for the gold chunk (what the embedder thinks)
  - sparse rank and BM25 score (what lexical matching thinks)
  - the fused rank, and what outranked it

If a gold chunk sits at dense rank <= 12 but fused rank > 12, then the dense leg
alone would have placed it in the window and FUSION demoted it - which isolates
the cause to fusion weighting rather than chunking or the embedder.

DESIGN NOTE (this rewrite fixed a wrong-answer bug): the first version
recomputed ranks inside the fused output pool and keyed the gold lookup by
`uuid_of_pos`, i.e. a chunks.pkl position. Fused/dense/sparse ranks are keyed by
POOL INDEX, so every gold chunk - including controls that demonstrably retrieve -
was reported "absent from the pool". Do not reintroduce that: here every rank map
is keyed by get_doc_hash(doc), a content identity that is valid in all three
spaces, and the production methods are called directly instead of being
reimplemented.

Local only: the FAISS index, chunks.pkl and the production BM25 are on disk. No
API calls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"
TOP_N = 12  # the graded window (doc_grade_top_n)

TARGETS = [
    # gold anchors that lose the window
    "g016-f02", "g060-f02", "g062-f01", "g062-f03", "g063-f02",
    "g070-f01", "g073-f03", "g076-f02", "g076-f03",
    "g083-f01", "g083-f02",
    # controls that DO retrieve, for contrast
    "g003-f01", "g010-f01", "g072-f01",
]


def main() -> int:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    ds = json.loads(
        (ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig")
    )
    questions = {q["id"]: q["question"] for q in ds["questions"]}

    # fact_id -> list of FAISS docstore uuids (chunk_id)
    gold: dict[str, list[str]] = {}
    for q in ds["questions"]:
        for fa in q.get("fact_anchors") or []:
            gold.setdefault(fa["fact_id"], []).extend(
                a["chunk_id"] for a in (fa.get("anchors") or [])
            )

    docstore = hybrid_retriever.vector_store.docstore
    chunks = hybrid_retriever.chunks

    rows: list[dict] = []
    for cid in sorted({f.split("-")[0] for f in TARGETS}):
        q = questions[cid]

        # --- production legs, called directly (no reimplementation) ---
        dense_results = hybrid_retriever.vector_store.similarity_search_with_score(q, k=60)
        bm25_scores = hybrid_retriever.bm25.get_scores(hybrid_retriever._tokenize(q))
        sparse_results = hybrid_retriever._sparse_ranked(bm25_scores, 60)
        fused_docs = hybrid_retriever.hybrid_search(q, k=60)

        # --- all rank maps keyed by content hash: valid in every space ---
        dense_rank = {get_doc_hash(d): r for r, (d, _) in enumerate(dense_results, start=1)}
        dense_score = {get_doc_hash(d): s for d, s in dense_results}
        sparse_rank = {get_doc_hash(chunks[i]): r for r, (i, _) in enumerate(sparse_results, start=1)}
        sparse_score = {get_doc_hash(chunks[i]): s for i, s in sparse_results}
        fused_rank = {get_doc_hash(d): r for r, d in enumerate(fused_docs, start=1)}

        print("  %s   dense=%d sparse=%d fused=%d"
              % (cid, len(dense_results), len(sparse_results), len(fused_docs)))
        print("      %-6s %10s %8s %9s %9s %9s  %s"
              % ("fact", "denseSc", "bm25", "denseRk", "sparseRk", "fusedRk", "verdict"))

        for fid in [f for f in TARGETS if f.startswith(cid + "-")]:
            uuids = gold.get(fid, [])
            for u in uuids:
                doc = docstore.search(u)
                if doc is None:
                    rows.append({"fact_id": fid, "case_id": cid, "resolved": False})
                    continue
                h = get_doc_hash(doc)
                fr = fused_rank.get(h)
                dr = dense_rank.get(h)
                sr = sparse_rank.get(h)
                if fr is None:
                    verdict = "ABSENT from fused-60"
                elif fr <= TOP_N:
                    verdict = "in window"
                elif dr is not None and dr <= TOP_N:
                    verdict = "FUSION DEMOTED (dense was in window)"
                elif dr is None:
                    verdict = "dense miss"
                else:
                    verdict = "both legs miss"
                print("      %-6s %10s %8s %9s %9s %9s  %s"
                      % (fid,
                         "%.4f" % dense_score[h] if h in dense_score else "-",
                         "%.2f" % sparse_score[h] if h in sparse_score else "-",
                         dr if dr else "-", sr if sr else "-",
                         fr if fr else "-", verdict))
                rows.append({
                    "fact_id": fid, "case_id": cid, "resolved": True,
                    "fused_rank": fr,
                    "dense_rank": dr, "sparse_rank": sr,
                    "dense_score": round(float(dense_score[h]), 6) if h in dense_score else None,
                    "bm25": round(float(sparse_score[h]), 3) if h in sparse_score else 0.0,
                    "in_dense_60": h in dense_rank, "in_sparse_60": h in sparse_rank,
                    "verdict": verdict,
                })
        print()

    lost = [r for r in rows if r.get("fused_rank") and r["fused_rank"] > TOP_N]
    demoted = [r for r in lost if r["verdict"].startswith("FUSION DEMOTED")]
    print("=" * 74)
    print("RRF DECOMPOSITION")
    print("=" * 74)
    print("  gold anchors examined              : %d" % len(rows))
    print("  absent from fused-60               : %d"
          % sum(1 for r in rows if r.get("verdict") == "ABSENT from fused-60"))
    print("  fused OUT of top-%d               : %d" % (TOP_N, len(lost)))
    print("  ...of which dense leg was in-window: %d" % len(demoted))
    if lost:
        print("  mean dense rank (lost)             : %.1f"
              % (sum(r["dense_rank"] for r in lost if r["dense_rank"]) /
                 max(1, sum(1 for r in lost if r["dense_rank"]))))
        print("  mean sparse rank (lost)            : %.1f"
              % (sum(r["sparse_rank"] for r in lost if r["sparse_rank"]) /
                 max(1, sum(1 for r in lost if r["sparse_rank"]))))
        print("  zero BM25 (lost)                   : %d of %d"
              % (sum(1 for r in lost if r["bm25"] <= 0), len(lost)))
    print()
    if demoted:
        print("  FUSION IS THE BOTTLENECK for %d anchor(s): the dense leg already" % len(demoted))
        print("  placed them inside top-%d and fusion pushed them out." % TOP_N)
        print("  Next lever is fusion weighting (per-leg weight / rrf_k), not chunking.")
    else:
        print("  Fusion is NOT the bottleneck: no lost anchor had dense rank <= %d." % TOP_N)
        print("  The dense leg also misses them, so the embedder/chunk text is the limit.")

    out = RESULTS / "rrf_margin_decomposition_2026-10-04.json"
    out.write_text(json.dumps({
        "top_n": TOP_N,
        "targets": TARGETS,
        "n_examined": len(rows),
        "n_absent_from_fused60": sum(1 for r in rows if r.get("verdict") == "ABSENT from fused-60"),
        "n_lost": len(lost),
        "n_fusion_demoted": len(demoted),
        "rows": rows,
    }, indent=2), encoding="utf-8")
    print("\nwrote %s" % out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
