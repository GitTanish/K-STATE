"""Re-measure the 13 dropped-anchor facts at PRODUCTION depth only.

Corrects an error in dropped_anchor_rank_probe.py, which searched k=300 and
reported 5 of 13 as "fixable by raising doc_grade_top_n". That was an artifact.

`_rrf_fusion` assigns credit by POSITION in each list, so the fused ranking
depends on how many candidates were requested. Asking for 300 reshuffles the
input and changes ranks for the same query:

    g060-f02    k=60 -> rank 27    k=300 -> rank 16
    g062-f01    k=60 -> absent     k=300 -> [130, 254, None, 15]

Production retrieves `config.hybrid_candidates` = 60, then caps what reaches the
grader at `doc_grade_top_n` = 12. So k=60 is the only faithful depth; anything
deeper answers a question nobody asked.

This script measures at k=60 and compares against the two thresholds that
actually matter:
  - doc_grade_top_n = 12  (would a wider window reach it?)
  - the fact was dropped because it was NOT in the graded window

A multi-anchor fact is only recoverable if EVERY anchor is reachable; partial
recall (g062-f01 at 3/4) still drops the fact, which inflates the apparent
size of the problem.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"
PROD_K = 60          # config.hybrid_candidates
GRADE_CAP = 12       # config.doc_grade_top_n

TARGETS = [
    "g003-f01", "g003-f02", "g016-f02", "g060-f02", "g062-f01", "g062-f03",
    "g063-f02", "g070-f01", "g073-f03", "g076-f02", "g076-f03",
    "g083-f01", "g083-f02",
]


def main() -> None:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    questions = {c["id"]: c["question"] for c in ds["questions"]}

    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                a["chunk_id"] for a in (g.get("anchors") or []))

    docstore, _ = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict

    rows: dict[str, dict] = {}
    for cid in sorted({t.split("-")[0] for t in TARGETS}):
        docs = hybrid_retriever.hybrid_search(questions[cid], k=PROD_K)
        assert len(docs) == PROD_K, f"{cid}: expected {PROD_K} candidates, got {len(docs)}"
        rank_of = {get_doc_hash(d): i for i, d in enumerate(docs, start=1)}
        for fid in TARGETS:
            if not fid.startswith(cid + "-"):
                continue
            ranks = [rank_of.get(get_doc_hash(by_uuid[u]))
                     for u in gold.get(fid, []) if u in by_uuid]
            present = [r for r in ranks if r is not None]
            n = len(gold.get(fid, []))
            rows[fid] = {
                "case_id": cid,
                "n_anchors": n,
                "per_anchor_rank": ranks,
                "n_anchors_in_top60": len(present),
                "n_anchors_in_graded12": sum(1 for r in present if r <= GRADE_CAP),
                "all_anchors_in_graded12": bool(present) and len(present) == n
                                         and all(r <= GRADE_CAP for r in present),
                "all_anchors_in_wider20": bool(present) and len(present) == n
                                        and all(r <= 20 for r in present),
                "best_rank": min(present) if present else None,
            }

    graded = [f for f, r in rows.items() if r["all_anchors_in_graded12"]]
    wider = [f for f, r in rows.items() if r["all_anchors_in_wider20"]
             and not r["all_anchors_in_graded12"]]
    out_of_window = [f for f, r in rows.items()
                     if r["n_anchors_in_top60"] < r["n_anchors"]]

    print("dropped-anchor facts, measured at PRODUCTION depth k=%d\n" % PROD_K)
    print("%-10s %-6s %6s %8s %8s %8s" % ("fact_id", "case", "anch", "in60", "in12", "in20"))
    print("-" * 62)
    for fid in TARGETS:
        r = rows[fid]
        print("%-10s %-6s %6d %8s %8s %8s" % (
            fid, r["case_id"], r["n_anchors"],
            "%d/%d" % (r["n_anchors_in_top60"], r["n_anchors"]),
            "%d/%d" % (r["n_anchors_in_graded12"], r["n_anchors"]),
            "all" if r["all_anchors_in_wider20"] else "%d" % r["n_anchors_in_top60"]))

    print("\nclassification (a fact is only usable if EVERY anchor is reachable)")
    print("  reachable in graded 12 today        : %d  %s" % (len(graded), sorted(graded)))
    print("  newly reachable at cap 20          : %d  %s" % (len(wider), sorted(wider)))
    print("  anchor(s) missing from top-60      : %d  %s" % (len(out_of_window), sorted(out_of_window)))
    print()
    print("  => raising doc_grade_top_n 12 -> 20 would newly reach %d of 13." % len(wider))
    print("  => %d of 13 are unreachable at ANY cap: the fused ranking, not the"
          % len(out_of_window))
    print("     window, is the binding constraint.")

    (RESULTS / "dropped_anchor_rank_probe_prod_k60_2026-10-03.json").write_text(
        json.dumps({"prod_k": PROD_K, "grade_cap": GRADE_CAP, "facts": rows},
                   indent=2), encoding="utf-8")
    print("\nwrote dropped_anchor_rank_probe_prod_k60_2026-10-03.json")


if __name__ == "__main__":
    sys.exit(main())