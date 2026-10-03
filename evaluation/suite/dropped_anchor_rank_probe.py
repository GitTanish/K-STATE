"""For the 13 dropped-anchor facts: where does the gold chunk actually rank?

Cheap-first. This stage does retrieval only (9 embedding calls), so we learn the
fused rank of every gold chunk before spending anything on grader calls. If the
gold chunks sit at rank 25-200, raising doc_grade_top_n cannot help and the
grader experiment is pointless.

Rank sources disagree across artifacts, so this recomputes from the live hybrid
path rather than trusting a cached probe.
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
TARGETS = [
    "g003-f01", "g003-f02", "g016-f02", "g060-f02", "g062-f01", "g062-f03",
    "g063-f02", "g070-f01", "g073-f03", "g076-f02", "g076-f03",
    "g083-f01", "g083-f02",
]
CASES = sorted({t.split("-")[0] for t in TARGETS})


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

    deep_k = 300
    out: dict[str, dict] = {}
    for cid in CASES:
        docs = hybrid_retriever.hybrid_search(questions[cid], k=deep_k)
        rank_of = {get_doc_hash(d): i for i, d in enumerate(docs, start=1)}
        for fid in TARGETS:
            if not fid.startswith(cid + "-"):
                continue
            ranks = []
            for uid in gold.get(fid, []):
                entry = by_uuid.get(uid)
                if entry is None:
                    continue
                ranks.append(rank_of.get(get_doc_hash(entry)))
            best = min([r for r in ranks if r is not None], default=None)
            out[fid] = {"case_id": cid, "gold_anchor_count": len(gold.get(fid, [])),
                        "per_anchor_rank": ranks, "best_fused_rank": best,
                        "n_anchors_found": sum(1 for r in ranks if r is not None),
                        "searched_to": deep_k}

    buckets = {"<=12 (graded, threshold rejected)": [], "13-20 (fixable by cap)": [],
               "21-60": [], "61-120": [], "121-300": [], ">300 or absent": []}
    for fid, r in out.items():
        rank = r["best_fused_rank"]
        if rank is None:
            buckets[">300 or absent"].append(fid)
        elif rank <= 12:
            buckets["<=12 (graded, threshold rejected)"].append(fid)
        elif rank <= 20:
            buckets["13-20 (fixable by cap)"].append(fid)
        elif rank <= 60:
            buckets["21-60"].append(fid)
        elif rank <= 120:
            buckets["61-120"].append(fid)
        else:
            buckets["121-300"].append(fid)

    print("live fused rank of the gold chunk for each dropped-anchor fact\n")
    print("%-10s %-6s %8s  %s" % ("fact_id", "case", "rank", "in top-60"))
    print("-" * 56)
    for fid in TARGETS:
        r = out.get(fid, {})
        print("%-10s %-6s %8s  %s" % (
            fid, r.get("case_id", "?"),
            r.get("best_fused_rank") if r.get("best_fused_rank") else "ABSENT",
            "%d/%d found" % (r.get("n_anchors_found", 0), r.get("gold_anchor_count", 0))))

    print("\nbuckets")
    for name, fids in buckets.items():
        print("  %-34s %2d  %s" % (name, len(fids), " ".join(sorted(fids))))

    fixable = len(buckets["13-20 (fixable by cap)"])
    print("\nraising doc_grade_top_n 12 -> 20 could reach at most %d of 13 facts." % fixable)
    print("graded but threshold-rejected: %d" % len(buckets["<=12 (graded, threshold rejected)"]))

    (RESULTS / "dropped_anchor_rank_probe_2026-10-03.json").write_text(
        json.dumps({"buckets": buckets, "facts": out}, indent=2), encoding="utf-8")
    print("\nwrote dropped_anchor_rank_probe_2026-10-03.json")


if __name__ == "__main__":
    sys.exit(main())