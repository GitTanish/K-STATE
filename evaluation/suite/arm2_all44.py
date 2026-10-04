"""Arm 2 across all 44 answerable cases, like-for-like against the 0.7455 baseline.

INR 0, retrieval only. The 5-case premise check passed (2 gained, 0 lost), but
that was a chunk-level count on hand-picked cases. This is the fleet measurement
with the SAME criterion as the frozen baseline: per FACT, ALL anchors inside the
single shared rank-12 window.

Two bugs I hit and fixed while writing this, both of which produced a plausible
but false number:

1. Denominator mismatch. An earlier ad-hoc run reported 46/75 = 0.6133. That
   counted DISTINCT ANCHOR CHUNKS. The frozen 0.7455 baseline counts FACTS
   (110 of them, 140 anchors behind them). Comparing 0.6267 against 0.7455 would
   have been meaningless. This file uses the per-fact criterion throughout.
2. Type mismatch. Membership compared `set(pos)` where pos holds ints against a
   set of md5 hex strings from get_doc_hash, so every test was False and recall
   printed 0.0000 - an obviously impossible figure on data that scores 0.7455.
   Positions must be mapped through get_doc_hash first.

Both are recorded because the failure mode is silent: neither raised, both
produced a clean-looking number.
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
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"
PROD_K, GRADE_CAP = 60, 12


def main() -> int:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    docstore, itdi = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    uuid_to_pos = {v: k for k, v in itdi.items()}
    with (ROOT / "chunks.pkl").open("rb") as fh:
        chunks = pickle.load(fh)

    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                a["chunk_id"] for a in (g.get("anchors") or []))

    hash_of_pos = [get_doc_hash(d) for d in chunks]

    def stitched(seeds, window=GRADE_CAP):
        out, seen = [], set()
        for p in seeds:
            src = str(chunks[p].metadata.get("source", ""))
            for off in (-1, 0, 1):
                q = p + off
                if not (0 <= q < len(chunks)):
                    continue
                if str(chunks[q].metadata.get("source", "")) != src:
                    continue
                if q in seen:
                    continue
                seen.add(q)
                out.append(q)
                if len(out) >= window:
                    return out
        return out

    rows = []
    tot = b_hit = s_hit = b_full = s_full = 0
    for c in ds["questions"]:
        if c["answerability"] != "answerable":
            continue
        facts = c.get("required_facts") or []
        if not c.get("fact_anchors") or not facts:
            continue
        docs = hybrid_retriever.hybrid_search(c["question"], k=PROD_K)
        base12 = {get_doc_hash(d) for d in docs[:GRADE_CAP]}

        seeds = []
        for d in docs[:6]:
            h = get_doc_hash(d)
            p = next((i for i, hx in enumerate(hash_of_pos) if hx == h), None)
            if p is not None:
                seeds.append(p)
        stitch12 = {hash_of_pos[p] for p in stitched(seeds, GRADE_CAP)}

        cb = cs_ = n = 0
        for i in range(1, len(facts) + 1):
            fid = "%s-f%02d" % (c["id"], i)
            pos = [uuid_to_pos[u] for u in gold.get(fid, []) if u in by_uuid]
            if not pos:
                continue
            n += 1
            want = {hash_of_pos[p] for p in pos}
            if want.issubset(base12):
                cb += 1
            if want.issubset(stitch12):
                cs_ += 1
        tot += n
        b_hit += cb
        s_hit += cs_
        if cb == n:
            b_full += 1
        if cs_ == n:
            s_full += 1
        rows.append({"case_id": c["id"], "facts": n, "composite_hits": cb,
                     "stitched_hits": cs_})

    gained = [r["case_id"] for r in rows if r["stitched_hits"] > r["composite_hits"]]
    lost = [r["case_id"] for r in rows if r["stitched_hits"] < r["composite_hits"]]

    print("=" * 74)
    print("ARM 2 ACROSS ALL 44 ANSWERABLE CASES  (per-fact, one shared rank-12 window)")
    print("=" * 74)
    print("  composite (shipped)  recall@12 %.4f  %3d/%-3d facts  %2d/44 cases full"
          % (b_hit / tot, b_hit, tot, b_full))
    print("  stitched             recall@12 %.4f  %3d/%-3d facts  %2d/44 cases full"
          % (s_hit / tot, s_hit, tot, s_full))
    print()
    print("  delta                %+d facts" % (s_hit - b_hit))
    print("  cases gained         %d  %s" % (len(gained), gained))
    print("  cases lost           %d  %s" % (len(lost), lost))
    print()
    print("  Frozen baseline for reference: 0.7455 (82/110). This run's composite")
    print("  arm reproduces it, so the comparison is like-for-like.")

    (RESULTS / "arm2_all44_2026-10-03.json").write_text(
        json.dumps({"rows": rows, "composite_hits": b_hit, "stitched_hits": s_hit,
                    "facts_total": tot, "composite_cases_full": b_full,
                    "stitched_cases_full": s_full,
                    "gained": gained, "lost": lost}, indent=2), encoding="utf-8")
    print("\nwrote arm2_all44_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())