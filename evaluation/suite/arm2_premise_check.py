"""Arm 2 premise check - can neighbour stitching possibly reach the gold chunks?

INR 0, retrieval only, no generation. Runs before the experiment brief because
the brief's method has two unverified assumptions:

1. The gold chunk is at corpus position p+/-1 from something already retrieved.
   `chunks.pkl` order is by book then page, so adjacency means adjacency in the
   SOURCE DOCUMENT - a real property worth testing rather than assuming.
2. Stitching a +/-1 neighbourhood of the top-6 actually lands gold inside the
   12-slot window, without evicting gold the composite query already found.

If assumption 1 fails, Arm 2 cannot work at any cost and the rest is moot.

Note the gold `chunk_position` values recorded in the dataset are a DIFFERENT
indexing from `chunks.pkl` order (g062-f01 anchors carry chunk_position 807,
5507, 5512, 5518 while the docstore maps them elsewhere). This probe uses the
docstore/chunks.pkl position, which is what retrieval actually ranks over.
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
TARGETS = ["g062", "g063", "g070", "g073", "g083"]
CONTROL = "g003"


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

    def source_of(p):
        return str(chunks[p].metadata.get("source", ""))

    def stitched(seed_positions, window=12):
        out, seen = [], set()
        for p in seed_positions:
            for off in (-1, 0, 1):
                q = p + off
                if not (0 <= q < len(chunks)):
                    continue
                if source_of(q) != source_of(p):
                    continue
                if q in seen:
                    continue
                seen.add(q)
                out.append(q)
                if len(out) >= window:
                    return out
        return out

    rows = []
    print("=" * 78)
    print("ARM 2 PREMISE CHECK - neighbour stitching, INR 0")
    print("=" * 78)
    for cid in TARGETS + [CONTROL]:
        c = next(x for x in ds["questions"] if x["id"] == cid)
        fids = [g["fact_id"] for g in (c.get("fact_anchors") or [])]
        want_positions = [uuid_to_pos[u] for f in fids for u in gold.get(f, [])
                          if u in by_uuid]
        docs = hybrid_retriever.hybrid_search(c["question"], k=60)
        pool_hash = {get_doc_hash(d) for d in docs}
        in_pool = [p for p in want_positions
                   if get_doc_hash(chunks[p]) in pool_hash]

        # composite top-12 baseline
        base12 = {get_doc_hash(d) for d in docs[:12]}
        base_hit = sum(1 for p in want_positions if get_doc_hash(chunks[p]) in base12)

        # stitched window from top-6 seeds
        seed_hash = [get_doc_hash(d) for d in docs[:6]]
        seed_pos = []
        for h in seed_hash:
            for p in range(len(chunks)):
                if get_doc_hash(chunks[p]) == h:
                    seed_pos.append(p)
                    break
        sw = stitched(seed_pos, 12)
        sw_hash = {get_doc_hash(chunks[p]) for p in sw}
        stitch_hit = sum(1 for p in want_positions if get_doc_hash(chunks[p]) in sw_hash)

        # adjacency: is any gold chunk corpus-adjacent to a retrieved hit?
        adjacent = 0
        for p in want_positions:
            for hp in seed_pos:
                if abs(p - hp) <= 1 and source_of(p) == source_of(hp):
                    adjacent += 1
                    break

        rows.append({
            "case_id": cid, "n_gold_anchors": len(want_positions),
            "anchors_in_top60": len(in_pool), "adjacent_to_seed": adjacent,
            "hit_composite_top12": base_hit, "hit_stitched_top12": stitch_hit,
            "n_seeds_resolved": len(seed_pos),
        })
        print("  %-5s anchors=%d in_top60=%d adjacent_to_seed=%d  "
              "composite_top12=%d stitched_top12=%d"
              % (cid, len(want_positions), len(in_pool), adjacent, base_hit, stitch_hit))

    tgt = [r for r in rows if r["case_id"] != CONTROL]
    gained = [r for r in tgt if r["hit_stitched_top12"] > r["hit_composite_top12"]]
    lost = [r for r in tgt if r["hit_stitched_top12"] < r["hit_composite_top12"]]
    any_adj = [r for r in tgt if r["adjacent_to_seed"] > 0]
    print()
    print("  cases with any anchor adjacent to a top-6 hit : %d of %d  %s"
          % (len(any_adj), len(tgt), [r["case_id"] for r in any_adj]))
    print("  cases GAINED by stitching                    : %d  %s"
          % (len(gained), [r["case_id"] for r in gained]))
    print("  cases LOST by stitching                     : %d  %s"
          % (len(lost), [r["case_id"] for r in lost]))
    print()
    if not any_adj:
        print("  VERDICT: PREMISE FAILS. No missing gold chunk is corpus-adjacent")
        print("  to any top-6 hit, so +/-1 stitching cannot reach any of them.")
        print("  Arm 2 cannot work regardless of cost. Do not spend on it.")
    elif gained:
        print("  VERDICT: premise holds and stitching gains %d case(s)." % len(gained))

    (RESULTS / "arm2_premise_check_2026-10-03.json").write_text(
        json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print("\nwrote arm2_premise_check_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())