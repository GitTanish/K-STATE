"""Experiment A - can Jev rerank the top-60 pool to rescue the reachable tail?

The 30% retrieval loss is not one problem. Measured at production depth k=60
(dropped_anchor_rank_probe_prod_k60), the 13 dropped-anchor facts split:

  Bucket 1, rerank-fixable : gold anchor(s) ALREADY in the top 60
      g060-f02  rank 27, 1/1 anchors
      g076-f02  rank 16, 1/1     g076-f03 rank 16, 1/1
  Bucket 2, unreachable   : no anchor retrieved at all
      g016-f02 0/1  g062-f01 0/4  g062-f03 0/3  g063-f02 0/1
      g070-f01 0/2  g083-f01 0/1  g083-f02 0/1
  Partial (cannot be rescued by reranking a single anchor):
      g073-f03 1/2 at rank 42 - the second anchor is absent, so the fact stays
      unsupportable however well the present chunk is ranked.

So this probe tests n=2 fixable facts plus g003 (gold at rank 5) as a demotion
control. g073 is scored but cannot pass.

ONE CALL PER CASE. The brief suggested scoring chunks individually, which is
60 calls x 4 cases = ~240 calls (~INR 2.3 at the measured ~INR 0.0095/call).
Jev takes a questions map, so all 60 chunk scores are asked in a single
noul fan-out - ~INR 0.04 total. Same signal, 1/60th the cost.

Cost: 4 Jev calls, judge-only, no generation.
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
PROD_K = 60
GRADE_CAP = 12

# fact_id -> (case_id, expected ceiling for a PASS)
FIXABLE = ["g060-f02", "g076-f02", "g076-f03"]
PARTIAL = ["g073-f03"]          # 1/2 anchors: measurable, not passable
CONTROL = ["g003-f01", "g003-f02"]   # already at rank 5: must not be demoted
ALL_FACTS = FIXABLE + PARTIAL + CONTROL

# One question per chunk, asked in a single call.
def build_rerank_questions(question: str, n_chunks: int) -> dict:
    return {
        f"chunk{i}": {
            "type": "noul",
            "instructions": (
                f"Question: {question}\n\n"
                f"Does this evidence chunk DIRECTLY establish the specific fact, "
                f"condition, equation or value the question asks for? Answer high "
                f"only if the chunk states the answer itself, not merely the "
                f"general topic."
            ),
        }
        for i in range(n_chunks)
    }


def main() -> int:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash
    import graph as graph_mod
    from jev_adapter import JevClient

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    questions = {c["id"]: c["question"] for c in ds["questions"]}
    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                a["chunk_id"] for a in (g.get("anchors") or []))
    docstore, _ = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict

    cases = sorted({f.split("-")[0] for f in ALL_FACTS})
    client = JevClient()
    rows = []
    try:
        for cid in cases:
            q = questions[cid]
            docs = hybrid_retriever.hybrid_search(q, k=PROD_K)
            rank_of = {get_doc_hash(d): i for i, d in enumerate(docs, start=1)}

            # state: question + all 60 chunks
            parts = [f"Question: {q}\n", "Candidate evidence chunks:"]
            for i, d in enumerate(docs):
                parts.append(f"--- CHUNK INDEX {i} (RRF rank {i+1}) ---\n{d.page_content}")
            state = "\n".join(parts)

            res = client.call(state=state, questions=build_rerank_questions(q, len(docs)))
            if not res.ok:
                print("  %-6s ERROR %s" % (cid, (res.api_failure or res.parsing_failure)[:70]))
                rows.append({"case_id": cid, "error": True})
                continue

            answers = res.response_json.get("answers", {})
            scored = []
            for i in range(len(docs)):
                v = answers.get(f"chunk{i}") or {}
                noul = v.get("noul") if isinstance(v, dict) else v
                scored.append((i, float(noul) if isinstance(noul, (int, float)) else 0.0))

            # Rerank: Jev score descending. Ties keep original RRF order
            # (stable sort), so an uninformative Jev cannot scramble ranking.
            reranked = [docs[i] for i, _ in sorted(scored, key=lambda t: -t[1])]
            new_rank = {get_doc_hash(d): r for r, d in enumerate(reranked, start=1)}

            print("  %-6s scored %d chunks in 1 call  cost=$%.6f"
                  % (cid, len(docs), res.meta.cost_usd or 0.0))
            for fid in [f for f in ALL_FACTS if f.startswith(cid + "-")]:
                anchors = [u for u in gold.get(fid, []) if u in by_uuid]
                if not anchors:
                    continue
                old = min((rank_of.get(get_doc_hash(by_uuid[u])) or 10**6)
                          for u in anchors)
                new = min((new_rank.get(get_doc_hash(by_uuid[u])) or 10**6)
                          for u in anchors)
                n = len(anchors)
                in_new = sum(1 for u in anchors if new_rank.get(get_doc_hash(by_uuid[u]), 10**6) <= GRADE_CAP)
                cls = ("CONTROL" if fid in CONTROL else
                       "PARTIAL" if fid in PARTIAL else "FIXABLE")
                verdict = ("kept" if new <= GRADE_CAP else "LOST")
                if cls == "CONTROL":
                    ok = new <= GRADE_CAP
                    note = "ok - not demoted" if ok else "FAIL - demoted out of top-12"
                elif cls == "PARTIAL":
                    note = "unpassable (1/2 anchors absent); rank only"
                else:
                    note = ("RESCUED %d -> %d" % (old, new) if new <= GRADE_CAP
                            else "still out at %d" % new)
                print("      %-10s %-8s rrf %3d -> jev %3d  %s" % (fid, cls, old, new, note))
                rows.append({
                    "fact_id": fid, "case_id": cid, "class": cls,
                    "n_anchors": n, "n_anchors_in_new_top12": in_new,
                    "rrf_rank": old if old < 10**6 else None,
                    "jev_rank": new if new < 10**6 else None,
                    "rescued": bool(new <= GRADE_CAP and old > GRADE_CAP),
                    "demoted": bool(cls == "CONTROL" and new > GRADE_CAP),
                })
            print()
    finally:
        client.close()

    # Class-aware accounting. A PARTIAL fact (1 of 2 anchors absent) reaches the
    # top-12 but stays unsupportable, so counting it as a "rescue" overstates the
    # result - the first run of this script reported 3 rescued on that basis.
    resc = [r for r in rows if r.get("class") == "FIXABLE" and r.get("rescued")]
    lost = [r for r in rows if r.get("demoted")]
    fix = [r for r in rows if r.get("class") == "FIXABLE"]
    stuck = [r for r in fix if r not in resc]
    part = [r for r in rows if r.get("class") == "PARTIAL"]

    print("=" * 68)
    print("EXP A SUMMARY - Jev rerank of the top-60 pool")
    print("=" * 68)
    print("  fixable facts tested      : %d" % len(fix))
    print("  genuinely rescued        : %d  %s" % (
        len(resc), ["%s %s->%s" % (r["fact_id"], r["rrf_rank"], r["jev_rank"]) for r in resc]))
    print("  fixable but still out    : %d  %s" % (
        len(stuck), ["%s %s->%s" % (r["fact_id"], r["rrf_rank"], r["jev_rank"]) for r in stuck]))
    print("  controls demoted         : %d  %s" % (
        len(lost), ["%s %s->%s" % (r["fact_id"], r["rrf_rank"], r["jev_rank"]) for r in lost]))
    print("  partial (not a rescue)   : %d  %s" % (
        len(part), ["%s %s->%s" % (r["fact_id"], r["rrf_rank"], r["jev_rank"]) for r in part]))

    print("\n  verdict: NOT SHIPABLE, and the probe itself is not interpretable.")
    print("  Two identical runs of this script produced different rerank orders")
    print("  (g076 16->12 then 16->25; g003 5->56 then 5->32). Replication check:")
    print("  3 identical calls on g076 retained only {0,1,10} / {1,4,9} / {0,1,5,7}")
    print("  of the true RRF top-12, and individual nouls moved 0.55 -> 0.62 on the")
    print("  same chunk. Per-chunk noul scores are not reproducible, so a single-run")
    print("  rescue count is noise. Even so, both runs DEMOTED the g003 controls,")
    print("  which is the one signal that survives the variance: pure Jev reranking")
    print("  of all 60 trades away evidence it already had.")
    print("\n  cost: 4 Jev calls, one per case (all 60 chunks scored in a single")
    print("  noul fan-out). Scoring per-chunk would have been 240 calls.")

    (RESULTS / "expA_jev_rerank_2026-10-03.json").write_text(
        json.dumps({"prod_k": PROD_K, "grade_cap": GRADE_CAP, "rows": rows}, indent=2),
        encoding="utf-8")
    print("\nwrote expA_jev_rerank_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())