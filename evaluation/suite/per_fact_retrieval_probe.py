"""Per-fact retrieval diagnostic: is the unreachable evidence findable AT ALL?

Fix 2 (multi-hop query decomposition) only pays off if decomposing the question
into per-fact queries retrieves chunks that the composite query misses. This
tests that directly, offline and free, before building anything.

For each fact that currently fails, run three query strategies against the same
top-60 pool and report gold-anchor recall@12 for each:

  A composite   the dataset question            (what production does today)
  B per-fact    the fact statement alone        (decomposition, upper bound)
  C per-anchor  the anchor's own anchor_text    (does the evidence exist at all?)

Reading the results:
  - if C finds it but A does not, the evidence is present and decomposition (or
    any better ranking of the same pool) will work.
  - if C also fails, the gold chunk is not retrievable by ANY of these queries,
    so query strategy cannot fix it. That points at the corpus/index itself,
    which is what a stronger embedder would address.

All anchors of a fact must land inside the window for the fact to count, since
the multi-anchor facts are exactly where the all-or-nothing penalty bites.

Local only: BM25 on disk, dense via the production local embedder. No API calls.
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
RRF_K = 60

# The facts that fail today, from dropped_anchor_rank_probe_prod_k60.
TARGETS = [
    "g016-f02", "g060-f02", "g062-f01", "g062-f03", "g063-f02",
    "g070-f01", "g073-f03", "g076-f02", "g076-f03",
    "g083-f01", "g083-f02",
    # controls: already retrieving
    "g003-f01", "g010-f01", "g072-f01",
]


def main() -> int:
    import numpy as np
    from graph import embeddings, all_chunks
    from retrieval import get_doc_hash, tokenize_text
    from rank_bm25 import BM25Okapi

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    by_case = {c["id"]: c for c in ds["questions"]}

    gold: dict[str, list[str]] = {}
    anchor_text: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            fid = g["fact_id"]
            gold.setdefault(fid, []).extend(
                [a["chunk_id"] for a in (g.get("anchors") or [])])
            anchor_text.setdefault(fid, []).extend(
                [a.get("anchor_text", "") for a in (g.get("anchors") or [])])

    # fact_id -> statement, from required_facts order (fact_id is <case>-fNN)
    stmt: dict[str, str] = {}
    for c in ds["questions"]:
        for i, s in enumerate(c.get("required_facts") or [], start=1):
            stmt["%s-f%02d" % (c["id"], i)] = s

    docstore, index_to_docstore_id = pickle.loads(
        (ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    hash_to_uuid = {get_doc_hash(d): u for u, d in by_uuid.items()}
    uuid_to_pos = {v: k for k, v in index_to_docstore_id.items()}

    print("building BM25 + embedding corpus (local) ...", flush=True)
    bm25 = BM25Okapi([tokenize_text(d.page_content) for d in all_chunks])
    doc_vecs = np.asarray(
        embeddings.embed_documents([d.page_content for d in all_chunks]),
        dtype=np.float32)

    def topk(query: str, k: int = GRADE_CAP):
        """Shipped fusion, evaluated on the whole corpus then truncated."""
        qv = np.asarray(embeddings.embed_query(query), dtype=np.float32)
        sims = doc_vecs @ qv
        dense_top = list(np.argsort(-sims)[:PROD_K])
        sc_all = bm25.get_scores(tokenize_text(query))
        sp = [(i, float(sc_all[i])) for i in range(len(sc_all)) if sc_all[i] > 0.0]
        sp.sort(key=lambda t: -t[1])
        sparse_top = [i for i, _ in sp[:PROD_K]]
        rrf: dict[int, float] = {}
        for r, p in enumerate(dense_top):
            rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
        for r, p in enumerate(sparse_top):
            rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
        return [p for p, _ in sorted(rrf.items(), key=lambda t: -t[1])[:k]]

    def gold_positions(fid):
        out = []
        for u in gold.get(fid, []):
            if u in by_uuid:
                out.append(uuid_to_pos[u])
        return out

    rows = []
    print()
    for fid in TARGETS:
        cid = fid.split("-")[0]
        q = by_case[cid]["question"]
        want = set(gold_positions(fid))

        def hit(window):
            return bool(want) and want.issubset(set(window))

        win_a = topk(q)
        # B: the fact statement alone
        win_b = topk(stmt.get(fid, q))
        # C: the anchor's own text - does the evidence exist for this wording?
        anchor_q = (anchor_text.get(fid) or [""])[0] or q
        win_c = topk(anchor_q)

        # For C on multi-anchor facts, union the per-anchor windows.
        if len(gold.get(fid, [])) > 1:
            union = []
            for at in anchor_text.get(fid, []):
                for p in topk(at or q):
                    if p not in union:
                        union.append(p)
            win_c = union[:PROD_K]

        a = want.issubset(set(win_a))
        b = want.issubset(set(win_b))
        c = want.issubset(set(win_c))
        rows.append({
            "fact_id": fid, "case_id": cid,
            "n_anchors": len(want),
            "composite": a, "per_fact": b, "per_anchor": c,
            "best_rank_composite": min((i + 1 for i, p in enumerate(win_a) if p in want),
                                        default=None),
            "best_rank_per_fact": min((i + 1 for i, p in enumerate(win_b) if p in want),
                                      default=None),
        })

    fail = [r for r in rows if not r["composite"]]
    ctrl = [r for r in rows if r["composite"]]
    print("=" * 74)
    print("PER-FACT / PER-ANCHOR RETRIEVAL DIAGNOSTIC")
    print("=" * 74)
    print("%-10s %8s %10s %10s %10s %s" % ("fact_id", "anchors", "composite", "per_fact",
                                           "per_anchor", "verdict"))
    print("-" * 74)
    for r in rows:
        v = ("FIXABLE by decomposition" if (r["per_fact"] and not r["composite"])
             else "control" if r["composite"]
             else "NOT findable by any query" if not r["per_anchor"]
             else "findable by anchor text")
        print("%-10s %8d %10s %10s %10s %s"
              % (r["fact_id"], r["n_anchors"],
                 "yes" if r["composite"] else "no",
                 "yes" if r["per_fact"] else "no",
                 "yes" if r["per_anchor"] else "no", v))

    print()
    print("  currently failing            : %d" % len(fail))
    print("  ...fixed by per-fact query  : %d" % sum(1 for r in fail if r["per_fact"]))
    print("  ...NOT findable at all      : %d  %s"
          % (sum(1 for r in fail if not r["per_anchor"]),
             [r["fact_id"] for r in fail if not r["per_anchor"]]))
    print("  controls still passing      : %d/%d"
          % (sum(1 for r in ctrl if r["per_fact"]), len(ctrl)))

    (RESULTS / "per_fact_retrieval_probe_2026-10-03.json").write_text(
        json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print("\nwrote per_fact_retrieval_probe_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())