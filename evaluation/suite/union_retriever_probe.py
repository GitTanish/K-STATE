"""Union retriever: composite query + per-fact queries, ONE shared rank-12 window.

The per-fact probe showed decomposition recovers 6 of 11 failing facts but
REGRESSES g072-f01 if per-fact replaces the composite query. So the design must
union. And the probe gave each query its own window, which production cannot do:
there is one doc_grade_top_n=12 for the whole request.

This implements the real thing - merge the candidate pools, fuse once, truncate
to 12 - and measures gold-anchor recall@12 on all 44 answerable cases against
the shipped single-query baseline.

Arms:
  composite      the shipped path (1 query, RRF over top-60 per leg)
  union_per_fact composite + one query per required fact, merged pool, fused once
  union_anchor   composite + one query per anchor_text (upper bound on wording)

Facts are derived from the dataset's required_facts here to isolate the
retrieval change. Production derives them at inference (F1, 2.64 per question);
that substitution is a separate, already-measured variable and is NOT part of
this test.

Offline and free: local bge-small embedder + on-disk BM25. No API calls.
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


def main() -> int:
    import numpy as np
    from graph import embeddings, all_chunks
    from retrieval import tokenize_text
    from rank_bm25 import BM25Okapi

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    answerable = [c for c in ds["questions"] if c["answerability"] == "answerable"]

    stmt: dict[str, list[str]] = {}
    anchors_text: dict[str, list[str]] = {}
    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        facts = c.get("required_facts") or []
        for i, s in enumerate(facts, start=1):
            stmt.setdefault(c["id"], []).append(s)
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                [a["chunk_id"] for a in (g.get("anchors") or [])])
            anchors_text.setdefault(g["fact_id"], []).extend(
                [a.get("anchor_text", "") for a in (g.get("anchors") or [])])

    docstore, index_to_docstore_id = pickle.loads(
        (ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    uuid_to_pos = {v: k for k, v in index_to_docstore_id.items()}

    print("building BM25 + corpus embeddings (local) ...", flush=True)
    bm25 = BM25Okapi([tokenize_text(d.page_content) for d in all_chunks])
    doc_vecs = np.asarray(
        embeddings.embed_documents([d.page_content for d in all_chunks]),
        dtype=np.float32)

    def legs(query: str):
        """Return (dense_top, sparse_top) for one query, PROD_K each."""
        qv = np.asarray(embeddings.embed_query(query), dtype=np.float32)
        sims = doc_vecs @ qv
        dense_top = list(np.argsort(-sims)[:PROD_K])
        sc_all = bm25.get_scores(tokenize_text(query))
        sp = [(i, float(sc_all[i])) for i in range(len(sc_all)) if sc_all[i] > 0.0]
        sp.sort(key=lambda t: -t[1])
        sparse_top = [i for i, _ in sp[:PROD_K]]
        return dense_top, sparse_top

    def fuse_grouped(query_legs):
        """Reciprocal-rank fusion across a GROUP of queries.

        A doc gets 1/(k+rank+1) per query-leg it appears in, so agreement across
        sub-queries is rewarded - the same property the shipped single-query RRF
        has. Merging pools before fusing (max score) would discard agreement and
        is not what is being tested.
        """
        rrf: dict[int, float] = {}
        for dense_top, sparse_top in query_legs:
            for r, p in enumerate(dense_top):
                rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
            for r, p in enumerate(sparse_top):
                rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
        return rrf

    per_case = []
    for n, c in enumerate(answerable, 1):
        cid, q = c["id"], c["question"]
        facts = stmt.get(cid, [])
        fids = ["%s-f%02d" % (cid, i) for i in range(1, len(facts) + 1)]
        want = []
        for fid in fids:
            want.append([uuid_to_pos[u] for u in gold.get(fid, []) if u in by_uuid])

        composite_legs = [legs(q)]
        fact_legs = [legs(f) for f in facts if f.strip()]
        anchor_legs = [legs(a) for a in anchors_text.get(cid[0:0] or "", [])]  # placeholder
        ats = []
        for fid in fids:
            ats.extend([a for a in anchors_text.get(fid, []) if a.strip()])
        anchor_legs = [legs(a) for a in ats]

        per_case.append({
            "case_id": cid, "fids": fids, "want": want,
            "composite": composite_legs,
            "with_fact": composite_legs + fact_legs,
            "with_anchor": composite_legs + fact_legs + anchor_legs,
            "n_queries": 1 + len(fact_legs),
        })
        if n % 10 == 0:
            print("  prepared %d/%d" % (n, len(answerable)), flush=True)

    def score(name, key):
        hit = tot = full = 0
        for pc in per_case:
            rrf = fuse_grouped(pc[key])
            window = [p for p, _ in sorted(rrf.items(), key=lambda t: -t[1])[:GRADE_CAP]]
            ws = set(window)
            all_in = 0
            for positions in pc["want"]:
                tot += 1
                if positions and set(positions).issubset(ws):
                    hit += 1
                    all_in += 1
            if pc["want"] and all_in == len(pc["want"]):
                full += 1
        return {"arm": name,
                "gold_recall_at_12": round(hit / tot, 4) if tot else 0.0,
                "facts_hit": hit, "facts_total": tot,
                "cases_full": full, "cases": len(per_case)}

    rows = [
        score("composite (shipped)", "composite"),
        score("union + per-fact", "with_fact"),
        score("union + per-fact + anchor", "with_anchor"),
    ]

    print("\n" + "=" * 78)
    print("UNION RETRIEVER - gold anchor recall@%d, ONE shared window, %d cases"
          % (GRADE_CAP, len(per_case)))
    print("=" * 78)
    print("%-30s %11s %8s %12s" % ("arm", "recall@12", "facts", "cases_full"))
    print("-" * 78)
    for r in rows:
        print("%-30s %11.4f %4d/%-3d %6d/%-4d"
              % (r["arm"], r["gold_recall_at_12"], r["facts_hit"],
                 r["facts_total"], r["cases_full"], r["cases"]))
    base = rows[0]
    uf = rows[1]
    print("\n  shipped composite : %.4f  (%d/%d facts, %d/%d cases)"
          % (base["gold_recall_at_12"], base["facts_hit"], base["facts_total"],
             base["cases_full"], base["cases"]))
    print("  union + per-fact : %.4f  (%d/%d facts, %d/%d cases)  %+.4f"
          % (uf["gold_recall_at_12"], uf["facts_hit"], uf["facts_total"],
             uf["cases_full"], uf["cases"],
             uf["gold_recall_at_12"] - base["gold_recall_at_12"]))
    print("\n  queries per request: composite 1 -> union %.1f mean"
          % (sum(pc["n_queries"] for pc in per_case) / len(per_case)))
    print("  Cost implication: +%.1f embedding + BM25 queries per request."
          % (sum(pc["n_queries"] for pc in per_case) / len(per_case) - 1))
    print("  In production those per-fact queries come from the F1 extractor,")
    print("  which already runs, so this is a routing change rather than a new")
    print("  LLM stage - but the derived facts are paraphrases, not gold")
    print("  statements, so the gain measured here is an upper bound.")

    (RESULTS / "union_retriever_2026-10-03.json").write_text(
        json.dumps({"rows": rows, "grade_cap": GRADE_CAP, "prod_k": PROD_K,
                    "mean_queries": sum(pc["n_queries"] for pc in per_case) / len(per_case)},
                   indent=2), encoding="utf-8")
    print("\nwrote union_retriever_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())