"""rrf_k sweep - is the fusion mis-scaled, and does lowering it help?

_rrf_fusion hardcodes rrf_k=60 (retrieval.py:305) and each leg supplies exactly
k=60 candidates. Standard RRF guidance is rrf_k~60 for fusing ~1000-item lists,
where it flattens the head. At 60 items it does something else:

    best in ONE list (rank 0)       1/61  = 0.016393
    worst in BOTH     (rank 59 + 59) 2/120 = 0.016667

Agreement beats relevance by 0.000273. List membership is a categorical trump,
so the fusion behaves as a "found by both retrievers" vote with weak rank
tie-breaking rather than a rank fusion.

This sweeps rrf_k offline against gold anchor recall on the answerable cases,
with dense-only and sparse-only arms as controls, so the question "is RRF
earning its keep, and is it mis-scaled?" gets a measured answer.

OFFLINE AND FREE. BM25 scores, dense scores and the FAISS index are all on disk
or local; no API calls and no re-embedding. Dense query scores come from the
production embedder (bge-small-en-v1.5, local).

Metric: gold anchor recall@12 - how many required facts have ALL their anchors
inside the graded window. This is the quantity the rank-12 cap actually
truncates, and the one the k=20/k=30 probes were arguing about.

CAVEAT, stated up front: changing rrf_k alters the graded window for every
case, so the frozen 0.5682 / 0.6932 baseline stops being comparable. This
measures RECALL only. Any coverage claim needs a re-baseline (~INR 4.4).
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
RRF_KS = [5, 10, 20, 40, 60]


def main() -> int:
    import numpy as np
    from graph import embeddings, all_chunks
    from retrieval import get_doc_hash, tokenize_text
    from rank_bm25 import BM25Okapi

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    answerable = [c for c in ds["questions"] if c["answerability"] == "answerable"]

    # fact_id -> list of chunk_uuids
    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                [a["chunk_id"] for a in (g.get("anchors") or [])])

    docstore, index_to_docstore_id = pickle.loads(
        (ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    hash_to_uuid = {get_doc_hash(d): u for u, d in by_uuid.items()}
    uuid_to_pos = {v: k for k, v in index_to_docstore_id.items()}

    print("building local BM25 over all_chunks ...", flush=True)
    bm25 = BM25Okapi([tokenize_text(d.page_content) for d in all_chunks])

    # Pre-compute each candidate's dense and sparse rank ONCE per question, then
    # re-fuse at every rrf_k. rrf_k is the only variable.
    # Dense scores are needed per query, but the DOCUMENT vectors are constant.
    # Embedding all 6,721 chunks once here instead of per case.
    print("embedding corpus once (local bge-small) ...", flush=True)
    doc_vecs = np.asarray(
        embeddings.embed_documents([d.page_content for d in all_chunks]),
        dtype=np.float32)

    per_case = []
    for n, c in enumerate(answerable, 1):
        q = c["question"]
        fids = [g["fact_id"] for g in (c.get("fact_anchors") or [])]
        gold_hashes = []
        for fid in fids:
            hs = []
            for u in gold.get(fid, []):
                if u in by_uuid:
                    hs.append(get_doc_hash(by_uuid[u]))
            gold_hashes.append(hs)
        if not gold_hashes:
            continue

        qv = np.asarray(embeddings.embed_query(q), dtype=np.float32)

        # dense leg: top PROD_K by cosine over the WHOLE corpus, mirroring
        # vector_store.similarity_search_with_score(query, k=PROD_K)
        sims = doc_vecs @ qv
        dense_top = list(np.argsort(-sims)[:PROD_K])

        # sparse leg: BM25 top PROD_K, score>0 filter as shipped
        sc_all = bm25.get_scores(tokenize_text(q))
        sparse_scored = [(i, float(sc_all[i])) for i in range(len(sc_all)) if sc_all[i] > 0.0]
        sparse_scored.sort(key=lambda t: -t[1])
        sparse_top = [i for i, _ in sparse_scored[:PROD_K]]

        # uuid per corpus position, for gold matching
        pos_to_uuid = uuid_to_pos

        per_case.append({
            "case_id": c["id"], "fids": fids, "gold_hashes": gold_hashes,
            "dense_top": dense_top, "sparse_top": sparse_top,
            "n_sparse_nonzero": len(sparse_scored),
            "pos_to_uuid": pos_to_uuid,
        })
        if n % 10 == 0:
            print("  prepared %d/%d cases" % (n, len(answerable)), flush=True)

    def fuse(dense_top, sparse_top, k, window, weight=1.0):
        rrf = {}
        for r, pos in enumerate(dense_top):
            rrf[pos] = rrf.get(pos, 0.0) + 1.0 / (k + r + 1)
        for r, pos in enumerate(sparse_top):
            rrf[pos] = rrf.get(pos, 0.0) + weight / (k + r + 1)
        return [p for p, _ in sorted(rrf.items(), key=lambda t: -t[1])[:window]]

    def score_arm(name, window_fn):
        facts_hit = 0
        facts_total = 0
        cases_full = 0
        for pc in per_case:
            window = set(window_fn(pc))
            all_in = 0
            for hs in pc["gold_hashes"]:
                facts_total += 1
                # gold hashes -> corpus positions
                positions = []
                for h in hs:
                    u = hash_to_uuid.get(h)
                    if u:
                        positions.append(uuid_to_pos[u])
                if positions and all(p in window for p in positions):
                    facts_hit += 1
                    all_in += 1
            if all_in and all_in == len(pc["gold_hashes"]):
                cases_full += 1
        return {
            "arm": name,
            "gold_recall_at_12": round(facts_hit / facts_total, 4) if facts_total else 0.0,
            "facts_hit": facts_hit, "facts_total": facts_total,
            "cases_fully_covered": cases_full, "cases": len(per_case),
            "case_rate": round(cases_full / len(per_case), 4) if per_case else 0.0,
        }

    rows = []
    print("\ncomputing arms ...", flush=True)
    rows.append(score_arm("dense_only", lambda pc: pc["dense_top"][:GRADE_CAP]))
    rows.append(score_arm("sparse_only", lambda pc: pc["sparse_top"][:GRADE_CAP]))
    for k in RRF_KS:
        rows.append(score_arm(
            "rrf_k=%d (shipped)" % k if k == 60 else "rrf_k=%d" % k,
            lambda pc, k=k: fuse(pc["dense_top"], pc["sparse_top"], k, GRADE_CAP)))

    print("\n" + "=" * 78)
    print("RRF_K SWEEP - gold anchor recall@%d, %d answerable cases" % (GRADE_CAP, len(per_case)))
    print("=" * 78)
    print("%-24s %10s %12s %12s" % ("arm", "recall@12", "facts", "cases_full"))
    print("-" * 78)
    for r in rows:
        print("%-24s %10.4f %6d/%-5d %7d/%-4d"
              % (r["arm"], r["gold_recall_at_12"], r["facts_hit"],
                 r["facts_total"], r["cases_fully_covered"], r["cases"]))

    shipped = next(r for r in rows if "shipped" in r["arm"])
    dense = next(r for r in rows if r["arm"] == "dense_only")
    best = max(rows, key=lambda r: r["gold_recall_at_12"])
    print("\n  shipped rrf_k=60 : %.4f" % shipped["gold_recall_at_12"])
    print("  dense-only      : %.4f" % dense["gold_recall_at_12"])
    print("  best arm        : %s at %.4f (%+.4f vs shipped)"
          % (best["arm"], best["gold_recall_at_12"],
             best["gold_recall_at_12"] - shipped["gold_recall_at_12"]))
    print("\n  NOTE: recall only. Changing rrf_k invalidates the frozen 0.5682 /")
    print("  0.6932 baseline; a coverage claim needs a re-baseline (~INR 4.4).")

    (RESULTS / "rrf_k_sweep_2026-10-03.json").write_text(
        json.dumps({"rows": rows, "rrf_ks": RRF_KS,
                    "grade_cap": GRADE_CAP, "prod_k": PROD_K}, indent=2), encoding="utf-8")
    print("\nwrote rrf_k_sweep_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())