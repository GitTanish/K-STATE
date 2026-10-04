"""Root-cause analysis: why did 28 of 110 gold facts miss the graded window?

Five retrieval interventions have now failed (cap raise, Jev rerank, header
stripping, rrf_k lowering, F1 decomposition). This measures the STRUCTURE of
the remaining loss instead of trying another intervention.

Central question: are missing anchors absent from the corpus entirely (a recall
problem an embedder swap would fix), or present but out-ranked (a competition
problem no embedder swap fixes)?

It also audits the label "generator-fixable". That verdict used
`anchor_in_context`, which is ANY-anchor-present. But recall@12 requires
ALL-anchors-present. If many facts have only PARTIAL evidence in context, they
were never generator failures - they were retrieval failures wearing a lenient
label, and the 0.5682 -> 0.7955 generator ceiling is overstated.

Local only: on-disk BM25, local bge-small. No API calls.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"
PROD_K, GRADE_CAP, RRF_K = 60, 12, 60
HDR = re.compile(r"^\[(book\d+) \| section: (.*?) \| pp\.(\d+)(?:-(\d+))?\]")


def main() -> int:
    import numpy as np
    from graph import embeddings, all_chunks
    from retrieval import tokenize_text
    from rank_bm25 import BM25Okapi

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    answerable = [c for c in ds["questions"] if c["answerability"] == "answerable"]

    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                [a["chunk_id"] for a in (g.get("anchors") or [])])

    docstore, itdi = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    uuid_to_pos = {v: k for k, v in itdi.items()}

    section_of = {}
    section_size = Counter()
    for u, d in by_uuid.items():
        m = HDR.match(d.page_content)
        key = (m.group(1), m.group(2).strip()) if m else ("?", "?")
        section_of[u] = key
        section_size[key] += 1

    print("building BM25 + corpus embeddings (local) ...", flush=True)
    bm25 = BM25Okapi([tokenize_text(d.page_content) for d in all_chunks])
    doc_vecs = np.asarray(
        embeddings.embed_documents([d.page_content for d in all_chunks]), dtype=np.float32)

    rows = []
    for n, c in enumerate(answerable, 1):
        cid, q = c["id"], c["question"]
        fids = ["%s-f%02d" % (cid, i)
                for i in range(1, len(c.get("required_facts") or []) + 1)]

        qv = np.asarray(embeddings.embed_query(q), dtype=np.float32)
        sims = doc_vecs @ qv
        dense_top = list(np.argsort(-sims)[:PROD_K])
        sc = bm25.get_scores(tokenize_text(q))
        sp = [(i, float(sc[i])) for i in range(len(sc)) if sc[i] > 0.0]
        sp.sort(key=lambda t: -t[1])
        sparse_top = [i for i, _ in sp[:PROD_K]]
        rrf: dict[int, float] = {}
        for r, p in enumerate(dense_top):
            rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
        for r, p in enumerate(sparse_top):
            rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
        ordered = [p for p, _ in sorted(rrf.items(), key=lambda t: -t[1])]
        window = ordered[:GRADE_CAP]
        pool = set(ordered[:PROD_K])
        wset = set(window)

        for fid in fids:
            pos = [uuid_to_pos[u] for u in gold.get(fid, []) if u in by_uuid]
            if not pos:
                continue
            in_w = sum(1 for p in pos if p in wset)
            in_p = sum(1 for p in pos if p in pool)
            all_w = in_w == len(pos)
            any_w = in_w > 0
            all_p = in_p == len(pos)
            best = min((i for i, p in enumerate(ordered, 1) if p in pos), default=None)
            # competition: how many pool members outrank the BEST gold anchor
            competitors = 0
            if best:
                bi = pos[[i for i, p in enumerate(ordered) if p == pos[0]][0]] if False else None
            if best:
                bpos = next(p for i, p in enumerate(ordered, 1) if i == best)
                competitors = best - 1
            rows.append({
                "fact_id": fid, "case_id": cid, "n_anchors": len(pos),
                "in_window": in_w, "in_pool": in_p,
                "all_in_window": all_w, "any_in_window": any_w, "all_in_pool": all_p,
                "best_fused_rank": best,
                "competitors_ahead": competitors,
                "max_sim": round(float(max(sims[p] for p in pos)), 4),
                "gold_sim": [round(float(sims[p]), 4) for p in pos],
                "largest_section": max((section_size[section_of[u]] for u in gold.get(fid, []) if u in by_uuid), default=0),
            })
        if n % 10 == 0:
            print("  %d/%d cases" % (n, len(answerable)), flush=True)

    total = len(rows)
    full_w = [r for r in rows if r["all_in_window"]]
    part_w = [r for r in rows if r["any_in_window"] and not r["all_in_window"]]
    none_w = [r for r in rows if not r["any_in_window"]]

    print("\n" + "=" * 76)
    print("ROOT CAUSE: %d gold facts across %d answerable cases" % (total, len(answerable)))
    print("=" * 76)
    print("  ALL anchors in the graded window      : %d  (%.1f%%)  <- recall@12" % (
        len(full_w), 100 * len(full_w) / total))
    print("  PARTIAL evidence in window            : %d  (%.1f%%)" % (
        len(part_w), 100 * len(part_w) / total))
    print("  NO anchor in window                   : %d  (%.1f%%)" % (
        len(none_w), 100 * len(none_w) / total))
    print()
    print("  *** the 'generator-fixable' audit used ANY-anchor-present. ***")
    print("  %d facts look generator-fixable under that rule but are only" % len(part_w))
    print("  PARTIALLY evidenced - they are retrieval misses, not synthesis failures.")

    # competition vs recall
    in_pool_partial = [r for r in part_w if r["all_in_pool"]]
    in_pool_none = [r for r in none_w if r["all_in_pool"]]
    print()
    print("  Of the %d partial facts, %d have ALL anchors somewhere in the top-60 pool"
          % (len(part_w), len(in_pool_partial)))
    print("  Of the %d absent facts,  %d have ALL anchors somewhere in the top-60 pool"
          % (len(none_w), len(in_pool_none)))
    rankable = len(in_pool_partial) + len(in_pool_none)
    print()
    print("  RANKING problem (evidence in pool, out of window) : %d of %d" % (rankable, total - len(full_w)))
    print("  RECALL problem  (evidence absent from pool)     : %d of %d" % (
        len(none_w) - len(in_pool_none), total - len(full_w)))

    # competition margin
    lost = [r for r in rows if not r["all_in_window"] and r["any_in_window"]]
    if lost:
        comp = [r["competitors_ahead"] for r in lost]
        print("\n  for partially-evidenced facts, chunks outranking the best gold anchor:")
        print("    min %d  median %d  max %d  (window is 12)" % (
            min(comp), sorted(comp)[len(comp) // 2], max(comp)))

    # multi-anchor concentration
    multi = [r for r in rows if r["n_anchors"] > 1]
    multi_fail = [r for r in multi if not r["all_in_window"]]
    print("\n  multi-anchor facts: %d of %d, of which %d miss the window (%.0f%%)"
          % (len(multi), total, len(multi_fail),
             100 * len(multi_fail) / max(len(multi), 1)))
    spread = sum(1 for r in multi_fail if r["largest_section"] > GRADE_CAP)
    print("    of those, %d have their gold inside a section larger than the" % spread)
    print("    12-slot window, so no single query can surface them together.")

    (RESULTS / "retrieval_root_cause_2026-10-03.json").write_text(
        json.dumps({"rows": rows,
                    "full_in_window": len(full_w), "partial_in_window": len(part_w),
                    "none_in_window": len(none_w),
                    "ranking_problem": rankable,
                    "recall_problem": len(none_w) - len(in_pool_none)}, indent=2),
        encoding="utf-8")
    print("\nwrote retrieval_root_cause_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())