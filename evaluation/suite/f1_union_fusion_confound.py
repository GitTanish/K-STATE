"""Was the F1-union failure caused by bad sub-queries, or by MY fusion design?

Correction to an over-broad claim. I wrote "union is dead on production". That
conflated two things:

  union MECHANISM with gold facts   0.7909  (+0.0454)  <- works
  union with F1 sub-queries         0.6818  (-7 facts) <- what I called dead

So the mechanism is fine; F1 as a query SOURCE failed. But my own conclusion
about WHY has an untested confound.

I fused by adding a 1/(k+rank+1) term per query-leg. That means adding legs
does not merely add candidates - it REORDERS the composite results too, because
a document appearing in several legs accumulates credit and can be promoted past
a document the composite query ranked highly. So the -7 could be an artefact of
my equal-weight fusion rather than a property of decomposition.

Three additional arms, all from the cached F1 output (INR 0):

  C  composite leg weighted 3x, F1 at 1x   -> if this recovers, weighting was the issue
  D  NON-DILUTIVE: composite top-12 locked, F1 fills only the remaining slots
     -> if this >= composite alone, F1 adds harmlessly and the regression was
        entirely my fusion's fault
  E  F1 legs only, no composite             -> isolates F1's standalone quality

Local only: on-disk BM25, local bge-small, cached F1 sub-queries.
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
CACHE = RESULTS / "f1_subqueries_2026-10-03.json"
PROD_K, GRADE_CAP, RRF_K = 60, 12, 60


def main() -> int:
    import numpy as np
    from graph import embeddings, all_chunks
    from retrieval import tokenize_text
    from rank_bm25 import BM25Okapi

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    answerable = [c for c in ds["questions"] if c["answerability"] == "answerable"]
    subs = json.loads(CACHE.read_text(encoding="utf-8"))["subqueries"]

    docstore, itdi = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    uuid_to_pos = {v: k for k, v in itdi.items()}
    gold_pos: dict[str, list[int]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold_pos.setdefault(g["fact_id"], []).extend(
                [uuid_to_pos[u] for u in (a["chunk_id"] for a in g.get("anchors") or []) if u in by_uuid])

    print("building BM25 + corpus embeddings (local) ...", flush=True)
    bm25 = BM25Okapi([tokenize_text(d.page_content) for d in all_chunks])
    doc_vecs = np.asarray(
        embeddings.embed_documents([d.page_content for d in all_chunks]), dtype=np.float32)

    def legs(query: str):
        qv = np.asarray(embeddings.embed_query(query), dtype=np.float32)
        dense_top = list(np.argsort(-(doc_vecs @ qv))[:PROD_K])
        sc = bm25.get_scores(tokenize_text(query))
        sp = [(i, float(sc[i])) for i in range(len(sc)) if sc[i] > 0.0]
        sp.sort(key=lambda t: -t[1])
        return dense_top, [i for i, _ in sp[:PROD_K]]

    per = {}
    for c in answerable:
        cid = c["id"]
        fids = ["%s-f%02d" % (cid, i)
                for i in range(1, len(c.get("required_facts") or []) + 1)]
        per[cid] = {
            "want": [gold_pos.get(f, []) for f in fids],
            "comp": [legs(c["question"])],
            "f1": [legs(f) for f in subs.get(cid, []) if f.strip()],
        }

    def fused(window_list, cap):
        rrf: dict[int, float] = {}
        for w, (d, s) in window_list:
            for r, p in enumerate(d):
                rrf[p] = rrf.get(p, 0.0) + w / (RRF_K + r + 1)
            for r, p in enumerate(s):
                rrf[p] = rrf.get(p, 0.0) + w / (RRF_K + r + 1)
        return [p for p, _ in sorted(rrf.items(), key=lambda t: -t[1])[:cap]]

    def nondilutive(comp_legs, f1_legs, cap):
        """Composite top-N is LOCKED; F1 may only occupy what is left."""
        base = fused([(1.0, x) for x in comp_legs], len(comp_legs[0][0]) + len(comp_legs[0][1]))
        keep = base[:cap]
        rest = base[cap:]
        extra_ranked = fused([(1.0, x) for x in f1_legs], cap) if f1_legs else []
        out = list(keep)
        for p in extra_ranked:
            if len(out) >= cap:
                break
            if p not in out:
                out.append(p)
        return out[:cap]

    def score(name, fn):
        hit = tot = full = 0
        for cid, pc in per.items():
            w = set(fn(pc))
            all_in = 0
            for positions in pc["want"]:
                if not positions:
                    continue
                tot += 1
                if set(positions).issubset(w):
                    hit += 1
                    all_in += 1
            if pc["want"] and all_in == len([p for p in pc["want"] if p]):
                full += 1
        return {"arm": name, "hit": hit, "tot": tot,
                "recall": round(hit / tot, 4) if tot else 0.0, "cases_full": full}

    arms = [
        score("A composite (shipped)", lambda pc: fused([(1.0, x) for x in pc["comp"]], GRADE_CAP)),
        score("B composite + F1 equal (my run)", lambda pc: fused(
            [(1.0, x) for x in pc["comp"] + pc["f1"]], GRADE_CAP)),
        score("C composite 3x + F1 1x", lambda pc: fused(
            [(3.0, x) for x in pc["comp"]] + [(1.0, x) for x in pc["f1"]], GRADE_CAP)),
        score("D non-dilutive (comp locked)", lambda pc: nondilutive(pc["comp"], pc["f1"], GRADE_CAP)),
        score("E F1 only, no composite", lambda pc: fused([(1.0, x) for x in pc["f1"]], GRADE_CAP)),
    ]

    base = arms[0]
    print("\n" + "=" * 76)
    print("IS THE -7 A FUSION ARTEFACT?  %d cases, one shared rank-%d window" % (len(per), GRADE_CAP))
    print("=" * 76)
    print("%-32s %10s %10s %10s" % ("arm", "recall@12", "facts", "vs shipped"))
    print("-" * 76)
    for a in arms:
        print("%-32s %10.4f %4d/%-4d %+10d"
              % (a["arm"], a["recall"], a["hit"], a["tot"], a["hit"] - base["hit"]))

    d = next(a for a in arms if a["arm"].startswith("D"))
    c = next(a for a in arms if a["arm"].startswith("C"))
    e = next(a for a in arms if a["arm"].startswith("E"))
    print("\n  VERDICT:")
    if d["hit"] >= base["hit"]:
        print("  D (non-dilutive) >= composite (%+d). F1 adds WITHOUT harm," % (d["hit"] - base["hit"]))
        print("  so the -7 was MY equal-weight fusion reordering composite results,")
        print("  not a property of decomposition. My 'dead' conclusion was wrong.")
    elif c["hit"] > arms[1]["hit"]:
        print("  C recovers vs B but still below composite. Weighting is PART of it;")
        print("  F1 sub-queries are also weak on their own (E = %d vs composite %d)." % (e["hit"], base["hit"]))
    else:
        print("  Neither weighting nor non-dilution recovers baseline. F1 sub-queries are")
        print("  genuinely poor queries: standalone E = %d vs composite %d." % (e["hit"], base["hit"]))
        print("  The original conclusion stands, but for the sharper reason: the QUERY")
        print("  SOURCE fails, not the union mechanism.")

    (RESULTS / "f1_union_fusion_confound_2026-10-03.json").write_text(
        json.dumps({"arms": arms}, indent=2), encoding="utf-8")
    print("\nwrote f1_union_fusion_confound_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())