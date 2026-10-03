"""F1-paraphrase test - does runtime decomposition survive the vocabulary gap?

DECISION TEST. The union retriever measured +0.0454 recall@12 using GOLD
required_facts as sub-queries, and +0.1454 using verbatim anchor_text. The
anchor arm says the index is not structurally broken: 98/110 facts are in range
if queried with the author's vocabulary. So the bottleneck is cross-vocabulary
representation.

But gold facts are an IDEAL extractor. Production uses F1
(evidence_gate.derive_required_facts -> RequiredFacts), which produces
paraphrases scoring only 0.367 lexical recall against authored phrasing. This
runs the real F1 extractor and re-measures the union under one shared window.

  >= +3 facts, 0 control regressions -> ship Fix 2 behind a flag
  <= +1 fact                          -> shelve Fix 2, redirect to generator work

Sub-queries come from the production F1 extractor via the same router the gate
uses, so this measures what production would actually issue. F1 output is cached
to evaluation/results/f1_subqueries_2026-10-03.json so the retrieval sweep can be
re-run without paying for extraction again.

Cost: 44 F1 calls, no generation, no Jev. Facts only, so cheap.
"""
from __future__ import annotations

import asyncio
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
PROD_K = 60
GRADE_CAP = 12
RRF_K = 60


async def extract_subqueries(limit: int | None = None) -> dict[str, list[str]]:
    """Run the production F1 extractor over the answerable questions."""
    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    answerable = [c for c in ds["questions"] if c["answerability"] == "answerable"]
    if limit:
        answerable = answerable[:limit]

    import evidence_gate
    from model_router import ModelRouter
    import graph as graph_mod

    router = ModelRouter()
    out: dict[str, list[str]] = {}
    for n, c in enumerate(answerable, 1):
        try:
            facts = await evidence_gate.derive_required_facts(
                c["question"], router, config=graph_mod.config)
        except Exception as exc:
            print("  %s F1 failed: %s: %s" % (c["id"], type(exc).__name__, str(exc)[:60]))
            facts = []
        out[c["id"]] = list(facts or [])
        if n % 10 == 0:
            print("  extracted %d/%d" % (n, len(answerable)), flush=True)
    return out


async def main() -> int:
    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    answerable = [c for c in ds["questions"] if c["answerability"] == "answerable"]

    if CACHE.exists() and "--reuse-cache" in sys.argv:
        subs = json.loads(CACHE.read_text(encoding="utf-8"))["subqueries"]
        print("reusing cached F1 sub-queries (%d cases)" % len(subs))
    else:
        print("running production F1 extractor over %d answerable cases ..." % len(answerable),
              flush=True)
        subs = await extract_subqueries()
        CACHE.write_text(json.dumps({"subqueries": subs}, indent=2), encoding="utf-8")
        print("wrote %s" % CACHE.name)

    n_facts = sum(len(v) for v in subs.values())
    print("  F1 produced %d sub-queries over %d cases (mean %.2f)"
          % (n_facts, len(subs), n_facts / max(len(subs), 1)))

    # Lexical overlap of F1 output vs authored statements - the 0.367 figure
    # this test is checking whether it actually costs us.
    authored: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for i, s in enumerate(c.get("required_facts") or [], start=1):
            authored["%s-f%02d" % (c["id"], i)] = s

    def squash(t: str) -> str:
        return set(__import__("re").findall(r"[a-z0-9]+", t.lower()))

    import re
    def sq(t):
        return set(re.findall(r"[a-z0-9]+", t.lower()))

    overlaps = []
    for cid, f1facts in subs.items():
        gold = [s for k, s in authored.items() if k.startswith(cid + "-")]
        if not gold or not f1facts:
            continue
        for g in gold:
            gt = sq(g)
            best = max((len(gt & sq(f)) / max(len(gt), 1) for f in f1facts), default=0.0)
            overlaps.append(best)
    if overlaps:
        print("  mean per-fact lexical overlap vs authored statements: %.3f (n=%d)"
              % (sum(overlaps) / len(overlaps), len(overlaps)))

    import numpy as np
    from graph import embeddings, all_chunks
    from retrieval import tokenize_text
    from rank_bm25 import BM25Okapi

    gold_pos: dict[str, list[int]] = {}
    docstore, index_to_docstore_id = pickle.loads(
        (ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict
    uuid_to_pos = {v: k for k, v in index_to_docstore_id.items()}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold_pos.setdefault(g["fact_id"], []).extend(
                [uuid_to_pos[u] for u in (a["chunk_id"] for a in g.get("anchors") or [])
                 if u in by_uuid])

    print("  building BM25 + corpus embeddings (local) ...", flush=True)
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

    def fused(leg_list, cap):
        rrf: dict[int, float] = {}
        for d, s in leg_list:
            for r, p in enumerate(d):
                rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
            for r, p in enumerate(s):
                rrf[p] = rrf.get(p, 0.0) + 1.0 / (RRF_K + r + 1)
        return [p for p, _ in sorted(rrf.items(), key=lambda t: -t[1])[:cap]]

    rows = []
    per_fact = []
    for c in answerable:
        cid, q = c["id"], c["question"]
        fids = ["%s-f%02d" % (cid, i)
                for i in range(1, len(c.get("required_facts") or []) + 1)]
        want = [gold_pos.get(f, []) for f in fids]
        comp = [legs(q)]
        f1legs = [legs(f) for f in subs.get(cid, []) if f.strip()]

        def score(leg_list):
            w = set(fused(leg_list, GRADE_CAP))
            hit = sum(1 for p in want if p and set(p).issubset(w))
            return hit, len([p for p in want if p])

        base_hit, tot = score(comp)
        f1_hit, _ = score(comp + f1legs)
        per_fact.append({"case_id": cid, "fids": fids,
                         "base_hit": base_hit, "f1_hit": f1_hit, "tot": tot,
                         "n_subq": len(f1legs)})
        rows.append((base_hit, f1_hit, tot))

    base_tot = sum(r[2] for r in rows)
    base_hit = sum(r[0] for r in rows)
    f1_hit = sum(r[1] for r in rows)
    base_cases = sum(1 for r in per_fact if r["tot"] and r["base_hit"] == r["tot"])
    f1_cases = sum(1 for r in per_fact if r["tot"] and r["f1_hit"] == r["tot"])

    regressed = [r["case_id"] for r in per_fact if r["f1_hit"] < r["base_hit"]]
    gained = [r["case_id"] for r in per_fact if r["f1_hit"] > r["base_hit"]]

    print("\n" + "=" * 76)
    print("F1-PARAPHRASE UNION TEST - one shared rank-%d window, %d cases" % (GRADE_CAP, len(rows)))
    print("=" * 76)
    print("  composite (shipped)     %d/%d facts  (%.4f)  %d/%d cases fully covered"
          % (base_hit, base_tot, base_hit / base_tot, base_cases, len(rows)))
    print("  union + F1 sub-queries  %d/%d facts  (%.4f)  %d/%d cases fully covered"
          % (f1_hit, base_tot, f1_hit / base_tot, f1_cases, len(rows)))
    print("\n  delta facts            : %+d" % (f1_hit - base_hit))
    print("  cases gained           : %d  %s" % (len(gained), gained))
    print("  cases REGRESSED        : %d  %s" % (len(regressed), regressed))
    print("  mean F1 sub-queries    : %.2f" % (sum(r["n_subq"] for r in per_fact) / len(per_fact)))

    print("\n  DECISION:")
    d = f1_hit - base_hit
    if d >= 3 and not regressed:
        print("  >= +3 facts with 0 regressions -> SHIP Fix 2 behind a flag.")
    elif d <= 1:
        print("  <= +1 fact -> SHELVE Fix 2; F1's paraphrase gap closes the gain.")
        print("  Redirect to the generator-fixable cases.")
    else:
        print("  AMBIGUOUS (+%d facts, %d regressions). Do not ship on this evidence;" % (d, len(regressed)))
        print("  needs a cap-aware re-measure before deciding.")

    (RESULTS / "f1_union_retrieval_2026-10-03.json").write_text(
        json.dumps({"base_hit": base_hit, "f1_hit": f1_hit, "tot": base_tot,
                    "base_cases": base_cases, "f1_cases": f1_cases,
                    "regressed": regressed, "gained": gained,
                    "mean_subq": sum(r["n_subq"] for r in per_fact) / len(per_fact),
                    "per_case": per_fact}, indent=2), encoding="utf-8")
    print("\nwrote f1_union_retrieval_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))