"""Arm 3 - notation-targeted HyDE for the two genuinely notation-blocked cases.

The brief listed g058, g072, g073, g083. Measured, g058 and g072 ALREADY retrieve
their evidence (they are controls / generator-side failures), so only g073 and
g083 are both notation-blocked AND missing from the pool. That makes this a
2-case probe, so the brief's ">=2 of 4" threshold is unreachable as written;
reported honestly rather than padded to fit.

This is the last untested mechanism against the RECALL half of the root cause
(14 of 28 missing facts are absent from the top-60 pool entirely). Everything
else has been closed: cap raise, Jev rerank, header stripping, rrf_k lowering,
F1 decomposition, neighbour stitching (partial), strict prompt.

Method: generate 2-3 lines of raw notation for the question with 4o-mini, append
to the question, re-retrieve with the shipped fused path, and check whether the
gold anchor enters the single shared rank-12 window.

Recorded against the plain composite arm so the delta is attributable to the
notation expansion alone. Controls g058 and g072 are included precisely to check
the expansion does not pull a query OFF already-retrieved evidence.

Cost: 4 HyDE generations (2 targets + 2 controls) on 4o-mini, ~INR 0.15.
"""
from __future__ import annotations

import asyncio
import json
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"
PROD_K, GRADE_CAP = 60, 12

TARGETS = ["g073", "g083"]        # notation-blocked AND missing from the pool
CONTROLS = ["g058", "g072"]      # already retrieve; must not regress

HYDE_PROMPT = (
    "Given an advanced machine learning question, predict 2-3 lines of raw "
    "mathematical notation, variable symbols, or formal equations that would "
    "appear in a textbook derivation answering it.\n"
    "Output ONLY mathematical terms and equations. Do NOT write prose or "
    "explanations."
)


async def main() -> int:
    from langchain_core.prompts import ChatPromptTemplate
    from model_router import ModelRouter
    from policy import Stage
    from graph import hybrid_retriever
    from retrieval import get_doc_hash
    import graph as graph_mod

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

    router = ModelRouter()
    hyde = ChatPromptTemplate.from_messages([
        ("system", HYDE_PROMPT),
        ("human", "Question: {question}"),
    ])

    rows = []
    for cid in TARGETS + CONTROLS:
        c = next(x for x in ds["questions"] if x["id"] == cid)
        fids = [g["fact_id"] for g in (c.get("fact_anchors") or [])]
        want = [uuid_to_pos[u] for f in fids for u in gold.get(f, []) if u in by_uuid]
        want_h = {get_doc_hash(chunks[p]) for p in want}

        base = hybrid_retriever.hybrid_search(c["question"], k=PROD_K)
        base_hit = sum(1 for h in want_h if h in {get_doc_hash(d) for d in base[:GRADE_CAP]})

        print("  %-5s %-8s anchors=%2d composite_top12=%d  generating notation..."
              % (cid, "target" if cid in TARGETS else "control", len(want), base_hit), flush=True)
        try:
            notation = await router.ainvoke_text(
                Stage.FINAL, hyde, {"question": c["question"]}, config={})
        except Exception as exc:
            print("     HyDE FAILED: %s: %s" % (type(exc).__name__, str(exc)[:60]))
            rows.append({"case_id": cid, "role": "target" if cid in TARGETS else "control",
                         "n_anchors": len(want), "base_hit": base_hit, "error": True})
            continue

        notation = re.sub(r"\s+", " ", str(notation)).strip()
        augmented = ("%s %s" % (c["question"], notation)).strip()
        hyde_docs = hybrid_retriever.hybrid_search(augmented, k=PROD_K)
        hyde_hit = sum(1 for h in want_h
                       if h in {get_doc_hash(d) for d in hyde_docs[:GRADE_CAP]})

        pool_hit = sum(1 for p in want
                       if get_doc_hash(chunks[p])
                       in {get_doc_hash(d) for d in hyde_docs[:PROD_K]})

        rows.append({
            "case_id": cid, "role": "target" if cid in TARGETS else "control",
            "n_anchors": len(want), "base_hit": base_hit, "hyde_hit": hyde_hit,
            "hyde_in_pool": pool_hit, "notation": notation[:300],
            "gained": hyde_hit > base_hit, "regressed": hyde_hit < base_hit,
        })
        r = rows[-1]
        print("     notation: %s" % notation[:110])
        print("     top12 %d -> %d   in top-60 pool: %d/%d   %s"
              % (base_hit, hyde_hit, pool_hit, len(want),
                 "GAINED" if r.get("gained") else ("REGRESSED" if r.get("regressed") else "no change")))

    tgt = [r for r in rows if r["role"] == "target" and "error" not in r]
    ctrl = [r for r in rows if r["role"] == "control" and "error" not in r]
    gained = [r for r in rows if r.get("gained")]
    lost = [r for r in rows if r.get("regressed")]

    print("\n" + "=" * 74)
    print("ARM 3 - notation-targeted HyDE (%d targets, %d controls)" % (len(tgt), len(ctrl)))
    print("=" * 74)
    print("  targets gained : %d  %s" % (len([r for r in tgt if r.get('gained')]),
                                         [r["case_id"] for r in tgt if r.get("gained")]))
    print("  controls lost  : %d  %s" % (len([r for r in ctrl if r.get('regressed')]),
                                         [r["case_id"] for r in ctrl if r.get("regressed")]))
    print("  targets still missing: %s" % [r["case_id"] for r in tgt if not r.get("gained")])
    print()
    print("  brief threshold was '>=2 of 4', but only 2 cases are actually")
    print("  notation-blocked; g058 and g072 already retrieve their evidence.")
    print("  Effective threshold is 2 of 2.")
    if len(gained) >= 2 and not lost:
        print("  VERDICT: PASS on the corrected threshold.")
    elif gained:
        print("  VERDICT: PARTIAL - %d of 2 gained." % len(gained))
    else:
        print("  VERDICT: FAIL. Notation expansion does not move gold into the window.")

    (RESULTS / "arm3_notation_hyde_2026-10-03.json").write_text(
        json.dumps({"rows": rows, "note": "brief listed g058/g072 as targets; both already retrieve"},
                   indent=2), encoding="utf-8")
    print("\nwrote arm3_notation_hyde_2026-10-03.json")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))