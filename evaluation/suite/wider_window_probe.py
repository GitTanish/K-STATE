"""Would raising doc_grade_top_n 12 -> 20 actually recover the 7 dropped facts?

The cheap decisive test. The previous probe showed 7 of the 13 dropped-anchor
facts have their gold chunk at fused ranks 13-20, i.e. reachable if the cap were
raised. But rank 13 != score > 0.1, and the threshold is what decides. This
grades ONLY the currently-ungraded gold chunks for those cases, and reports how
many would clear `lower_th`.

Deliberately scoped:
  - only the 7 facts whose gold chunk sits at ranks 13-20 (g060-f02, g062-f01,
    g062-f03, g076-f02, g076-f03) plus the 2 already-graded-threshold-rejected
    (g003-f01/f02) as a positive control;
  - the prompt, model and scoring rule are the production ones from graph.py,
    so the verdict is directly comparable to `lower_th`;
  - it does NOT modify config.doc_grade_top_n. It simulates the wider window by
    grading the extra chunks directly.

Cost: one grader call per affected case (7 cases), no generation.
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

RESULTS = ROOT / "evaluation" / "results"

# facts whose gold chunk sits at fused ranks 13-20, plus 2 threshold-rejected controls
RANK_13_20 = ["g060-f02", "g062-f01", "g062-f03", "g076-f02", "g076-f03"]
CONTROLS = ["g003-f01", "g003-f02"]


async def main() -> None:
    from graph import hybrid_retriever
    from retrieval import get_doc_hash
    import graph as graph_mod
    from models import BatchedDocEval
    from policy import Stage
    from model_router import ModelRouter

    ds = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8-sig"))
    questions = {c["id"]: c["question"] for c in ds["questions"]}
    gold: dict[str, list[str]] = {}
    for c in ds["questions"]:
        for g in c.get("fact_anchors") or []:
            gold.setdefault(g["fact_id"], []).extend(
                a["chunk_id"] for a in (g.get("anchors") or []))

    docstore, _ = pickle.loads((ROOT / "faiss_index" / "index.pkl").read_bytes())
    by_uuid = docstore._dict

    router = ModelRouter()
    lower_th = graph_mod.config.lower_th
    facts_needed = RANK_13_20 + CONTROLS
    cases = sorted({f.split("-")[0] for f in facts_needed})

    print("would a wider grading window recover these?  lower_th = %.2f" % lower_th)
    print("cost: one grader call per case, %d cases, no generation\n" % len(cases))

    rows = []
    for cid in cases:
        q = questions[cid]
        docs = hybrid_retriever.hybrid_search(q, k=60)
        rank_of = {get_doc_hash(d): i for i, d in enumerate(docs, start=1)}

        # the gold chunks this case needs that are currently NOT in the graded 12
        wanted = [f for f in facts_needed if f.startswith(cid + "-")]
        target_chunks, target_facts = [], {}
        for fid in wanted:
            for uid in gold.get(fid, []):
                entry = by_uuid.get(uid)
                if entry is None:
                    continue
                rank = rank_of.get(get_doc_hash(entry))
                if rank is None or rank > 20:
                    continue
                if rank <= 12:
                    continue          # already graded in production; control only
                if entry not in target_chunks:
                    target_chunks.append(entry)
                target_facts.setdefault(fid, []).append(rank)

        if not target_chunks:
            print("%-6s no ungraded gold chunk in ranks 13-20 (control-only case)" % cid)
            for fid in wanted:
                if fid in CONTROLS:
                    rows.append({"fact_id": fid, "case_id": cid, "rank": None,
                                 "note": "control: graded in production, already scored"})
            continue

        formatted = "\n\n".join(
            "--- CHUNK INDEX %d ---\n%s" % (i, d.page_content)
            for i, d in enumerate(target_chunks))
        # Pass config={} like production_graph_run.py does. ainvoke_prompt
        # forwards `config` straight to runnable.ainvoke, and langchain's
        # ensure_config calls .items() on it - the pydantic Config from
        # config.py has no .items(), so passing graph_mod.config raises
        # AttributeError. The settings graph.py consults are read separately
        # via graph_mod.config.lower_th below, not through this argument.
        batch: BatchedDocEval = await router.ainvoke_prompt(
            Stage.DOC_GRADING, graph_mod.doc_eval_prompt,
            {"question": q, "chunks": formatted}, BatchedDocEval, config={})

        print("%-6s grading %d extra chunk(s) for %s" % (cid, len(target_chunks), sorted(target_facts)))
        for item in batch.evaluations:
            if not (0 <= item.index < len(target_chunks)):
                continue
            d = target_chunks[item.index]
            uuids = [u for u, e in by_uuid.items() if get_doc_hash(e) == get_doc_hash(d)]
            hit = [f for f, rs in target_facts.items()
                   if any(rank_of.get(get_doc_hash(by_uuid.get(u))) in rs for u in uuids if by_uuid.get(u))]
            verdict = "PASS >%.2f" % lower_th if item.score > lower_th else "FAIL <=%.2f" % lower_th
            print("      chunk %d  score=%.2f  %s%s" % (
                item.index, item.score, verdict, ("  <- " + ",".join(hit)) if hit else ""))
            for f in hit:
                rows.append({"fact_id": f, "case_id": cid, "score": item.score,
                             "would_pass": item.score > lower_th})

    print("\nverdict")
    passed = [r for r in rows if r.get("would_pass")]
    failed = [r for r in rows if r.get("would_pass") is False]
    print("  recovered by a wider window : %d  %s" % (
        len(passed), sorted(r["fact_id"] for r in passed)))
    print("  still rejected at 0.1       : %d  %s" % (
        len(failed), sorted(r["fact_id"] for r in failed)))
    print("\n  => raising doc_grade_top_n 12->20 would fix %d of 13 dropped-anchor facts" % len(passed))

    (RESULTS / "wider_window_probe_2026-10-03.json").write_text(
        json.dumps({"lower_th": lower_th, "rows": rows}, indent=2), encoding="utf-8")
    print("\nwrote wider_window_probe_2026-10-03.json")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())