"""g073: does an in-domain question whose answer IS in the books route to the web?

Splits the question into the two halves that can be verified independently,
because the full graph cannot run while the aicredits key is halted:
DOC_GRADING / REFINEMENT / FINAL all resolve to aicredits:openai/gpt-4o-mini, and
eval_each_doc degrades to INCORRECT when grading fails, so an end-to-end run today
would reach the web path for a reason that has nothing to do with retrieval.

  PART 1 (local, Rs 0) - does the retriever put the gold anchors in the graded
  window? g073-f01 is recorded in retrieval_root_cause_2026-10-03.json as a RANKING
  miss: gold in the fused pool at rank 42 with query similarity 0.794, outside the
  12-slot window. Re-measured here live rather than quoted.

  PART 2 (Rs 0 - DuckDuckGo search is free, refine() with refine_enabled=False is
  pure string manipulation) - given a verdict of INCORRECT, does the routing
  actually fire the web path, and does local evidence stay out of the answer
  context? FINAL is not called: prompt selection is already pinned by
  test_generate_selects_web_prompt_on_incorrect, and calling it would spend a
  4o-mini call to re-derive a unit test.

ANSWER ALREADY IN THE BOOKS, independently confirmed: g073-f01 anchor_text is
present in chunk bb913789 (position 1415, book1 p.443), and f02/f03 sit in
ef60bb1e (p.454) and 02c441f8 (p.462). The fact is in the corpus; the question is
whether the 12-slot window surfaces it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"
CASE = "g073"


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config as cfg
    from graph import all_chunks, hybrid_retriever, refine, rewrite_query_node, web_search_docs
    from retrieval import get_doc_hash

    manifest = json.loads(
        (ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig")
    )
    case = next(c for c in manifest["cases"] if c["case_id"] == CASE)
    q = case["question"]

    print("=" * 78)
    print("PART 1 - retrieval: is the answer reachable? (local, Rs 0)")
    print("=" * 78)
    print("  Q: %s" % q)
    print("  type=%s answerability=%s" % (case["case_type"], case["answerability"]))

    gold_ids = {a["chunk_id"] for rf in case["required_facts"]
                for a in (rf.get("gold_anchors") or [])}
    docstore = hybrid_retriever.vector_store.docstore
    gold_pos = {}
    for gid in sorted(gold_ids):
        d = docstore.search(gid)
        if d is None:
            continue
        h = get_doc_hash(d)
        for i, c in enumerate(all_chunks):
            if get_doc_hash(c) == h:
                gold_pos[i] = {"chunk_id": gid, "page": d.metadata.get("page"),
                               "section": d.page_content.split("|")[1].strip()
                               if "|" in d.page_content else "?"}
                break

    print("  gold anchors for this case: %d (resolved to chunks.pkl positions: %d)"
          % (len(gold_ids), len(gold_pos)))

    out = {"case_id": CASE, "question": q, "gold_positions": gold_pos}
    W = cfg.config.doc_grade_top_n
    for label, k in (("graded window", W), ("fused pool", 60)):
        docs = hybrid_retriever.hybrid_search(q, k=60)
        pool = []
        for d in docs:
            for i, c in enumerate(all_chunks):
                if get_doc_hash(c) == get_doc_hash(d):
                    pool.append(i)
                    break
        ranks = {p: r for r, p in enumerate(pool, start=1)}
        in_win = [p for p in gold_pos if ranks.get(p, 10**9) <= (W if label == "graded window" else 60)]
        out[label] = {"k": W if label == "graded window" else 60,
                      "gold_ranks": {str(p): ranks.get(p) for p in sorted(gold_pos)},
                      "n_gold_in_this": len(in_win)}
        print("  %-14s gold ranks %s -> %d of %d inside"
              % (label, [ranks.get(p) for p in sorted(gold_pos)], len(in_win), len(gold_pos)))

    would_miss = out["graded window"]["n_gold_in_this"] < len(gold_pos)
    print()
    print("  VERDICT part 1: %s" % (
        "retrieval MISSES gold -> doc grading cannot see it -> a low grade is CORRECT"
        if would_miss else
        "retrieval FINDS gold in the graded window"))

    # ---------------------------------------------------------------- part 2
    print()
    print("=" * 78)
    print("PART 2 - routing: given INCORRECT, does the web path fire cleanly? (Rs 0)")
    print("=" * 78)

    import asyncio
    from langchain_core.documents import Document

    local = Document(page_content="LOCALBOOKCHUNK " + ("textbook passage text. " * 40),
                     metadata={"source": "book1.pdf", "page": 3})
    agentic = Document(page_content="LOCALAGENTIC " + ("agentic blob. " * 40),
                       metadata={"source": "book1.pdf", "page": 9})

    async def drive():
        web = await web_search_docs(q)
        print("  web_search_docs -> %d docs, chars/doc %s"
              % (len(web), [len(d.page_content) for d in web]))
        state = {"question": q, "verdict": "INCORRECT",
                 "good_docs": [local], "web_docs": web,
                 "agentic_context": agentic.page_content, "refined_context": ""}
        res = await refine(state, None)
        refined = res.get("refined_context") or ""
        leak = ("LOCALBOOKCHUNK" in refined) or ("LOCALAGENTIC" in refined)
        cap = cfg.config.web_page_chars
        per = [len(d.page_content) for d in web]
        print("  refine() -> %d chars (max_refined_chars=%d)" % (len(refined), cfg.config.max_refined_chars))
        print("  LOCAL evidence leaked into INCORRECT context: %s" % ("YES - FAIL" if leak else "no"))
        print("  web_page_chars=%d, max doc %d chars (cap*3=%d) -> %s"
              % (cap, max(per) if per else 0, cap * 3,
                 "within" if all(c <= cap * 3 for c in per) else "OVER - FAIL"))
        return {"n_web": len(web), "refined_chars": len(refined), "local_leak": leak,
                "per_doc_chars": per,
                "titles": [d.metadata.get("title") for d in web],
                "urls": [d.metadata.get("source") for d in web],
                "refined_head": refined[:600]}

    part2 = asyncio.run(drive())
    out["part2_forced_incorrect"] = part2

    print()
    print("=" * 78)
    print("ANSWER TO THE ORIGINAL QUESTION")
    print("=" * 78)
    if would_miss and not part2["local_leak"]:
        print("  Yes - an in-domain question whose answer is in the books, when the")
        print("  retriever misses it, grades below threshold and DOES route to the web.")
        print("  And the local chunks that failed the grade are correctly excluded.")
    elif would_miss:
        print("  Routes to web, but LOCAL EVIDENCE LEAKED - the INCORRECT merge bug is live.")
    else:
        print("  NO - retrieval finds the gold in the graded window, so this case would")
        print("  not route to the web. It is not a valid test of the fallback path.")

    (RESULTS / "g073_web_fallback_2026-10-04.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote g073_web_fallback_2026-10-04.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())