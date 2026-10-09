"""Router experiment on Groq: eval_each_doc (gpt-oss-120b) vs noul (Jev).

Runs both signals on all 44 answerable cases and builds the confusion matrix.

Run: .venv/Scripts/python.exe evaluation/suite/router_experiment_groq.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GROQ_MODEL = "groq:openai/gpt-oss-120b"
THRESHOLD = 0.3


async def main() -> None:
    from jev_adapter import JevClient
    from graph import hybrid_retriever, doc_eval_prompt
    from model_router import ModelRouter
    from policy import Stage
    from models import BatchedDocEval

    router = ModelRouter()
    jev = JevClient(model="jev-1.13.0")

    noul_questions = {
        "answerable": {
            "type": "noul",
            "instructions": (
                "Can this question be answered using ONLY the supplied evidence? "
                "A definite answer must exist, including a definite yes/no or a "
                "genuine negative."
            ),
            "criteria": {
                "true": "A definite answer can be produced from this evidence.",
                "false": "No definite answer exists in this evidence.",
            },
        }
    }

    ds = json.load(open(ROOT / "evaluation" / "datasets" / "books_v2.json", encoding="utf-8"))
    cases = [c for c in ds["questions"] if c.get("answerability") == "answerable"]

    rows = []
    for i, case in enumerate(cases):
        cid = case.get("id", case.get("case_id", ""))
        q = case["question"]

        docs = hybrid_retriever.hybrid_search(q, k=20)[:20]

        # eval_each_doc on gpt-oss-120b
        budgeted = []
        spent = 0
        for d in docs[:12]:
            L = len(d.page_content)
            if budgeted and spent + L > 22000:
                break
            budgeted.append(d)
            spent += L

        formatted = "\n\n".join(f"--- CHUNK INDEX {j} ---\n{d.page_content}" for j, d in enumerate(budgeted))
        try:
            res = await router.ainvoke_prompt(
                Stage.DOC_GRADING, doc_eval_prompt,
                {"question": q, "chunks": formatted},
                BatchedDocEval, config={}
            )
            scores = [0.0] * len(budgeted)
            good = []
            for item in res.evaluations:
                if 0 <= item.index < len(budgeted):
                    scores[item.index] = item.score
                    if item.score > 0.1:
                        good.append(budgeted[item.index])
            max_s = max(scores) if scores else 0.0
            top_k = sorted(scores, reverse=True)[:3]
            aggregate = sum(top_k) / len(top_k) if top_k else 0.0
            blended = 0.65 * max_s + 0.35 * aggregate
            certainty = float(getattr(res, "certainty", 0.75))

            if blended > 0.7:
                eval_verdict = "GENERATE" if certainty >= 0.55 else "AMBIGUOUS"
            elif blended > 0.1 or max_s > 0.3:
                eval_verdict = "AMBIGUOUS"
            else:
                eval_verdict = "INCORRECT"
        except Exception as e:
            print(f"  {cid}: eval_each_doc FAILED: {type(e).__name__}")
            blended = 0.0
            certainty = 0.0
            eval_verdict = "ERROR"

        # noul on Jev
        ctx = "\n\n".join(d.page_content for d in docs[:12])
        try:
            r = jev.call(state=f"Question: {q}\n\nRetrieved evidence chunks:\n{ctx}", questions=noul_questions)
            noul = (r.response_json or {}).get("answers", {}).get("answerable", {}).get("noul")
        except Exception:
            noul = None

        noul_kb = (noul or 0) > THRESHOLD
        eval_kb = eval_verdict in ("GENERATE", "AMBIGUOUS")

        if eval_kb and noul_kb:
            agreement = "agree_kb"
        elif not eval_kb and not noul_kb:
            agreement = "agree_web"
        elif eval_kb and not noul_kb:
            agreement = "disagree_kb_to_web"
        else:
            agreement = "disagree_web_to_kb"

        rows.append({
            "case_id": cid,
            "category": case.get("category", ""),
            "blended": round(blended, 4),
            "certainty": round(certainty, 4),
            "eval_verdict": eval_verdict,
            "noul": noul,
            "noul_kb": noul_kb,
            "eval_kb": eval_kb,
            "agreement": agreement,
        })

        print(f"  {cid}  blended={blended:.3f}  eval={eval_verdict:10}  "
              f"noul={noul if noul is not None else -1:.3f}  {agreement}")

    # Confusion matrix
    from collections import Counter
    agree_kb = [r for r in rows if r["agreement"] == "agree_kb"]
    agree_web = [r for r in rows if r["agreement"] == "agree_web"]
    kb_to_web = [r for r in rows if r["agreement"] == "disagree_kb_to_web"]
    web_to_kb = [r for r in rows if r["agreement"] == "disagree_web_to_kb"]

    print()
    print("=" * 78)
    print("ROUTING CONFUSION MATRIX: eval_each_doc (gpt-oss-120b) vs noul (Jev)")
    print("=" * 78)
    print(f"  agree KB    (eval=KB,    noul>0.3): {len(agree_kb):2}")
    print(f"  agree WEB   (eval=AMBIG, noul≤0.3): {len(agree_web):2}")
    print(f"  DISAGREE KB→WEB (eval=KB, noul≤0.3): {len(kb_to_web):2}")
    print(f"  DISAGREE WEB→KB (eval=AMBIG, noul>0.3): {len(web_to_kb):2}")
    print()
    total = len(rows)
    agreements = len(agree_kb) + len(agree_web)
    disagreements = len(kb_to_web) + len(web_to_kb)
    print(f"  agreement: {agreements}/{total} = {agreements/total:.1%}")
    print(f"  disagreement: {disagreements}/{total} = {disagreements/total:.1%}")

    if kb_to_web:
        print(f"\n  KB→WEB disagreements:")
        for r in kb_to_web:
            print(f"    {r['case_id']}  blended={r['blended']:.3f}  noul={r['noul']:.3f}  [{r['category']}]")

    if web_to_kb:
        print(f"\n  WEB→KB disagreements:")
        for r in web_to_kb:
            print(f"    {r['case_id']}  blended={r['blended']:.3f}  noul={r['noul']:.3f}  [{r['category']}]")

    out = ROOT / "evaluation" / "results" / "router_experiment_groq_2026-10-07.json"
    out.write_text(json.dumps({
        "eval_model": GROQ_MODEL,
        "noul_model": "jev-1.13.0",
        "threshold": THRESHOLD,
        "n_cases": total,
        "agreement_rate": round(agreements / total, 4),
        "rows": rows,
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
