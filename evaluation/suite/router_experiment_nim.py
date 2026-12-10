"""Router experiment on NIM: eval_each_doc vs noul, two models, 40 RPM pacing.

Models: nemotron-3-ultra-550b, gpt-oss-20b (both on NVIDIA NIM).
Pacing: 1.5s between calls (40 RPM limit).
Noul: Jev (not rate-limited the same way).

Run: .venv/Scripts/python.exe evaluation/suite/router_experiment_nim.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODELS = [
    "nvidia:openai/gpt-oss-20b",
    "nvidia:openai/gpt-oss-20b",
]
PACE = 1.5  # 40 RPM
THRESHOLD = 0.3


async def main() -> None:
    from jev_adapter import JevClient
    from graph import hybrid_retriever, doc_eval_prompt
    from model_router import ModelRouter
    from policy import Stage, WORKFLOW_POLICY
    from models import BatchedDocEval

    # Patch nemotron thinking off
    original_extra = ModelRouter._get_model_extra_params

    def patched_extra(self, model_str: str) -> dict:
        params = dict(original_extra(self, model_str))
        if "nemotron" in model_str:
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return params

    ModelRouter._get_model_extra_params = patched_extra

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

    all_results = {}

    for model in MODELS:
        print(f"\n{'='*78}\nMODEL: {model}\n{'='*78}")
        router = ModelRouter()
        WORKFLOW_POLICY[Stage.DOC_GRADING] = model

        rows = []
        for i, case in enumerate(cases):
            cid = case.get("id", case.get("case_id", ""))
            q = case["question"]

            docs = hybrid_retriever.hybrid_search(q, k=20)[:20]

            # eval_each_doc
            budgeted, spent = [], 0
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
                for item in res.evaluations:
                    if 0 <= item.index < len(budgeted):
                        scores[item.index] = item.score
                max_s = max(scores) if scores else 0.0
                top_k = sorted(scores, reverse=True)[:3]
                blended = 0.65 * max_s + 0.35 * (sum(top_k) / len(top_k) if top_k else 0.0)
                certainty = float(getattr(res, "certainty", 0.75))
                if blended > 0.7:
                    eval_verdict = "GENERATE" if certainty >= 0.55 else "AMBIGUOUS"
                elif blended > 0.1 or max_s > 0.3:
                    eval_verdict = "AMBIGUOUS"
                else:
                    eval_verdict = "INCORRECT"
            except Exception as e:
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
                "agreement": agreement,
            })

            if (i + 1) % 10 == 0 or i == len(cases) - 1:
                print(f"  {i+1}/{len(cases)} done")

            # Pace to respect 40 RPM
            if i < len(cases) - 1:
                time.sleep(PACE)

        # Confusion matrix
        agree_kb = [r for r in rows if r["agreement"] == "agree_kb"]
        agree_web = [r for r in rows if r["agreement"] == "agree_web"]
        kb_to_web = [r for r in rows if r["agreement"] == "disagree_kb_to_web"]
        web_to_kb = [r for r in rows if r["agreement"] == "disagree_web_to_kb"]
        total = len(rows)
        agreements = len(agree_kb) + len(agree_web)
        disagreements = len(kb_to_web) + len(web_to_kb)

        print(f"\n  CONFUSION MATRIX ({model})")
        print(f"    agree KB:    {len(agree_kb)}")
        print(f"    agree WEB:   {len(agree_web)}")
        print(f"    KB→WEB:      {len(kb_to_web)}")
        print(f"    WEB→KB:      {len(web_to_kb)}")
        print(f"    agreement:   {agreements}/{total} = {agreements/total:.1%}")

        if kb_to_web:
            print(f"    KB→WEB cases:")
            for r in kb_to_web:
                print(f"      {r['case_id']}  blended={r['blended']:.3f}  noul={r['noul'] if r['noul'] is not None else -1:.3f}  [{r['category']}]")
        if web_to_kb:
            print(f"    WEB→KB cases:")
            for r in web_to_kb:
                print(f"      {r['case_id']}  blended={r['blended']:.3f}  noul={r['noul'] if r['noul'] is not None else -1:.3f}  [{r['category']}]")

        all_results[model] = {
            "n_cases": total,
            "agreement_rate": round(agreements / total, 4),
            "rows": rows,
        }

    out = ROOT / "evaluation" / "results" / "router_experiment_nim_2026-10-07.json"
    out.write_text(json.dumps(all_results, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
