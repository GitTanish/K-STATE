"""Stage-attributed DOC_GRADING cost baseline on NVIDIA NIM.

NIM free tier: ~40 RPM account-wide, shared across models, 10k requests/day.
44 grading calls at 1.5s pacing is ~66 seconds, versus 20-30 minutes on Groq's
8k TPM.

Uses the real `eval_each_doc` prompt + BatchedDocEval schema, so the token counts
are for the actual production grading call, and the new stage attribution reports
them by stage and model.

Run: .venv/Scripts/python.exe evaluation/suite/cost_baseline_grading_nim.py
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL = "nvidia:openai/gpt-oss-20b"
PACE = 1.5  # 40 RPM
LIMIT = None  # set to an int to sample a subset


def main() -> None:
    from graph import hybrid_retriever, doc_eval_prompt
    from model_router import ModelRouter
    from models import BatchedDocEval
    from policy import Stage, WORKFLOW_POLICY

    WORKFLOW_POLICY[Stage.DOC_GRADING] = MODEL
    router = ModelRouter()
    router._clients.clear()
    router.reset_attribution()

    ds = json.load(open(ROOT / "evaluation" / "datasets" / "books_v2.json", encoding="utf-8"))
    cases = [c for c in ds["questions"] if c.get("answerability") == "answerable"]
    if LIMIT:
        cases = cases[:LIMIT]

    print(f"DOC_GRADING baseline on {MODEL}")
    print(f"  cases: {len(cases)}, pacing {PACE}s (40 RPM)")
    print()

    per_case = []
    errors = 0
    t0 = time.time()

    for i, case in enumerate(cases):
        cid = case.get("id", case.get("case_id", ""))
        q = case["question"]
        docs = hybrid_retriever.hybrid_search(q, k=20)[:20]

        budgeted, spent = [], 0
        for d in docs[:12]:
            L = len(d.page_content)
            if budgeted and spent + L > 22000:
                break
            budgeted.append(d)
            spent += L

        formatted = "\n\n".join(f"--- CHUNK INDEX {j} ---\n{d.page_content}"
                                for j, d in enumerate(budgeted))

        with router.request_scope(cid):
            try:
                awaitable = router.ainvoke_prompt(
                    Stage.DOC_GRADING, doc_eval_prompt,
                    {"question": q, "chunks": formatted},
                    BatchedDocEval, config={},
                )
                import asyncio
                asyncio.get_event_loop().run_until_complete(awaitable)
                err = None
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:80]}"
                errors += 1
            ra = router.request_attribution() or {}

        dg = (ra.get("by_stage") or {}).get("DOC_GRADING", {})
        per_case.append({
            "case_id": cid,
            "n_chunks": len(budgeted),
            "context_chars": spent,
            "prompt_tokens": dg.get("prompt", 0),
            "completion_tokens": dg.get("completion", 0),
            "calls": dg.get("calls", 0),
            "error": err,
        })
        if (i + 1) % 10 == 0 or i == len(cases) - 1:
            print(f"  {i+1}/{len(cases)} done ({errors} errors, {time.time()-t0:.0f}s)")

        if i < len(cases) - 1:
            time.sleep(PACE)

    # --- Attribution dump ---------------------------------------------------
    attr = router.usage_attribution()
    dg = attr["by_stage"].get("DOC_GRADING", {})

    ok = [r for r in per_case if not r["error"] and r["calls"]]
    prompts = [r["prompt_tokens"] for r in ok]
    completions = [r["completion_tokens"] for r in ok]

    print()
    print("=" * 78)
    print("DOC_GRADING BASELINE — measured, not projected")
    print("=" * 78)
    print(f"  cases attempted: {len(per_case)}  succeeded: {len(ok)}  errors: {errors}")
    if ok:
        print(f"  prompt tokens:     total {sum(prompts):,}  mean {st.mean(prompts):.0f}"
              f"  median {st.median(prompts):.0f}  max {max(prompts):,}")
        print(f"  completion tokens: total {sum(completions):,}  mean {st.mean(completions):.0f}")
        print(f"  cost on NIM (free endpoint): {dg.get('cost', 0)} USD")
        print(f"  wall time: {time.time()-t0:.0f}s")
    print(f"  cache hits: {attr['cache_hits']}")
    print(f"  by_model: {json.dumps(attr['by_model'], indent=2)}")

    out = ROOT / "evaluation" / "results" / "cost_baseline_grading_nim_2026-10-07.json"
    out.write_text(json.dumps({
        "model": MODEL,
        "pace_s": PACE,
        "n_cases": len(per_case),
        "n_ok": len(ok),
        "errors": errors,
        "doc_grading": dg,
        "by_model": attr["by_model"],
        "cache_hits": attr["cache_hits"],
        "per_case": per_case,
        "wall_time_s": round(time.time() - t0, 1),
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
