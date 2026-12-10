"""Generate and judge web answers for g062 and g083 vs frozen KB answers.

1. Web search on each question
2. Generate answer from web evidence (enumerate prompt, NIM gpt-oss-20b)
3. Judge with Jev atomic judge
4. Compare with frozen KB answers

Run: .venv/Scripts/python.exe evaluation/suite/web_answer_compare.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CASES = ["g062", "g083"]


def main() -> None:
    from jev_adapter import JevClient
    from graph import web_search_docs, ANSWER_PROMPTS
    from model_router import ModelRouter
    from policy import Stage, WORKFLOW_POLICY

    WORKFLOW_POLICY[Stage.FINAL] = "nvidia:openai/gpt-oss-20b"
    router = ModelRouter()
    router._clients.clear()
    jev = JevClient(model="jev-1.13.0")
    prompt = ANSWER_PROMPTS["enumerate"]

    ds = json.load(open(ROOT / "evaluation" / "datasets" / "books_v2.json", encoding="utf-8"))
    gen = json.load(open(ROOT / "evaluation" / "results" / "gen_nemotron550b_norefine_enumerate_k20_2026-10-07.json", encoding="utf-8"))
    ARM = "corrective_prioritized_norefine_enumerate"
    frozen = {c["case_id"]: (c.get("answers") or {}).get(ARM) or {} for c in gen["cases"]}

    facts = {}
    for c in ds["questions"]:
        if c["id"] in CASES:
            facts[c["id"]] = c["required_facts"]

    results = {}
    for cid in CASES:
        case = next(c for c in ds["questions"] if c["id"] == cid)
        q = case["question"]
        print("=" * 78)
        print(f"{cid}: {q}")
        print("=" * 78)

        # Web search
        docs = asyncio.run(web_search_docs(q))
        ctx = "\n\n".join(d.page_content for d in docs[:5])
        print(f"  web docs: {len(docs)}, context: {len(ctx)} chars")

        # Generate web answer
        async def _gen():
            pieces = []
            async for piece in router.astream_text(
                Stage.FINAL, prompt,
                {"question": q, "refined_context": ctx}, config={}
            ):
                pieces.append(piece)
            return "".join(pieces).strip()

        try:
            web_answer = asyncio.run(_gen())
            print(f"  web answer: {len(web_answer)} chars")
            print(f"    {web_answer[:200]}...")
        except Exception as e:
            web_answer = ""
            print(f"  web answer FAILED: {type(e).__name__}: {str(e)[:100]}")

        # Judge web answer
        web_cov = None
        if web_answer:
            judge_q = {
                f"fact_{i}": {
                    "type": "choice",
                    "instructions": f'Does the answer correctly convey: "{f}"?',
                    "criteria": {
                        "supported": "The answer conveys this fact correctly, even if worded differently.",
                        "missing": "The answer does not convey this fact.",
                    },
                }
                for i, f in enumerate(facts[cid])
            }
            state = f"Question: {q}\n\nCandidate answer:\n{web_answer}"
            try:
                r = jev.call(state=state, questions=judge_q)
                answers = (r.response_json or {}).get("answers", {}) if r.ok else {}
                sup = sum(1 for k, v in answers.items()
                          if isinstance(v, dict) and v.get("choice") == "supported")
                web_cov = sup / len(facts[cid])
                print(f"  web truthfulness: {web_cov:.3f} ({sup}/{len(facts[cid])} facts)")
            except Exception as e:
                print(f"  judge FAILED: {type(e).__name__}")

        # Compare
        kb_answer = frozen.get(cid, {}).get("answer", "")
        kb_len = len(kb_answer)
        print(f"\n  COMPARISON:")
        print(f"    KB answer:   {kb_len} chars")
        print(f"    Web answer:  {len(web_answer)} chars")
        print(f"    Web coverage: {web_cov if web_cov is not None else 'failed'}")

        results[cid] = {
            "question": q,
            "web_answer": web_answer,
            "web_coverage": web_cov,
            "kb_answer": kb_answer,
            "kb_answer_chars": kb_len,
        }

    out = ROOT / "evaluation" / "results" / "web_answer_compare_2026-10-07.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
