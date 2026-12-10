"""Test web path for the 3 router disagreement cases: g062, g069, g083.

For each case:
1. Run DDG web search on the question
2. Extract page content from top results
3. Check if the web evidence specifically answers the required facts
4. Compare against the frozen KB answer

Run: .venv/Scripts/python.exe evaluation/suite/web_path_test.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CASES = [
    ("g062", "How does t-SNE work for dimensionality reduction?"),
    ("g069", "Which Goodfellow passage states what the DAE's corruption process actually feeds the network?"),
    ("g083", "How does knowledge distillation transfer a teacher network's soft labels to a student model?"),
]


def main() -> None:
    import asyncio

    from jev_adapter import JevClient
    from graph import web_search_docs

    jev = JevClient(model="jev-1.13.0")
    noul_q = {
        "answerable": {
            "type": "noul",
            "instructions": (
                "Can this question be answered using ONLY the supplied evidence? "
                "A definite answer must exist, including a definite yes/no or a genuine negative."
            ),
            "criteria": {
                "true": "A definite answer can be produced from this evidence.",
                "false": "No definite answer exists in this evidence.",
            },
        }
    }

    for cid, question in CASES:
        print("=" * 78)
        print(f"{cid}: {question}")
        print("=" * 78)

        # Web search
        try:
            docs = asyncio.run(web_search_docs(question))
            print(f"  web docs: {len(docs)}")
            ctx = "\n\n".join(d.page_content for d in docs[:5])
            print(f"  web context: {len(ctx)} chars")

            # Show top web sources
            for i, d in enumerate(docs[:3]):
                src = d.metadata.get("source", "?")[:60]
                print(f"    [{i}] {src}: {d.page_content[:100]}")

            # Check if web evidence is sufficient
            try:
                r = jev.call(state=f"Question: {question}\n\nWeb evidence:\n{ctx[:8000]}", questions=noul_q)
                noul = (r.response_json or {}).get("answers", {}).get("answerable", {}).get("noul")
            except Exception:
                noul = None
            n = noul if noul is not None else -1
            print(f"  web noul (sufficiency): {n:.3f}")
            verdict = "ANSWER" if noul and noul > 0.3 else "ABSTAIN"
            print(f"  post-web gate: {verdict}")

        except Exception as e:
            print(f"  web search FAILED: {type(e).__name__}: {str(e)[:150]}")

        print()


if __name__ == "__main__":
    main()
