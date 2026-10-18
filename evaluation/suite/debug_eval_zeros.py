"""Debug: why does eval_each_doc return zeros on nemotron-550b?

Tests the BatchedDocEval structured output directly on both models.

Run: .venv/Scripts/python.exe evaluation/suite/debug_eval_zeros.py
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

QUESTION = "What is the definition of the ReLU activation function?"
CHUNKS = [
    "[book1 | section: Neural Networks | pp.1-10]\nThe ReLU function is defined as max(0, x).",
    "[book2 | section: Deep Learning | pp.20-30]\nNeural networks use activation functions like sigmoid and tanh.",
    "[book3 | section: Classification | pp.100-110]\nLogistic regression uses the sigmoid function for binary classification.",
]


async def main() -> None:
    from model_router import ModelRouter
    from policy import Stage
    from graph import doc_eval_prompt
    from models import BatchedDocEval

    router = ModelRouter()

    for model in ["nvidia:nvidia/nemotron-3-ultra-550b-a55b", "nvidia:openai/gpt-oss-20b"]:
        print("=" * 78)
        print(f"MODEL: {model}")
        print("=" * 78)

        formatted = "\n\n".join(f"--- CHUNK INDEX {i} ---\n{c}" for i, c in enumerate(CHUNKS))

        # Test 1: structured output
        print("\n  Test 1: BatchedDocEval structured output")
        try:
            res = await router.ainvoke_prompt(
                Stage.DOC_GRADING, doc_eval_prompt,
                {"question": QUESTION, "chunks": formatted},
                BatchedDocEval, config={}
            )
            print(f"    OK: {len(res.evaluations)} evaluations")
            for e in res.evaluations:
                print(f"      chunk {e.index}: score={e.score} reason={e.reason[:40]}")
            print(f"    certainty: {res.certainty}")
        except Exception as e:
            print(f"    FAIL: {type(e).__name__}: {str(e)[:200]}")

        # Test 2: raw text output (no schema)
        print("\n  Test 2: raw text output (no schema)")
        try:
            from langchain_core.prompts import ChatPromptTemplate
            simple_prompt = ChatPromptTemplate.from_messages([
                ("system", "Score each chunk 0.0-1.0 for relevance. Output JSON."),
                ("human", f"Question: {QUESTION}\n\nChunks:\n{formatted}"),
            ])
            res2 = await router.ainvoke_prompt(
                Stage.DOC_GRADING, simple_prompt,
                {}, config={}
            )
            print(f"    OK: {str(res2)[:300]}")
        except Exception as e:
            print(f"    FAIL: {type(e).__name__}: {str(e)[:200]}")

        # Test 3: check if model responds at all
        print("\n  Test 3: simple text generation")
        try:
            from langchain_core.prompts import ChatPromptTemplate
            hello_prompt = ChatPromptTemplate.from_messages([
                ("user", "Say hello in one word."),
            ])
            res3 = await router.ainvoke_prompt(
                Stage.DOC_GRADING, hello_prompt, {}, config={}
            )
            print(f"    OK: {str(res3)[:100]}")
        except Exception as e:
            print(f"    FAIL: {type(e).__name__}: {str(e)[:200]}")

        print()


if __name__ == "__main__":
    asyncio.run(main())
