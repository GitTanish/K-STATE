"""Test the atomic-pairing prompt amendment against the frozen enumerate baseline.

Hypothesis (EVALUATION.md 8.30): the 6 genuine generator omissions all share the
signature "the model stated the first element of a pair and stopped". The enumerate
prompt asks for distinct points but the model compresses each topic to one sentence.

This adds one sentence to the prompt demanding that two-sided facts be stated as
two sentences. Everything else is identical to the shipped enumerate prompt.

Eval-only: patches ANSWER_PROMPTS and the router at runtime. No production file is
modified. The harness, context construction, triage capture and judge config are
unchanged, so the only variable is the prompt.

Run: .venv/Scripts/python.exe evaluation/suite/test_pairing_prompt.py
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PAIRING = (
    "\n\nWhen a fact has two sides - an input and a target, two books, a general case "
    "and an exception, a rule and its counterexample - state each side as its own "
    "sentence. Do not stop at the first."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia:nvidia/nemotron-3-ultra-550b-a55b")
    ap.add_argument("--output", required=True)
    ap.add_argument("--pace", type=float, default=3.0)
    a = ap.parse_args()

    import graph
    from langchain_core.prompts import ChatPromptTemplate

    base = graph.ANSWER_PROMPTS["enumerate"].messages[0].prompt.template
    graph.ANSWER_PROMPTS["enumerate_paired"] = ChatPromptTemplate.from_messages([
        ("system", base + PAIRING),
    ])
    print(f"[eval-only patch] added enumerate_paired ({len(base) + len(PAIRING)} chars)")

    from model_router import ModelRouter
    original = ModelRouter._get_model_extra_params

    def patched(self, model_str: str) -> dict:
        params = dict(original(self, model_str))
        if "nemotron" in model_str:
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return params

    ModelRouter._get_model_extra_params = patched
    print(f"[eval-only patch] nemotron thinking disabled for {a.model}")

    os.environ["KSTATE_FINAL_PROMPT"] = "enumerate_paired"
    print("[env] KSTATE_FINAL_PROMPT=enumerate_paired")

    import final_answer_gated_benchmark as bench

    sys.argv = [
        "final_answer_gated_benchmark.py",
        "--triage", str(ROOT / "evaluation" / "results" / "books_v2_triage_jev_2026-09-26_01-10-36.json"),
        "--arms", "corrective_prioritized_norefine",
        "--model", a.model,
        "--top-k", "20",
        "--max-refined-chars", "16000",
        "--allow-stale-triage",
        "--pace", str(a.pace),
        "--output", a.output,
    ]
    bench.main()


if __name__ == "__main__":
    main()
