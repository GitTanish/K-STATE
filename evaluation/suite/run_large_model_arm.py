"""Run the gated benchmark against a large NIM nemotron model.

Eval-only. The router has no nemotron branch in `_get_model_extra_params`, and
nemotron reasons by default, so under MAX_STAGE_TOKENS=2048 the reasoning
consumes the whole completion budget and the answer comes back empty
(measured: 2 of 6 smoke calls empty, finish_reason=length).

Rather than edit model_router.py (production), patch the method at runtime for
the duration of this process. Everything else -- harness, prompt, context,
judge config -- is untouched, which is the whole point: the only variable is the
model.

Run: .venv/Scripts/python.exe evaluation/suite/run_large_model_arm.py --model nvidia:nemotron-3-ultra-550b-a55b
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pace", type=float, default=3.0)
    ap.add_argument("--only", default="", help="comma-separated case ids")
    ap.add_argument("--arm", default="corrective_prioritized_norefine_enumerate")
    ap.add_argument("--final-prompt", default="", help="KSTATE_FINAL_PROMPT for arms without _enumerate")
    a = ap.parse_args()

    if a.final_prompt:
        os.environ["KSTATE_FINAL_PROMPT"] = a.final_prompt
        print(f"[env] KSTATE_FINAL_PROMPT={a.final_prompt}")

    from model_router import ModelRouter

    original = ModelRouter._get_model_extra_params

    def patched(self, model_str: str) -> dict:
        params = dict(original(self, model_str))
        if "nemotron" in model_str:
            # `chat_template_kwargs` is not a top-level SDK kwarg; the OpenAI
            # client rejects it with TypeError before any HTTP call, so it has
            # to travel inside extra_body.
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return params

    ModelRouter._get_model_extra_params = patched
    print(f"[eval-only patch] nemotron thinking disabled for {a.model}")
    print("[note] model id must be the full NIM id after the provider prefix, "
          "e.g. --model nvidia:nvidia/nemotron-3-ultra-550b-a55b")

    import final_answer_gated_benchmark as bench

    sys.argv = [
        "final_answer_gated_benchmark.py",
        "--triage", str(ROOT / "evaluation" / "results" / "books_v2_triage_jev_2026-09-26_01-10-36.json"),
        "--arms", a.arm,
        "--model", a.model,
        "--top-k", "20",
        "--max-refined-chars", "16000",
        "--allow-stale-triage",
        "--pace", str(a.pace),
        "--output", a.output,
    ]
    if a.only:
        sys.argv += ["--only", a.only]
    bench.main()


if __name__ == "__main__":
    main()
