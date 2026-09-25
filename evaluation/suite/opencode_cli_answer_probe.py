"""Evaluation-only OpenCode CLI answer smoke/full probe."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "evaluation" / "results" / "final_answer_union_benchmark_2026-09-22.json"


def render_prompt(question: str, refined_context: str) -> str:
    return (
        "System: Synthesize a concise response using only the refined context provided.\n"
        "User: Question: "
        + question
        + "\n\nRefined context:\n"
        + refined_context
    )


def run_cli(model: str, prompt: str, timeout_s: float) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            ["opencode.cmd", "run", "--pure", "--format", "json", "--model", model, prompt],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "answer": "",
            "provider_errors": [{"type": "TimeoutExpired", "message": str(exc)}],
            "exit_code": None,
            "latency_s": round(time.perf_counter() - started, 3),
            "raw_stdout": exc.stdout or "",
            "raw_stderr": exc.stderr or "",
        }
    texts: List[str] = []
    errors: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "text":
            texts.append(str(event.get("text", "")))
        if event.get("type") == "error":
            errors.append(event.get("error") or {"message": "unknown OpenCode error"})
    return {
        "answer": "\n".join(texts).strip(),
        "provider_errors": errors,
        "exit_code": proc.returncode,
        "latency_s": round(time.perf_counter() - started, 3),
        "raw_stdout": proc.stdout,
        "raw_stderr": proc.stderr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="opencode:muse-spark-1.3-contributor-free")
    parser.add_argument("--only", default="g059")
    parser.add_argument("--pace", type=float, default=45.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = json.loads(INPUT.read_text(encoding="utf-8"))
    selected = [case for case in data["cases"] if not args.only or case["cid"] in {x.strip() for x in args.only.split(",")}]
    rows = []
    for case in selected:
        row = {"cid": case["cid"], "model": args.model, "answers": {}}
        for arm, answer in case["answers"].items():
            prompt = render_prompt(answer["question"], answer["refined_context"])
            result = run_cli(args.model, prompt, args.timeout)
            row["answers"][arm] = result
            print(case["cid"], arm, "exit", result["exit_code"], "errors", result["provider_errors"], "answer", result["answer"][:120])
            if args.pace > 0:
                time.sleep(args.pace)
        rows.append(row)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.write_text(json.dumps({"model": args.model, "cases": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", output)


if __name__ == "__main__":
    main()
