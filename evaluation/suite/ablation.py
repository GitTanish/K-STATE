"""Ablation matrix: Naive Baseline-RAG vs full Corrective-RAG (CRAG).

The README-grade proof experiment. Single-variable design:
  - BASELINE ARM: hybrid retrieve -> top-N raw chunks -> one FINAL synthesis
    call using the SAME answer_prompt as production. No domain gate, no
    evidence grading, no query rewrite, no web search, no agentic loop.
  - CRAG ARM: metrics/golden_results.jsonl from the most recent full run
    (same questions, same models, same scorer - read, not re-run).

Scoring honesty: only MUST-ANSWER questions (those carrying answer_phrases)
are scored head-to-head - both arms are judged by the identical phrase checker.
Anti-hallucination questions (verdict-based in CRAG) are reported descriptively:
CRAG's refusal/corrective behavior has no equivalent signal in a verdict-less
baseline, so pretending to score it would manufacture false precision.

Run (free testing tier):
    $env:STAGE_FINAL_MODEL="opencode:x-preview-f-free"
    python -u evaluation/suite/ablation.py --top-n 8 --delay 5

Outputs:
    metrics/ablation_results.jsonl   - per-question baseline detail
    metrics/ablation_summary.json    - head-to-head comparison
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
TESTS_DIR = ROOT_DIR / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

import graph  # noqa: E402  (builds router + hybrid_retriever + prompts)
from golden_set import GOLDEN_QUESTIONS, GoldenQuestion, _check_phrases  # noqa: E402

_LOOP = asyncio.new_event_loop()
asyncio.set_event_loop(_LOOP)


@dataclass
class BaselineResult:
    id: int
    question: str
    tier: str
    answer: str
    passed: bool
    missing_phrases: list[str]
    n_chunks_stuffed: int
    latency_ms: float
    error: str = ""
    timestamp: str = ""


def _run_baseline(question: GoldenQuestion, top_n: int, char_budget: int) -> BaselineResult:
    """Naive RAG arm: retrieve, stuff top-N, synthesize once."""

    async def _invoke() -> tuple[str, list, float]:
        start = time.perf_counter()
        docs = await asyncio.to_thread(graph.hybrid_retriever.hybrid_search, question.question)

        # Same generation budget parity as CRAG: cap characters so the only
        # experimental variable stays pipeline architecture, not payload size.
        stuffed: list = []
        spent = 0
        for d in docs[:top_n]:
            L = len(d.page_content)
            if stuffed and spent + L > char_budget:
                break
            stuffed.append(d)
            spent += L

        if not stuffed:
            return "", [], (time.perf_counter() - start) * 1000

        context = "\n\n".join(d.page_content for d in stuffed)[:char_budget]
        answer = await graph.router.ainvoke_text(
            graph.Stage.FINAL,
            graph.answer_prompt,
            {"question": question.question, "refined_context": context},
        )
        return answer or "", stuffed, (time.perf_counter() - start) * 1000

    try:
        answer, stuffed, latency_ms = _LOOP.run_until_complete(_invoke())
    except Exception as exc:
        return BaselineResult(
            id=question.id,
            question=question.question,
            tier=question.tier,
            answer="",
            passed=False,
            missing_phrases=[],
            n_chunks_stuffed=0,
            latency_ms=0.0,
            error=str(exc),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    # Identical scoring contract as golden_set must-answer semantics.
    phrases_ok, missing = _check_phrases(answer, question.answer_phrases, question.any_phrase)

    return BaselineResult(
        id=question.id,
        question=question.question,
        tier=question.tier,
        answer=answer,
        passed=bool(question.answer_phrases) and phrases_ok,
        missing_phrases=missing,
        n_chunks_stuffed=len(stuffed),
        latency_ms=round(latency_ms, 1),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def _load_crag_results(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    out: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def _build_summary(rows: list[BaselineResult], crag: dict[int, dict], crag_path: Path, top_n: int) -> dict:
    base_passed = sum(1 for r in rows if r.passed)
    base_lat = [r.latency_ms for r in rows if r.latency_ms > 0]

    paired = [(r, crag.get(r.id)) for r in rows if r.id in crag]
    crag_passed = sum(1 for _, c in paired if c["passed"])
    crag_lat = [c["latency_ms"] for _, c in paired if c.get("latency_ms", 0) > 0]
    flips_gain = [r.id for r, c in paired if c["passed"] and not r.passed]
    flips_loss = [r.id for r, c in paired if r.passed and not c["passed"]]

    return {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "arm": "naive-rag",
        "model_policy": {s.name: os.getenv(f"STAGE_{s.name}_MODEL", "default") for s in graph.Stage},
        "top_n": top_n,
        "must_answer_total": len(rows),
        "baseline": {
            "passed": base_passed,
            "pass_rate": round(base_passed / len(rows), 3) if rows else 0.0,
            "avg_latency_ms": round(sum(base_lat) / len(base_lat), 1) if base_lat else 0.0,
            "errors": sum(1 for r in rows if r.error),
        },
        "crag": {
            "source": str(crag_path),
            "paired_questions": len(paired),
            "passed": crag_passed,
            "pass_rate": round(crag_passed / len(paired), 3) if paired else None,
            "avg_latency_ms": round(sum(crag_lat) / len(crag_lat), 1) if crag_lat else None,
        },
        "delta": {
            "pass_rate_pp": round((base_passed / len(rows) - crag_passed / len(paired)) * 100, 1)
            if paired
            else None,
            "crag_rescues": flips_gain,
            "crag_regressions": flips_loss,
        },
    }


def _print_summary(summary: dict, rows: list[BaselineResult]) -> None:
    paired_n = summary["crag"]["paired_questions"]
    base_passed = summary["baseline"]["passed"]
    print("\n" + "=" * 64)
    print("ABLATION SUMMARY - must-answer questions (identical scorer)")
    print("=" * 64)
    print(f"Naive RAG : {base_passed}/{len(rows)} ({summary['baseline']['pass_rate']*100:.0f}%)  avg {summary['baseline']['avg_latency_ms']:.0f}ms")
    if paired_n:
        print(f"CRAG      : {summary['crag']['passed']}/{paired_n} ({summary['crag']['pass_rate']*100:.0f}%)  avg {summary['crag']['avg_latency_ms']:.0f}ms")
        d = summary["delta"]
        print(f"Delta     : {d['pass_rate_pp']:+.1f} pp  (rescues {d['crag_rescues']}, regressions {d['crag_regressions']})")
    print("Results - metrics/ablation_results.jsonl")
    print("Summary - metrics/ablation_summary.json")


def main() -> None:
    p = argparse.ArgumentParser(description="Naive RAG vs CRAG ablation.")
    p.add_argument("--top-n", type=int, default=8, help="Chunks stuffed into baseline context.")
    p.add_argument("--delay", type=float, default=5.0, help="Seconds between questions.")
    p.add_argument("--ids", nargs="+", type=int, default=None, help="Subset of question IDs.")
    p.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip running - rebuild the head-to-head from existing metrics/ablation_results.jsonl.",
    )
    args = p.parse_args()

    from config import config as settings

    crag_path = Path("metrics/golden_results.jsonl")
    crag = _load_crag_results(crag_path)
    if not crag:
        print(f"WARNING: no CRAG results at {crag_path} - summary will be baseline-only.")

    results_path = Path("metrics/ablation_results.jsonl")

    if args.summary_only:
        rows = [
            BaselineResult(**json.loads(line))
            for line in results_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        questions = [q for q in GOLDEN_QUESTIONS if q.answer_phrases]
        if args.ids:
            questions = [q for q in questions if q.id in args.ids]

        results_path.write_text("", encoding="utf-8")
        rows = []
        for i, q in enumerate(questions):
            print(f"[{i + 1:02d}/{len(questions)}] {q.question[:70]}...")
            row = _run_baseline(q, args.top_n, settings.max_refined_chars)
            rows.append(row)
            status = "PASS" if row.passed else "FAIL"
            print(f"  {status} | stuffed {row.n_chunks_stuffed} chunks | {row.latency_ms:.0f}ms")
            if row.missing_phrases:
                print(f"  missing: {row.missing_phrases}")
            with results_path.open("a", encoding="utf-8") as h:
                h.write(json.dumps(asdict(row)) + "\n")
            if args.delay > 0 and i < len(questions) - 1:
                time.sleep(args.delay)

    summary = _build_summary(rows, crag, crag_path, args.top_n)
    Path("metrics/ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_summary(summary, rows)


if __name__ == "__main__":
    main()
