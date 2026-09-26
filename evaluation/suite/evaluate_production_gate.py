"""Measure the production abstention gate before wiring it into graph.py.

Runs evidence_gate.gate over all 50 cases with the production model as grader
and checks the two invariants that matter: every unanswerable probe abstains, and
no answerable case abstains.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUTPUT = ROOT / "evaluation" / "results" / "production_gate_evaluation_2026-09-26.json"
TOP_K = 10


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="aicredits:openai/gpt-4o-mini")
    parser.add_argument("--only", default="")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    os.environ["STAGE_DOC_GRADING_MODEL"] = args.model
    os.environ["KSTATE_STAGE_CACHE"] = "0"

    from evidence_gate import gate
    from graph import hybrid_retriever
    from model_router import ModelRouter
    from provenance import provenance

    router = ModelRouter()
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    wanted = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for question in data["questions"]:
        if wanted and question["id"] not in wanted:
            continue
        docs = hybrid_retriever.hybrid_search(question["question"], k=args.top_k)[: args.top_k]
        t0 = time.perf_counter()
        decision = await gate(question["question"], docs, router)
        row = {
            "case_id": question["id"],
            "category": question["category"],
            "answerability": question["answerability"],
            "n_docs": len(docs),
            "latency_s": round(time.perf_counter() - t0, 3),
            **decision,
        }
        rows.append(row)
        expected = "abstain" if question["answerability"] == "unanswerable" else "answer"
        actual = "abstain" if decision["decision"] == "ABSTAIN" else "answer"
        print(
            f"{question['id']} {question['answerability']:12} -> {decision['decision']:7} "
            f"{decision['rule']:5} exp={expected:7} {'OK' if expected == actual else 'MISS'} "
            f"facts={len(decision.get('facts') or [])} {row['latency_s']}s",
            flush=True,
        )

    unanswerable = [row for row in rows if row["answerability"] == "unanswerable"]
    answerable = [row for row in rows if row["answerability"] == "answerable"]
    false_abstain = [row["case_id"] for row in answerable if row["decision"] == "ABSTAIN"]
    missed_abstain = [row["case_id"] for row in unanswerable if row["decision"] != "ABSTAIN"]
    rules: dict[str, int] = {}
    for row in rows:
        rules[row["rule"]] = rules.get(row["rule"], 0) + 1
    result = {
        "run_id": uuid.uuid4().hex,
        "model": args.model,
        "grader": "production model via the stage router (not the eval judge)",
        "label_use": "expected answerability is used only to score this run, never inside the gate",
        "provenance": provenance(),
        "n_cases": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "abstained": sum(1 for row in rows if row["decision"] == "ABSTAIN"),
        "unanswerable_abstained": sum(1 for row in unanswerable if row["decision"] == "ABSTAIN"),
        "false_abstain_answerable": false_abstain,
        "missed_abstain_unanswerable": missed_abstain,
        "rule_counts": rules,
        "mean_latency_s": round(sum(row["latency_s"] for row in rows) / len(rows), 2) if rows else 0,
        "wall_clock_s": round(time.perf_counter() - started, 1),
        "invariant_unanswerable_all_abstain": not missed_abstain,
        "invariant_no_false_abstain": not false_abstain,
        "rows": rows,
    }
    result["passed"] = result["invariant_unanswerable_all_abstain"] and result["invariant_no_false_abstain"]
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=1))
    print("Wrote", args.output)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
