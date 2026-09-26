"""Oracle upper bound: answer from the gold evidence only.

DIAGNOSTIC ONLY. This reads gold anchors from the fact manifest, which no
production configuration may do. Its purpose is to bound the answer metric: it
separates "the retriever did not surface the evidence" from "the model cannot use
the evidence once it has it".

  oracle ~ baseline  ->  the ceiling is the model reading the evidence plus the
                         prompt; retrieval work is finished
  oracle >> baseline ->  selection, not recall, is still the lever

Run: .venv/Scripts/python.exe -B -X utf8 evaluation/suite/oracle_upper_bound.py
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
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
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUTPUT = ROOT / "evaluation" / "results" / "oracle_upper_bound_2026-09-26.json"
ARM = "oracle_gold"


def oracle_documents(case: dict[str, Any], chunks: list[Any], max_chunks: int) -> tuple[list[Any], list[int]]:
    positions: list[int] = []
    for fact in case["required_facts"]:
        for anchor in fact["gold_anchors"]:
            if anchor["role"] == "positive" and anchor["chunk_position"] not in positions:
                positions.append(anchor["chunk_position"])
    return [chunks[position] for position in positions[:max_chunks]], positions[:max_chunks]


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="aicredits:openai/gpt-4o-mini")
    parser.add_argument("--max-chunks", type=int, default=8)
    parser.add_argument("--only", default="")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    # policy.WORKFLOW_POLICY reads STAGE_* at IMPORT time, so set them first.
    os.environ["STAGE_REFINEMENT_MODEL"] = args.model
    os.environ["STAGE_FINAL_MODEL"] = args.model
    os.environ["KSTATE_STAGE_CACHE"] = "0"

    from final_answer_benchmark import fact_proxy, run_arm
    from graph import all_chunks
    from provenance import provenance
    from retrieval import get_doc_hash

    import graph as graph_module

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dataset = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    questions = {row["id"]: row for row in dataset["questions"]}
    wanted = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None
    id_by_pos = {
        int(pos): doc_id
        for pos, doc_id in graph_module.vector_store.index_to_docstore_id.items()
    }

    cases: list[dict[str, Any]] = []
    started = time.perf_counter()
    for case in manifest["cases"]:
        if case["answerability"] != "answerable":
            continue
        if wanted and case["case_id"] not in wanted:
            continue
        question = questions[case["case_id"]]
        docs, positions = oracle_documents(case, all_chunks, args.max_chunks)
        if not docs:
            print(f"{case['case_id']}: no gold anchors, skipped", flush=True)
            continue
        result = await run_arm(graph_module, question["question"], docs, ARM)
        result["fact_proxy"] = fact_proxy(result["answer"], question.get("required_facts") or [])
        row = {
            "case_id": case["case_id"],
            "category": case["case_type"],
            "question": question["question"],
            "required_facts": question.get("required_facts") or [],
            "reference_answer": question.get("reference_answer", ""),
            "gold_positions": positions,
            "n_chunks": len(docs),
            "candidate_ids": [id_by_pos.get(position, "") for position in positions],
            "answer": result,
        }
        cases.append(row)
        print(
            f"[{case['case_id']}] oracle n={len(docs)} "
            f"answer={result['answer'][:90]!r} error={result['error']} "
            f"fallback={result['generation_fallback']}",
            flush=True,
        )

    proxies = [row["answer"]["fact_proxy"]["mean_coverage"] for row in cases if row["answer"].get("fact_proxy")]
    latencies = [row["answer"]["latency_s"] for row in cases]
    tokens = sum(row["answer"]["usage"]["total"] for row in cases)
    result = {
        "run_id": uuid.uuid4().hex,
        "mode": "oracle_upper_bound",
        "label_use": (
            "DIAGNOSTIC ONLY: the context is built from gold anchors in the fact "
            "manifest. This is not a valid production configuration and must never ship."
        ),
        "model": args.model,
        "max_chunks": args.max_chunks,
        "provenance": provenance(),
        "n_cases": len(cases),
        "mean_chunks": round(sum(row["n_chunks"] for row in cases) / len(cases), 2) if cases else 0,
        "quality_eligible": sum(bool(row["answer"].get("quality_eligible")) for row in cases),
        "generation_fallbacks": sum(bool(row["answer"].get("generation_fallback")) for row in cases),
        "errors": sum(1 for row in cases if row["answer"].get("error")),
        "mean_fact_proxy": round(sum(proxies) / len(proxies), 4) if proxies else None,
        "mean_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "total_tokens": tokens,
        "wall_clock_s": round(time.perf_counter() - started, 1),
        "context_digest": hashlib.sha256(
            json.dumps([row["candidate_ids"] for row in cases], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "cases": cases,
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=1))
    print("Wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
