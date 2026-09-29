"""Run RAGAS answer_relevancy on every measured configuration and compare.

The one RAGAS metric worth adopting: nothing in our suite measures whether the
answer addresses the QUESTION as asked, only whether it conveys the adjudicated
required facts. An answer can carry every fact and still not answer.

Costs real credits (a generative LLM is required - Jev cannot generate text), so
the run is metered against a ceiling and the per-arm cost is recorded from actual
usage rather than projected.

Embeddings are the project's own local model, so that step is free and offline.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))
from ragas_llm_adapter import build as build_ragas_llm  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
PROMPT_R = 15.12 / 1e6
COMPL_R = 60.49 / 1e6
CHUNK_TEXT_CAP = 16000

CONFIGS = [
    ("shipped k=10 refine", "final_production_eval_gpt4omini_2026-09-26.json", "corrective_prioritized"),
    ("k=10 no-refine", "k10_norefine_2026-09-26.json", "corrective_prioritized_norefine"),
    ("k=10 no-refine+enum", "k10_norefine_2026-09-26.json", "corrective_prioritized_norefine_enumerate"),
    ("k=20 no-refine", "gen_norefine_k20_2026-09-26.json", "corrective_prioritized_norefine"),
    ("k=20 no-refine+enum", "gen_norefine_enumerate_k20_2026-09-26.json", "corrective_prioritized_norefine_enumerate"),
    ("k=20 enumerate (starved)", "gen_enumerate_k20_2026-09-26.json", "corrective_prioritized_enumerate"),
]
# our locked metrics for the same arms, for the comparison table
OURS = {
    "shipped k=10 refine": (0.4773, 0.4600),
    "k=10 no-refine": (0.6136, 0.6000),
    "k=10 no-refine+enum": (0.6818, 0.6200),
    "k=20 no-refine": (0.5682, 0.6200),
    "k=20 no-refine+enum": (0.6591, 0.6200),
    "k=20 enumerate (starved)": (0.4091, 0.5800),
}


def chunk_texts() -> dict[str, str]:
    from graph import all_chunks, vector_store

    out: dict[str, str] = {}
    for i, doc in enumerate(all_chunks):
        did = vector_store.index_to_docstore_id.get(i)
        if did:
            out[str(did)] = str(doc.page_content)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cost-inr", type=float, default=10.0)
    ap.add_argument("--output", default=str(RESULTS / "ragas_answer_relevancy_2026-09-27.json"))
    args = ap.parse_args()

    from ragas.metrics.collections import AnswerRelevancy

    llm, emb, meter = build_ragas_llm()
    metric = AnswerRelevancy(llm=llm, embeddings=emb, strictness=3)

    dataset = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in dataset["questions"]}
    texts = chunk_texts()

    report: dict[str, Any] = {
        "metric": "ragas.metrics.collections.AnswerRelevancy (strictness=3)",
        "llm": f"aicredits:openai/{os.environ.get('RAGAS_WIRE_MODEL', 'gpt-4o-mini')}",
        "embeddings": "project-local HuggingFaceEmbeddings via LangchainEmbeddingsWrapper (free, offline)",
        "cost_ceiling_inr": args.max_cost_inr,
        "arms": {},
    }
    total: dict[str, list[float]] = {}

    for label, bench_rel, arm in CONFIGS:
        path = RESULTS / bench_rel
        if not path.exists():
            print(f"skip {label}: {bench_rel} missing")
            continue
        bench = json.loads(path.read_text(encoding="utf-8"))
        scores: list[float] = []
        for case in bench["cases"]:
            entry = (case.get("answers") or {}).get(arm) or {}
            answer = (entry.get("answer") or "").strip()
            if not answer or entry.get("gate_blocked"):
                continue
            meter.calls += 1
            # Worst case per call: question + response in, 3 generated questions +
            # verdicts out. Cap the CALL COUNT against the rupee ceiling.
            worst_inr = (900 * PROMPT_R + 400 * COMPL_R)
            if meter.calls * worst_inr > args.max_cost_inr:
                print(f'  CEILING REACHED at {meter.calls} calls; stopping {label}')
                break
            # answer_relevancy derives questions from the RESPONSE, so it takes no
            # retrieved_contexts. That also keeps the prompt small and the cost well
            # under the earlier INR 1.73 projection, which assumed context in-prompt.
            try:
                value = await metric.ascore(
                    user_input=by_id[case["case_id"]]["question"],
                    response=answer,
                )
                scores.append(float(value))
            except Exception as exc:  # noqa: BLE001
                print(f"    {case['case_id']}: {type(exc).__name__} {str(exc)[:120]}")
        if not scores:
            continue
        mean = sum(scores) / len(scores)
        total[label] = scores
        full, crag = OURS.get(label, (None, None))
        report["arms"][label] = {
            "n": len(scores),
            "answer_relevancy": round(mean, 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "our_fact_coverage_full": full,
            "our_crag_truthfulness": crag,
            "calls_cumulative": meter.calls,
        }
        print(f"{label:28} answer_relevancy={mean:.4f}  n={len(scores)}  "
              f'[ours full={full} crag={crag}]  calls={meter.calls}')

    report["total_calls"] = meter.calls
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\ntotal {meter.calls} calls")
    print(f"wrote {Path(args.output).name}")


if __name__ == "__main__":
    asyncio.run(main())
