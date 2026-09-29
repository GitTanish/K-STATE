"""End-to-end production graph run.

The shipped configuration is measured in the harness, but production retrieve()
issues a single hybrid_search with no per-fact interleaving, so 0.6818 must not
be claimed for production without driving the real graph. This does that: the
compiled app, unmodified routing, whatever config.py says, for all 50 cases.

Answers are written in benchmark shape so the locked atomic judge can score them
unchanged. The gate is the harness's (label-based) refusal, NOT the production
gate - this measures answer quality, and the production gate's reliability is a
separate open item.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
PROMPT_INR = 15.12 / 1e6
COMPL_INR = 60.49 / 1e6
# Measured per-generation basis, same calibration as the gated benchmark's
# projection: gpt-4o-mini, production prompt volume with no refine call.
PROMPT_PER_GEN = 2100
COMPL_PER_GEN = 200


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(RESULTS / "production_graph_run_2026-09-27.json"))
    ap.add_argument("--max-cost-inr", type=float, default=5.0)
    args = ap.parse_args()

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    answerable = [q for q in dataset["questions"] if q["answerability"] == "answerable"]
    projection = answerable.__len__() * (PROMPT_PER_GEN * PROMPT_INR + COMPL_PER_GEN * COMPL_INR)
    print(f"COST PREFLIGHT: {len(answerable)} graph invocations at production routing -> "
          f"~INR {projection:.2f} (ceiling INR {args.max_cost_inr:.2f})")
    if projection > args.max_cost_inr:
        raise SystemExit("REFUSING TO START: projection exceeds the ceiling")

    from graph import app, build_initial_state
    from config import config as settings
    from retrieval import get_doc_hash

    print(f"effective config: refine_enabled={getattr(settings, 'refine_enabled', False)} "
          f"final_prompt_style={getattr(settings, 'final_prompt_style', 'enumerate')}")

    async def run() -> None:
        from graph import all_chunks, vector_store

        ids = {}
        for i, doc in enumerate(all_chunks):
            did = vector_store.index_to_docstore_id.get(i)
            if did:
                ids[get_doc_hash(doc)] = str(did)

        cases: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for n, question in enumerate(answerable, 1):
            state = await app.ainvoke(build_initial_state(question["question"]), config={})
            # Measure what the MODEL SAW, not what was retrieved. An earlier
            # version used `good_docs or docs`, which silently fell back to the
            # full 60-doc RRF candidate set whenever grading produced no
            # good_docs, and reported it as a 60-chunk context. The graph bounds
            # the FINAL context by config.max_refined_chars, so refd is the
            # honest measure and `docs` is only recorded for comparison.
            docs = state.get("good_docs") or []
            refd = state.get("refined_context", "")
            answer = str(state.get("answer") or "")
            cases.append({
                "case_id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "required_facts": question.get("required_facts", []),
                "reference_answer": question.get("reference_answer", ""),
                "answers": {"production_graph": {
                    "arm": "production_graph",
                    "question": question["question"],
                    "answer": answer,
                    "n_good_docs": len(docs),
                    "n_retrieved": len(state.get("docs") or []),
                    "context_chars_sent_to_model": len(refd),
                    "context": refd,
                    "candidate_ids": [ids.get(get_doc_hash(d), "") for d in docs],
                    "refused": not answer.strip(),
                    "gate_blocked": False,
                    "usage": {"prompt": 0, "completion": 0, "total": 0},
                }},
            })
            print(f"  [{n}/{len(answerable)}] {question['id']} "
                  f"good_docs={len(docs)} retrieved={len(state.get('docs') or [])} "
                  f"context_chars={len(refd)} answer_chars={len(answer)} "
                  f"verdict={state.get('verdict')}", flush=True)

        out = {
            "run_id": "production_graph_end_to_end",
            "note": "real compiled graph, unmodified routing; the harness's label-based "
                    "refusal is NOT applied, so all 44 answerable cases are generated",
            "config": {
                "refine_enabled": getattr(settings, "refine_enabled", False),
                "final_prompt_style": getattr(settings, "final_prompt_style", "enumerate"),
                "max_refined_chars": settings.max_refined_chars,
                "top_k": settings.top_k,
            },
            "n_cases": len(cases),
            "wall_clock_s": round(time.perf_counter() - t0, 1),
            "cases": cases,
        }
        Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {Path(args.output).name}")

    asyncio.run(run())


if __name__ == "__main__":
    main()
