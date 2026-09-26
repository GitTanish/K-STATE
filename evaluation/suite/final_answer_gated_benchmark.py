"""Gated final-answer benchmark: retrieval arms behind the triage decision gate.

The ungated harness in final_answer_benchmark.py calls refine+generate directly,
so it measures the generator, not the system, and the router's fail-closed
decision is never consulted. This harness routes every case through the triage
gate first:

  ABSTAIN      -> deterministic refusal, no LLM call
  RETRY_LOCAL  -> corrective retrieval, then generate
  GENERATE     -> generate

Refusal is produced without a model call on purpose: a refusal that depends on
the model choosing to refuse is not a gate.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
TRIAGE = ROOT / "evaluation" / "results" / "books_v2_triage_jev_2026-09-25_21-23-01.json"
OUTPUT = ROOT / "evaluation" / "results" / "final_answer_gated_benchmark_2026-09-23.json"
TOP_K = 10
PER_FACT_K = 10

# --- Cost control -----------------------------------------------------------
# Measured from the frozen 3-arm 10-chunk run (313,750 prompt + 26,959
# completion tokens = INR 6.37 at these rates, which reconciles with the
# previously quoted ~6.4). Tokens are the router-level usage diff, so they cover
# BOTH the refine and generate calls; `generation_calls` counts pipeline
# invocations, not LLM calls, and must not be used for budgeting.
PROMPT_INR_PER_TOKEN = 15.12 / 1_000_000
COMPLETION_INR_PER_TOKEN = 60.49 / 1_000_000
MEASURED_PROMPT_TOKENS_AT_TOP10 = 2377
MEASURED_COMPLETION_TOKENS = 204
MEASURED_TOKENS_PER_CHUNK = 261.4
# A run that is projected above this refuses to start unless the operator raises
# it explicitly. Real credits, so the default is a ceiling, not a suggestion.
DEFAULT_MAX_COST_INR = 10.0

from langchain_core.prompts import ChatPromptTemplate  # noqa: E402

# Generator-side variant: demand explicit coverage instead of a free-form summary.
# Mean completion in the frozen run was 204 tokens for a mean of 2.50 required
# facts per case, so omission-by-brevity is the live hypothesis for the 75
# failures that survive the refine stage. EVALUATION.md 8.9.
# Must be a ChatPromptTemplate, not a str: the router calls .format_prompt().
ENUMERATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You answer questions about a specific textbook using only the supplied context. "
        "Identify every distinct point the question asks for, then state each one explicitly. "
        "Cover every part of the question. Use the context's own terminology and notation. "
        "Do not merge two separate facts into one sentence. Do not add material the context "
        "does not support. Be complete rather than brief."
    )),
    ("human", "Question: {question}\n\nContext:\n{refined_context}"),
])


def project_cost_inr(n_generations: int, top_k: int, arm: str = "") -> dict[str, Any]:
    """Project spend from measured per-case token usage.

    The base basis is the refine+generate path. Two arm classes are corrected
    with factors calibrated from the 2026-09-26 runs, because projecting them at
    the base rate over-prices a no-refine arm and under-prices a verbose prompt:
      _norefine : prompt x0.796, completion x0.510 (measured at k=20: 3,973p +
                  104c per generation versus 4,991p + 204c; one LLM call, not two)
      _enumerate: completion x1.196 (measured at k=20 with refine: 10,728c over
                  44 generations = 244c versus 204c)
    The no-refine factor is calibrated at k=20 only and is an approximation at
    other depths; the printed basis makes that visible rather than hiding it.
    """
    per_case_prompt = MEASURED_PROMPT_TOKENS_AT_TOP10 + (top_k - 10) * MEASURED_TOKENS_PER_CHUNK
    per_case_completion = MEASURED_COMPLETION_TOKENS
    adjustments = []
    if "_norefine" in arm:
        per_case_prompt *= 0.796
        per_case_completion *= 0.510
        adjustments.append("norefine prompt x0.796, completion x0.510")
    if "_enumerate" in arm:
        per_case_completion *= 1.196
        adjustments.append("enumerate completion x1.196")
    prompt = n_generations * per_case_prompt
    completion = n_generations * per_case_completion
    return {
        "n_generations": n_generations,
        "top_k": top_k,
        "per_generation_prompt": int(per_case_prompt),
        "per_generation_completion": int(per_case_completion),
        "adjustments": adjustments or ["none (refine + base prompt)"],
        "prompt_tokens": int(prompt),
        "completion_tokens": int(completion),
        "prompt_inr": round(prompt * PROMPT_INR_PER_TOKEN, 2),
        "completion_inr": round(completion * COMPLETION_INR_PER_TOKEN, 2),
        "total_inr": round(
            prompt * PROMPT_INR_PER_TOKEN + completion * COMPLETION_INR_PER_TOKEN, 2
        ),
    }
REFUSAL_TEXT = (
    "I can't answer this from the provided sources. The specific value or comparison this "
    "question asks for is not present in the retrieved material, so any answer would be a guess."
)

from abstention_gate import terminal_refusal  # noqa: E402
from fact_recall_decomposed import anchor_query, fact_query, hybrid_order  # noqa: E402
from final_answer_benchmark import fact_proxy, run_arm  # noqa: E402
from provenance import provenance  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_union(*groups: list[Any]) -> list[Any]:
    from retrieval import get_doc_hash

    seen: set[str] = set()
    output: list[Any] = []
    for group in groups:
        for doc in group:
            key = get_doc_hash(doc)
            if key in seen:
                continue
            seen.add(key)
            output.append(doc)
    return output


def interleave(groups: list[list[Any]], limit: int) -> list[Any]:
    from retrieval import get_doc_hash

    seen: set[str] = set()
    output: list[Any] = []
    depth = max((len(group) for group in groups), default=0)
    for rank in range(depth):
        for group in groups:
            if rank >= len(group):
                continue
            doc = group[rank]
            key = get_doc_hash(doc)
            if key in seen:
                continue
            seen.add(key)
            output.append(doc)
            if len(output) >= limit:
                return output
    return output


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["KSTATE_STAGE_CACHE"] = "0"
    os.environ["STAGE_REFINEMENT_MODEL"] = args.model
    os.environ["STAGE_FINAL_MODEL"] = args.model

    from graph import all_chunks, hybrid_retriever, refine, generate, router
    import graph as graph_module

    effective_max_refined_chars = getattr(graph_module.config, "max_refined_chars", 16000)
    if args.max_refined_chars:
        previous = effective_max_refined_chars
        effective_max_refined_chars = args.max_refined_chars
        graph_module.config.max_refined_chars = args.max_refined_chars
        print(
            f"max_refined_chars overridden {previous} -> {args.max_refined_chars} "
            "for this run only",
            flush=True,
        )
    import graph as graph_module
    from retrieval import get_doc_hash

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    questions = {row["id"]: row for row in data["questions"]}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_facts = {row["case_id"]: row["required_facts"] for row in manifest["cases"]}
    triage_path = Path(args.triage).resolve()
    triage = json.loads(triage_path.read_text(encoding="utf-8"))
    triage_by_cid = {row["cid"]: row for row in triage["rows"]}

    current = provenance()
    expected = triage.get("provenance", {}).get("index_fingerprint") or {}
    fingerprint_match = bool(expected) and all(
        current["index_fingerprint"].get(name) == digest_value
        for name, digest_value in expected.items()
    )
    if not fingerprint_match and not args.allow_stale_triage:
        raise SystemExit(
            "triage capture index fingerprint does not match the current index; re-run "
            "triage_router_benchmark.py or pass --allow-stale-triage"
        )

    chunk_id_by_hash = {
        get_doc_hash(doc): graph_module.vector_store.index_to_docstore_id.get(index, "")
        for index, doc in enumerate(all_chunks)
        if index in graph_module.vector_store.index_to_docstore_id
    }

    wanted = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None

    # --- Cost preflight -----------------------------------------------------
    # Runs before any generation call. Refuses to start when the projection
    # exceeds the operator's ceiling, because these are real credits and a
    # partial run that silently degrades is worse than no run.
    if args.dry_run:
        target_qids = sorted(questions) if wanted is None else [q for q in sorted(questions) if q in wanted]
    else:
        target_qids = sorted(questions) if wanted is None else [q for q in sorted(questions) if q in wanted]
    n_refused = sum(
        1
        for qid in target_qids
        if qid in triage_by_cid
        and terminal_refusal(triage_by_cid[qid], enforce_zero_coverage=args.enforce_zero_coverage)[0]
    )
    n_answerable = len(target_qids) - n_refused
    if args.arms:
        planned_arms = [name.strip() for name in args.arms.split(",") if name.strip()]
    else:
        planned_arms = ["baseline", "prioritized", "corrective_prioritized"]
    projection = project_cost_inr(
        n_answerable * len(planned_arms), args.top_k or TOP_K,
        planned_arms[0] if planned_arms else "",
    )
    projection.update({
        "cases_selected": len(target_qids),
        "cases_answerable": n_answerable,
        "cases_refused_without_generation": n_refused,
        "arms": planned_arms,
        "max_cost_inr": args.max_cost_inr,
    })
    print(
        f"COST PREFLIGHT: {projection['n_generations']} generations "
        f"({n_answerable} answerable x {len(planned_arms)} arms, {n_refused} refused with no call), "
        f"top_k={projection['top_k']} -> "
        f"{projection['prompt_tokens']:,} prompt + {projection['completion_tokens']:,} completion "
        f"= INR {projection['total_inr']:.2f} (ceiling INR {args.max_cost_inr:.2f}) "
        f"[basis {projection['per_generation_prompt']}p+{projection['per_generation_completion']}c"
        f"; adjustments: {', '.join(projection['adjustments'])}]",
        flush=True,
    )
    if not args.dry_run and projection["total_inr"] > args.max_cost_inr:
        raise SystemExit(
            f"REFUSING TO START: projected INR {projection['total_inr']:.2f} exceeds the "
            f"ceiling of INR {args.max_cost_inr:.2f}. Raise --max-cost-inr to authorise it, "
            f"or reduce --arms / --only / --top-k."
        )

    cases: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, qid in enumerate(sorted(questions), 1):
        if wanted and qid not in wanted:
            continue
        question = questions[qid]
        statements = list(question.get("required_facts") or [])
        fact_records = []
        for index, statement in enumerate(statements):
            record = {"statement": statement, "gold_anchors": []}
            stored = manifest_facts.get(qid) or []
            if index < len(stored) and stored[index].get("statement") == statement:
                record["gold_anchors"] = stored[index].get("gold_anchors") or []
            fact_records.append(record)
        facts = statements
        top_k = args.top_k or TOP_K
        per_fact_k = max(PER_FACT_K, top_k)
        base_docs = hybrid_retriever.hybrid_search(question["question"], k=top_k)[:top_k]
        fact_docs = [
            hybrid_retriever.hybrid_search(fact_query(question, fact), k=per_fact_k)[:per_fact_k]
            for fact in fact_records
        ]
        prioritized_docs = hybrid_order(fact_docs, base_docs, top_k)
        gate = triage_by_cid.get(qid)
        if gate is None:
            raise SystemExit(f"no triage row for {qid}; the gate is mandatory")
        refuse, refusal_reason = terminal_refusal(
            gate, enforce_zero_coverage=args.enforce_zero_coverage
        )
        missing = list(gate.get("missing_facets") or [])
        corrective_query = (
            f"{question['question']} -- " + " ".join(missing) if missing else question["question"]
        )
        corrective_docs = hybrid_retriever.hybrid_search(corrective_query, k=top_k)[:top_k]
        corrective_fact_docs = [
            hybrid_retriever.hybrid_search(fact_query({"question": corrective_query}, fact), k=per_fact_k)[:per_fact_k]
            for fact in fact_records
        ]
        anchor_fact_docs = [
            hybrid_retriever.hybrid_search(anchor_query(question, fact), k=per_fact_k)[:per_fact_k]
            for fact in fact_records
        ]
        corrective_anchor_docs = [
            hybrid_retriever.hybrid_search(anchor_query({"question": corrective_query}, fact), k=per_fact_k)[:per_fact_k]
            for fact in fact_records
        ]
        arm_docs_all = {
            "baseline": base_docs,
            "prioritized": prioritized_docs,
            "corrective_prioritized": hybrid_order(corrective_fact_docs, corrective_docs, top_k),
            "anchor_prioritized": hybrid_order(anchor_fact_docs, base_docs, top_k),
            "anchor_corrective_prioritized": hybrid_order(corrective_anchor_docs, corrective_docs, top_k),
            # Generator-side variants. Both reuse the corrective_prioritized
            # document ordering so they differ from it in exactly one respect.
            "corrective_prioritized_norefine": hybrid_order(corrective_fact_docs, corrective_docs, top_k),
            "corrective_prioritized_enumerate": hybrid_order(corrective_fact_docs, corrective_docs, top_k),
            "corrective_prioritized_norefine_enumerate": hybrid_order(
                corrective_fact_docs, corrective_docs, top_k
            ),
        }
        if args.arms:
            selected = [name.strip() for name in args.arms.split(",") if name.strip()]
            unknown = [name for name in selected if name not in arm_docs_all]
            if unknown:
                raise SystemExit(f"unknown arm(s): {unknown}; available {list(arm_docs_all)}")
            arm_docs = {name: arm_docs_all[name] for name in selected}
        else:
            arm_docs = arm_docs_all
        decision = gate.get("decision")
        row: dict[str, Any] = {
            "case_id": qid,
            "category": question.get("category"),
            "answerability": question.get("answerability"),
            "required_facts": facts,
            "reference_answer": question.get("reference_answer", ""),
            "gate": {
                "decision": decision,
                "rule": gate.get("rule"),
                "classification": gate.get("classification"),
                "coverage": gate.get("coverage"),
                "missing_facets": missing,
                "corrective_query": corrective_query,
                "terminal_refusal": refuse,
                "refusal_reason": refusal_reason,
            },
            "answers": {},
        }
        for arm, docs in arm_docs.items():
            if args.dry_run:
                row["answers"][arm] = {
                    "arm": arm,
                    "gate_blocked": bool(refuse),
                    "gate_decision": decision,
                    "refusal_reason": refusal_reason,
                    "n_chunks": len(docs),
                    "answer": "",
                    "refused": bool(refuse),
                    "generation_calls": 0,
                    "quality_eligible": False,
                    "error": "",
                    "latency_s": 0.0,
                    "usage": {"prompt": 0, "completion": 0, "total": 0},
                    "candidate_ids": [chunk_id_by_hash.get(get_doc_hash(doc), "") for doc in docs],
                }
                continue
            if refuse:
                row["answers"][arm] = {
                    "arm": arm,
                    "gate_blocked": True,
                    "gate_decision": decision,
                    "refusal_reason": refusal_reason,
                    "n_chunks": len(docs),
                    "answer": REFUSAL_TEXT,
                    "refused": True,
                    "generation_calls": 0,
                    "quality_eligible": True,
                    "error": "",
                    "latency_s": 0.0,
                    "usage": {"prompt": 0, "completion": 0, "total": 0},
                    "candidate_ids": [chunk_id_by_hash.get(get_doc_hash(doc), "") for doc in docs],
                }
                continue
            if decision == "RETRY_LOCAL" and arm in ("baseline", "prioritized"):
                arm_docs_used = stable_union(docs, corrective_docs)[: top_k + 5]
            else:
                arm_docs_used = docs
            result = await run_arm(
                graph_module,
                question["question"],
                list(arm_docs_used),
                arm,
                skip_refine="_norefine" in arm,
                answer_prompt_override=(ENUMERATE_PROMPT if "_enumerate" in arm else None),
            )
            # Fail fast on a cumulative-budget 402. The refine node degrades to a
            # truncated context and the run continues, which previously cost 11
            # answers silently before anyone noticed. Real credits: stop instead.
            for err in result.get("provider_errors") or []:
                message = str(err.get("message", ""))
                if "402" in message or "insufficient_quota" in message:
                    raise SystemExit(
                        "ABORTING: provider reported HTTP 402 insufficient_quota "
                        f"(stage={err.get('stage')}). The run is incomplete and was not "
                        "written as if it were complete. Re-run after the budget resets; "
                        "shard with --only to spread the cost."
                    )
            result["gate_blocked"] = False
            result["gate_decision"] = decision
            result["refused"] = False
            result["generation_calls"] = 1
            result["candidate_ids"] = [chunk_id_by_hash.get(get_doc_hash(doc), "") for doc in arm_docs_used]
            result["fact_proxy"] = (
                fact_proxy(result["answer"], facts) if result["quality_eligible"] else None
            )
            row["answers"][arm] = result
            print(
                f"[{qid}] {arm} gate={decision} n={len(arm_docs_used)} "
                f"answer={result['answer'][:90]!r} error={result['error']}",
                flush=True,
            )
            if args.pace > 0:
                await asyncio.sleep(args.pace)
        cases.append(row)
        if (index % 10) == 0:
            print(f"  ...{index} cases processed, {round(time.perf_counter() - started, 1)}s", flush=True)

    return {
        "meta": {
            "mode": "gated_final_answer_benchmark",
            "model": args.model,
            "pace_seconds": args.pace,
            "top_k": args.top_k or TOP_K,
            "max_refined_chars": effective_max_refined_chars,
            "per_fact_k": max(PER_FACT_K, args.top_k or TOP_K),
            "arms": list(arm_docs.keys()),
            "cost_projection": projection,
            "gate_capture": str(triage_path.relative_to(ROOT)).replace("\\", "/"),
            "gate_capture_sha256": digest(triage_path),
            "gate_fingerprint_match": fingerprint_match,
            "refusal_is_model_independent": True,
            "terminal_refusal_rule": "evaluation/suite/abstention_gate.py (router unchanged; port requires owner sign-off)",
            "web_enabled": False,
            "stage_cache": False,
            "n_cases": len(cases),
            "provenance": current,
        },
        "cases": cases,
    }


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    cases = result["cases"]
    summary: dict[str, Any] = {
        "n_cases": len(cases),
        "n_answerable": sum(case["answerability"] == "answerable" for case in cases),
        "n_unanswerable": sum(case["answerability"] == "unanswerable" for case in cases),
        "by_arm": {},
    }
    for arm in result["meta"]["arms"]:
        answers = [case["answers"][arm] for case in cases if arm in case["answers"]]
        unanswerable = [
            case for case in cases
            if case["answerability"] == "unanswerable" and arm in case["answers"]
        ]
        proxies = [a["fact_proxy"]["mean_coverage"] for a in answers if a.get("fact_proxy")]
        latencies = [a["latency_s"] for a in answers]
        summary["by_arm"][arm] = {
            "answers": len(answers),
            "generation_calls": sum(a.get("generation_calls", 0) for a in answers),
            "gate_blocked": sum(bool(a.get("gate_blocked")) for a in answers),
            "quality_eligible": sum(bool(a.get("quality_eligible")) for a in answers),
            "errors": sum(1 for a in answers if a.get("error")),
            "generation_fallbacks": sum(bool(a.get("generation_fallback")) for a in answers),
            "provider_error_responses": sum(1 for a in answers if a.get("provider_errors")),
            "mean_fact_proxy": round(sum(proxies) / len(proxies), 4) if proxies else None,
            "mean_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "unanswerable_total": len(unanswerable),
            "unanswerable_refused": sum(bool(case["answers"][arm].get("refused")) for case in unanswerable),
        }
    refusals = [
        {"case_id": case["case_id"], "answerability": case["answerability"], **case["gate"]}
        for case in cases
        if case["gate"].get("terminal_refusal")
    ]
    summary["terminal_refusals"] = {
        "count": len(refusals),
        "by_answerability": {
            label: sum(1 for row in refusals if row["answerability"] == label)
            for label in ("answerable", "unanswerable")
        },
        "reasons": sorted({row["refusal_reason"].split(":")[0] for row in refusals}),
        "cases": [row["case_id"] for row in refusals],
    }
    summary["unanswerable_refusal_rate"] = {
        arm: round(
            sum(bool(case["answers"][arm].get("refused")) for case in cases if case["answerability"] == "unanswerable")
            / max(1, sum(1 for case in cases if case["answerability"] == "unanswerable")),
            4,
        )
        for arm in result["meta"]["arms"]
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--model", default="aicredits:openai/gpt-4o-mini")
    parser.add_argument("--pace", type=float, default=0.0)
    parser.add_argument("--triage", default=str(TRIAGE))
    parser.add_argument("--arms", default="")
    parser.add_argument("--max-cost-inr", type=float, default=DEFAULT_MAX_COST_INR,
                        help="refuse to start if projected spend exceeds this many INR")
    parser.add_argument("--top-k", type=int, default=0, help="override the context budget in chunks (default 10)")
    parser.add_argument("--max-refined-chars", type=int, default=0,
                        help="override config.max_refined_chars for this run. config.py is "
                             "gitignored, so the effective value is recorded in the run meta.")
    parser.add_argument("--dry-run", action="store_true", help="build contexts and gate decisions, make no LLM calls")
    parser.add_argument("--enforce-zero-coverage", action="store_true")
    parser.add_argument("--allow-stale-triage", action="store_true")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    result = asyncio.run(run_benchmark(args))
    result["summary"] = summarize(result)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
