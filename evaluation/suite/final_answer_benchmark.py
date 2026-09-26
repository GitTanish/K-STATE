"""D-048e: final-answer benchmark for baseline, replacement, and union contexts.

Evaluation-only. Uses frozen D-048d candidate construction, disables web search,
and invokes the unchanged production refine and generate nodes as functions.
The generated answers are preserved for arm-blind adjudication. The automatic
fact-overlap score is explicitly a proxy, not a correctness judgment.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
UNION_CAPTURE = ROOT / "evaluation" / "results" / "retry_local_union_guard_2026-09-22.json"
ATTRIBUTION_CAPTURE = ROOT / "evaluation" / "results" / "retry_local_evidence_attribution_2026-09-22.json"
OUTPUT = ROOT / "evaluation" / "results" / "final_answer_union_benchmark_2026-09-22.json"
TOP_K = 10


def load_questions() -> Dict[str, Dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return {q["id"]: q for q in data.get("questions", [])}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_fingerprint() -> Dict[str, str]:
    paths = {
        "chunks": ROOT / "chunks.pkl",
        "bm25": ROOT / "bm25_index.pkl",
        "faiss": ROOT / "faiss_index" / "index.faiss",
    }
    return {name: file_sha256(path) for name, path in paths.items() if path.exists()}


def squash(text: str) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def fact_proxy(answer: str, facts: List[str]) -> Dict[str, Any]:
    answer_tokens = set(re.findall(r"[a-z0-9]+", str(answer or "").lower()))
    per_fact = []
    for fact in facts:
        tokens = [
            squash(token) for token in re.findall(r"[A-Za-z0-9]+", str(fact))
            if len(squash(token)) >= 4
        ]
        present = [token for token in tokens if token in answer_tokens]
        per_fact.append({
            "fact": fact,
            "token_count": len(tokens),
            "token_hits": len(present),
            "coverage": round(len(present) / len(tokens), 4) if tokens else 0.0,
        })
    return {
        "per_fact": per_fact,
        "mean_coverage": round(
            sum(item["coverage"] for item in per_fact) / len(per_fact), 4
        ) if per_fact else 0.0,
    }


def usage_snapshot(router: Any) -> Dict[str, int]:
    return dict(getattr(router, "_token_usage", {"prompt": 0, "completion": 0, "total": 0}))


def usage_delta(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
    return {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in ("prompt", "completion", "total")}


async def run_arm(
    graph_module: Any,
    question: str,
    docs: List[Any],
    arm: str,
    skip_refine: bool = False,
    answer_prompt_override: Any = None,
) -> Dict[str, Any]:
    before = usage_snapshot(graph_module.router)
    provider_errors = []
    original_invoke = graph_module.router.ainvoke_prompt
    original_stream = graph_module.router.astream_text

    async def invoke_probe(*args, **kwargs):
        try:
            return await original_invoke(*args, **kwargs)
        except Exception as exc:
            provider_errors.append({
                "method": "ainvoke_prompt",
                "stage": getattr(args[0], "name", "") if args else "",
                "type": type(exc).__name__,
                "message": str(exc),
            })
            raise

    async def stream_probe(*args, **kwargs):
        try:
            async for item in original_stream(*args, **kwargs):
                yield item
        except Exception as exc:
            provider_errors.append({
                "method": "astream_text",
                "stage": getattr(args[0], "name", "") if args else "",
                "type": type(exc).__name__,
                "message": str(exc),
            })
            raise

    graph_module.router.ainvoke_prompt = invoke_probe
    graph_module.router.astream_text = stream_probe
    t0 = time.perf_counter()
    state = {
        "question": question,
        "good_docs": docs,
        "web_docs": [],
        "agentic_context": "",
    }
    error = ""
    refined_context = ""
    answer = ""
    try:
        if skip_refine:
            # The refine stage compresses the retrieved context to a median of 6%
            # of its original length, and 19 of 94 failed facts were present in
            # the raw context but gone from refined_context before generate ran.
            # Feeding the raw context bypasses that lossy hop. EVALUATION.md 8.9.
            cap = getattr(graph_module.config, "max_refined_chars", 16000)
            joined = "\n\n".join(str(d.page_content) for d in docs)
            refined_state = {**state, "refined_context": joined[:cap]}
        else:
            refined_state = await graph_module.refine(state, {})
        refined_context = str(refined_state.get("refined_context", ""))
        if answer_prompt_override is not None:
            from policy import Stage  # noqa: PLC0415

            pieces: List[str] = []
            async for piece in graph_module.router.astream_text(
                Stage.FINAL,
                answer_prompt_override,
                {"question": question, "refined_context": refined_context},
                config={},
            ):
                pieces.append(piece)
            answer = "".join(pieces).strip()
        else:
            generated_state = await graph_module.generate(
                {**refined_state, "question": question}, {}
            )
            answer = str(generated_state.get("answer", ""))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        graph_module.router.ainvoke_prompt = original_invoke
        graph_module.router.astream_text = original_stream
    after = usage_snapshot(graph_module.router)
    result = {
        "arm": arm,
        "question": question,
        "n_chunks": len(docs),
        "context_sha256": hashlib.sha256(
            "\n\n".join(str(doc.page_content) for doc in docs).encode("utf-8")
        ).hexdigest(),
        "context": "\n\n".join(str(doc.page_content) for doc in docs),
        "refined_context": refined_context,
        "answer": answer,
        "generation_fallback": answer == "Generation error fallback channel triggered.",
        "provider_errors": provider_errors,
        "quality_eligible": not provider_errors and answer != "Generation error fallback channel triggered.",
        "error": error,
        "latency_s": round(time.perf_counter() - t0, 3),
        "usage": usage_delta(before, after),
    }
    return result


async def run_benchmark(
    only: str,
    pace: float,
    model: str,
    pace_scope: str,
    shard_index: int,
    shard_count: int,
) -> Dict[str, Any]:
    os.environ["KSTATE_STAGE_CACHE"] = "0"
    os.environ["STAGE_REFINEMENT_MODEL"] = model
    os.environ["STAGE_FINAL_MODEL"] = model

    from graph import all_chunks, hybrid_retriever, refine, generate, router
    from retrieval import get_doc_hash

    graph_module = sys.modules["graph"]
    questions = load_questions()
    union_data = json.loads(UNION_CAPTURE.read_text(encoding="utf-8"))
    attribution_data = json.loads(ATTRIBUTION_CAPTURE.read_text(encoding="utf-8"))
    current_fingerprint = index_fingerprint()
    expected_fingerprint = attribution_data.get("meta", {}).get("index_fingerprint", {})
    fingerprint_match = all(
        current_fingerprint.get(name) == details.get("sha256")
        for name, details in expected_fingerprint.items()
    )
    wanted = {item.strip() for item in only.split(",") if item.strip()} if only else None
    if shard_count < 1 or shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    cases = []
    id_by_pos = {
        int(pos): doc_id for pos, doc_id in graph_module.vector_store.index_to_docstore_id.items()
    }
    chunk_id_by_hash = {
        get_doc_hash(doc): id_by_pos[pos]
        for pos, doc in enumerate(all_chunks)
        if pos in id_by_pos
    }

    for source_index, source in enumerate(union_data["cases"]):
        if wanted and source["cid"] not in wanted:
            continue
        if source_index % shard_count != shard_index:
            continue
        q = questions[source["cid"]]
        question = q["question"]
        missing = list(source["missing_facets"])
        rewrite_query = source["queries"]["rewrite"]
        baseline_docs = hybrid_retriever.hybrid_search(question, k=TOP_K)
        rewrite_docs = hybrid_retriever.hybrid_search(rewrite_query, k=TOP_K)
        union_docs = []
        seen = set()
        for doc in baseline_docs + rewrite_docs:
            doc_hash = get_doc_hash(doc)
            if doc_hash in seen:
                continue
            seen.add(doc_hash)
            union_docs.append(doc)
        arms = {
            "baseline": baseline_docs,
            "replacement": rewrite_docs,
            "union": union_docs,
        }
        row = {
            "source_index": source_index,
            "cid": source["cid"],
            "category": q.get("category"),
            "difficulty": q.get("difficulty"),
            "answerable_expected": bool(q.get("answerability") == "answerable"),
            "required_facts": list(q.get("required_facts") or []),
            "reference_answer": q.get("reference_answer", ""),
            "missing_facets": missing,
            "candidate_ids": {
                arm: [chunk_id_by_hash.get(get_doc_hash(doc), "") for doc in docs]
                for arm, docs in arms.items()
            },
            "answers": {},
        }
        for arm, docs in arms.items():
            result = await run_arm(
                graph_module, question, list(docs), arm,
            )
            result["fact_proxy"] = (
                fact_proxy(result["answer"], row["required_facts"])
                if result["quality_eligible"] else None
            )
            row["answers"][arm] = result
            print(
                f"[{source['cid']}] {arm} n={len(docs)} "
                f"answer={result['answer'][:100]!r} error={result['error']}"
            )
            if pace > 0 and pace_scope == "arm":
                await asyncio.sleep(pace)
        cases.append(row)
        if pace > 0 and pace_scope == "case":
            await asyncio.sleep(pace)

    return {
        "meta": {
            "mode": "evaluation_only_final_answer_baseline_replacement_union",
            "model": model,
            "pace_seconds": pace,
            "pace_scope": pace_scope,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "web_enabled": False,
            "stage_cache": False,
            "pool": "D-050 jev RETRY_LOCAL",
            "n_cases": len(cases),
            "arms": ["baseline", "replacement", "union"],
            "index_fingerprint": current_fingerprint,
            "attribution_fingerprint_match": fingerprint_match,
            "scoring": "fact_proxy is lexical coverage only; correctness requires arm-blind adjudication",
        },
        "cases": cases,
    }


def aggregate_results(paths: List[str], output: Path) -> None:
    if not paths:
        raise ValueError("at least one shard file is required")
    loaded = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    reference_meta = loaded[0]["meta"]
    for data in loaded[1:]:
        for key in ("model", "pool", "index_fingerprint", "web_enabled", "stage_cache"):
            if data["meta"].get(key) != reference_meta.get(key):
                raise ValueError(f"shard metadata mismatch: {key}")
    by_cid = {}
    for data in loaded:
        for case in data["cases"]:
            cid = case["cid"]
            if cid in by_cid:
                raise ValueError(f"duplicate case across shards: {cid}")
            by_cid[cid] = case
    cases = sorted(by_cid.values(), key=lambda case: case.get("source_index", 0))
    aggregate_meta = dict(reference_meta)
    aggregate_meta.pop("shard_index", None)
    aggregate_meta["shard_count"] = None
    aggregate_meta["aggregated_shard_files"] = [str(Path(path)) for path in paths]
    aggregate_meta["n_cases"] = len(cases)
    output.write_text(json.dumps({"meta": aggregate_meta, "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Aggregated {len(cases)} cases into {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--pace", type=float, default=0.0)
    parser.add_argument("--model", default="aicredits:openai/gpt-4o-mini")
    parser.add_argument("--pace-scope", choices=("case", "arm"), default="case")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--shard-files", nargs="*", default=[])
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if args.aggregate:
        if not args.output:
            parser.error("--aggregate requires --output")
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        aggregate_results(args.shard_files, output)
        return
    if args.shard_count > 1 and not args.output:
        model_slug = args.model.replace(":", "-").replace("/", "-")
        output = ROOT / "evaluation" / "results" / f"final_answer_union_benchmark_{model_slug}_shard-{args.shard_index}-of-{args.shard_count}.json"
    else:
        output = Path(args.output) if args.output else OUTPUT
    if not output.is_absolute():
        output = ROOT / output
    result = asyncio.run(run_benchmark(
        args.only,
        args.pace,
        args.model,
        args.pace_scope,
        args.shard_index,
        args.shard_count,
    ))
    output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {output}")
    errors = [
        (case["cid"], arm, answer["error"])
        for case in result["cases"]
        for arm, answer in case["answers"].items()
        if answer["error"]
    ]
    print(f"generation errors: {len(errors)}")
    fallbacks = [
        (case["cid"], arm)
        for case in result["cases"]
        for arm, answer in case["answers"].items()
        if answer.get("generation_fallback")
    ]
    print(f"generation fallbacks: {len(fallbacks)} {fallbacks}")
    provider_errors = [
        (case["cid"], arm, answer.get("provider_errors", []))
        for case in result["cases"]
        for arm, answer in case["answers"].items()
        if answer.get("provider_errors")
    ]
    eligible = sum(
        answer.get("quality_eligible", False)
        for case in result["cases"]
        for answer in case["answers"].values()
    )
    total_answers = sum(len(case["answers"]) for case in result["cases"])
    print(f"provider-error responses: {len(provider_errors)} {provider_errors}")
    print(f"quality-eligible responses: {eligible}/{total_answers}")
    print("fact_proxy is not final-answer correctness; arm-blind adjudication remains required")
    if args.require_clean and eligible != total_answers:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
