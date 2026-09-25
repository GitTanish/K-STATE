"""Retrieval-only Problem 2 ablations with Jev grading and no generation."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

CAPTURE = ROOT / "evaluation" / "results" / "books_v2_triage_jev_2026-09-22_19-48-15.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUTPUT = ROOT / "evaluation" / "results" / "retrieval_only_ablation_2026-09-22.json"
POOL_SIZES = (10, 20, 40)

from triage_router import (  # noqa: E402
    aggregate_triage,
    build_facet_questions,
    compute_deterministic_signals,
    facet_asserts_absence,
    format_state,
    token_relatedness,
)
from jev_adapter import JevClient  # noqa: E402
from graph import all_chunks, hybrid_retriever, vector_store  # noqa: E402
from retrieval import get_doc_hash  # noqa: E402


def load_questions() -> Dict[str, Dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return {q["id"]: q for q in data.get("questions", [])}


def build_chunk_id_map() -> Dict[str, str]:
    if not hasattr(build_chunk_id_map, "cache"):
        id_by_pos = {
            int(pos): doc_id for pos, doc_id in vector_store.index_to_docstore_id.items()
        }
        build_chunk_id_map.cache = {
            get_doc_hash(doc): id_by_pos[pos]
            for pos, doc in enumerate(all_chunks)
            if pos in id_by_pos
        }
    return build_chunk_id_map.cache


def retrieve_trace(
    query: str,
    k: int,
    facets: List[str],
    cid_map: Dict[str, str],
) -> Tuple[Dict[str, Any], List[Any]]:
    dense_results = vector_store.similarity_search_with_score(query, k=k)
    sparse_scores = hybrid_retriever.bm25.get_scores(hybrid_retriever._tokenize(query))
    sparse_results = sorted(
        enumerate(sparse_scores), key=lambda item: item[1], reverse=True
    )[:k]
    dense_ranks = {
        get_doc_hash(doc): rank for rank, (doc, _) in enumerate(dense_results)
    }
    sparse_ranks = {
        get_doc_hash(hybrid_retriever.chunks[index]): rank
        for rank, (index, _) in enumerate(sparse_results)
    }
    rrf_scores: Dict[str, float] = {}
    for chunk_hash, rank in dense_ranks.items():
        rrf_scores[chunk_hash] = rrf_scores.get(chunk_hash, 0.0) + 1.0 / (60 + rank + 1)
    for chunk_hash, rank in sparse_ranks.items():
        rrf_scores[chunk_hash] = rrf_scores.get(chunk_hash, 0.0) + 1.0 / (60 + rank + 1)
    docs = hybrid_retriever.hybrid_search(query, k=k)
    candidates = []
    for rank, doc in enumerate(docs):
        text = str(getattr(doc, "page_content", "") or "")
        chunk_hash = get_doc_hash(doc)
        candidates.append({
            "rank": rank,
            "chunk_id": cid_map.get(chunk_hash, f"hash:{chunk_hash}"),
            "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "content_chars": len(text),
            "metadata": {
                str(key): str(value)
                for key, value in dict(getattr(doc, "metadata", {}) or {}).items()
            },
            "dense_rank": dense_ranks.get(chunk_hash),
            "bm25_rank": sparse_ranks.get(chunk_hash),
            "rrf_score": round(rrf_scores.get(chunk_hash, 0.0), 8),
            "facet_lexical_coverage": {
                facet: round(token_relatedness(facet, text), 4)
                for facet in facets
            },
        })
    best_facets = {}
    for facet in facets:
        values = [candidate["facet_lexical_coverage"][facet] for candidate in candidates]
        best = max(values) if values else 0.0
        best_facets[facet] = {
            "max": best,
            "best_ranks": [
                candidate["rank"] for candidate in candidates
                if candidate["facet_lexical_coverage"][facet] == best
            ],
        }
    return {
        "query": query,
        "k": k,
        "candidates": candidates,
        "best_facet_lexical": best_facets,
    }, docs


def stable_union(*doc_groups: List[Any]) -> List[Any]:
    seen = set()
    output = []
    for docs in doc_groups:
        for doc in docs:
            doc_hash = get_doc_hash(doc)
            if doc_hash in seen:
                continue
            seen.add(doc_hash)
            output.append(doc)
    return output


def trace_union(name: str, docs: List[Any], facets: List[str], cid_map: Dict[str, str]) -> Dict[str, Any]:
    candidates = []
    for rank, doc in enumerate(docs):
        text = str(getattr(doc, "page_content", "") or "")
        doc_hash = get_doc_hash(doc)
        candidates.append({
            "rank": rank,
            "chunk_id": cid_map.get(doc_hash, f"hash:{doc_hash}"),
            "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "content_chars": len(text),
            "metadata": {
                str(key): str(value)
                for key, value in dict(getattr(doc, "metadata", {}) or {}).items()
            },
            "facet_lexical_coverage": {
                facet: round(token_relatedness(facet, text), 4)
                for facet in facets
            },
        })
    best_facets = {}
    for facet in facets:
        values = [candidate["facet_lexical_coverage"][facet] for candidate in candidates]
        best = max(values) if values else 0.0
        best_facets[facet] = {
            "max": best,
            "best_ranks": [
                candidate["rank"] for candidate in candidates
                if candidate["facet_lexical_coverage"][facet] == best
            ],
        }
    return {"name": name, "k": len(docs), "candidates": candidates, "best_facet_lexical": best_facets}


def gold_ranks(trace: Dict[str, Any], gold_ids: List[str]) -> Dict[str, int]:
    ranks = {candidate["chunk_id"]: candidate["rank"] for candidate in trace["candidates"]}
    return {chunk_id: ranks[chunk_id] for chunk_id in gold_ids if chunk_id in ranks}


def grade_docs(
    client: JevClient,
    question: str,
    facets: List[str],
    missing: List[str],
    docs: List[Any],
    label: str,
) -> Dict[str, Any]:
    chunks = [str(getattr(doc, "page_content", "") or "") for doc in docs]
    t0 = time.perf_counter()
    result = client.call(
        state=format_state(question, chunks),
        questions=build_facet_questions(facets),
    )
    if not result.ok:
        return {
            "label": label,
            "error": result.api_failure or result.parsing_failure or "jev failed",
            "latency_s": round(time.perf_counter() - t0, 3),
            "jev_meta": result.meta.to_dict(),
        }
    raw_answers = result.response_json.get("answers", {})
    diag = aggregate_triage(
        raw_answers,
        facets,
        compute_deterministic_signals(chunks, question=question, gold_chunk_ids=[]),
    )
    statuses = {facet.facet_text: facet.status for facet in diag.per_facet}
    recovered = [
        facet for facet in missing
        if statuses.get(facet) == "SUPPORTED"
    ]
    return {
        "label": label,
        "n_chunks": len(docs),
        "decision": diag.decision,
        "rule": diag.rule,
        "coverage": round(diag.coverage, 4),
        "classification": diag.classification,
        "answerable_label": diag.answerable_label,
        "recovered_missing": recovered,
        "still_missing": [facet for facet in missing if facet not in recovered],
        "facet_statuses": statuses,
        "raw_answers": raw_answers,
        "jev_meta": result.meta.to_dict(),
        "latency_s": round(time.perf_counter() - t0, 3),
    }


def guard(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    if baseline.get("error") or candidate.get("error"):
        return {"passed": False, "reason": "grade_error", "accepted": "baseline"}
    baseline_statuses = baseline.get("facet_statuses", {})
    candidate_statuses = candidate.get("facet_statuses", {})
    lost = [
        facet for facet, status in baseline_statuses.items()
        if status == "SUPPORTED" and candidate_statuses.get(facet) != "SUPPORTED"
    ]
    coverage_regressed = float(candidate.get("coverage", 0.0)) < float(baseline.get("coverage", 0.0))
    passed = not lost and not coverage_regressed
    return {
        "passed": passed,
        "reason": "ok" if passed else "non_regression",
        "lost_supported_facets": lost,
        "coverage_regressed": coverage_regressed,
        "accepted": "candidate" if passed else "baseline",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    output_path = Path(args.output)
    source = json.loads(CAPTURE.read_text(encoding="utf-8"))
    questions = load_questions()
    wanted = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None
    client = JevClient()
    cid_map = build_chunk_id_map()
    cases = []
    for row in source["rows"]:
        if row["decision"] != "RETRY_LOCAL":
            continue
        cid = row["cid"]
        if wanted and cid not in wanted:
            continue
        q = questions[cid]
        question = q["question"]
        facets = list(q.get("required_facts") or [])
        missing = [
            facet["facet_text"] for facet in row.get("per_facet", [])
            if facet.get("status") in ("MISSING", "CONTRADICTED", "PARTIAL")
        ]
        corrective_query = f"{question} -- " + " ".join(missing) if missing else question
        provenance: Dict[str, Any] = {}
        docs_by_arm: Dict[str, List[Any]] = {}
        for k in POOL_SIZES:
            for name, query in (("baseline", question), ("corrective", corrective_query)):
                trace, docs = retrieve_trace(query, k, facets, cid_map)
                provenance[f"{name}_k{k}"] = trace
                docs_by_arm[f"{name}_k{k}"] = docs
        facet_traces = []
        facet_docs = []
        for index, facet in enumerate(missing):
            query = f"{question} -- {facet}"
            trace, docs = retrieve_trace(query, 10, facets, cid_map)
            facet_traces.append({"facet": facet, "query": query, "trace": trace})
            facet_docs.append(docs)
        union10 = stable_union(docs_by_arm["baseline_k10"], docs_by_arm["corrective_k10"])
        union20 = stable_union(docs_by_arm["baseline_k20"], docs_by_arm["corrective_k20"])
        facet_union = stable_union(docs_by_arm["baseline_k10"], *facet_docs)
        unions = {
            "union10": trace_union("union10", union10, facets, cid_map),
            "union20": trace_union("union20", union20, facets, cid_map),
            "facet_union": trace_union("facet_union", facet_union, facets, cid_map),
        }
        gold_ids = list(q.get("gold_chunk_ids") or [])
        gold = {
            name: gold_ranks(trace, gold_ids)
            for name, trace in {
                "baseline_k10": provenance["baseline_k10"],
                "corrective_k10": provenance["corrective_k10"],
                "baseline_k20": provenance["baseline_k20"],
                "corrective_k20": provenance["corrective_k20"],
                "baseline_k40": provenance["baseline_k40"],
                "corrective_k40": provenance["corrective_k40"],
                "union10": unions["union10"],
                "union20": unions["union20"],
                "facet_union": unions["facet_union"],
            }.items()
        }
        grades = {
            "baseline10": grade_docs(client, question, facets, missing, docs_by_arm["baseline_k10"], "baseline10"),
            "corrective10": grade_docs(client, question, facets, missing, docs_by_arm["corrective_k10"], "corrective10"),
            "union10": grade_docs(client, question, facets, missing, union10, "union10"),
            "baseline20": grade_docs(client, question, facets, missing, docs_by_arm["baseline_k20"], "baseline20"),
            "corrective20": grade_docs(client, question, facets, missing, docs_by_arm["corrective_k20"], "corrective20"),
            "union20": grade_docs(client, question, facets, missing, union20, "union20"),
            "facet_union": grade_docs(client, question, facets, missing, facet_union, "facet_union"),
        }
        guards = {
            "union10": guard(grades["baseline10"], grades["union10"]),
            "union20": guard(grades["baseline20"], grades["union20"]),
            "facet_union": guard(grades["baseline10"], grades["facet_union"]),
        }
        cases.append({
            "cid": cid,
            "answerable_expected": bool(q.get("answerability") == "answerable"),
            "category": q.get("category"),
            "missing_facets": missing,
            "absence_missing": [facet for facet in missing if facet_asserts_absence(facet)],
            "queries": {"baseline": question, "corrective": corrective_query, "facet_specific": [item["query"] for item in facet_traces]},
            "gold_ids_count": len(gold_ids),
            "provenance": provenance,
            "facet_query_provenance": facet_traces,
            "unions": unions,
            "gold_ranks": gold,
            "grades": grades,
            "guards": guards,
        })
        print(cid, "graded", {name: (value.get("decision"), value.get("coverage"), value.get("error")) for name, value in grades.items()}, "guards", {name: value["passed"] for name, value in guards.items()})
    client.close()
    result = {
        "meta": {
            "mode": "retrieval_only_ablation_with_jev_no_generation",
            "pool": "D-050 jev RETRY_LOCAL",
            "dataset": str(DATASET.relative_to(ROOT)).replace("\\", "/"),
            "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "pool_sizes": list(POOL_SIZES),
            "live_llm_calls": len(cases) * 7,
            "generation_calls": 0,
            "gold_policy": "offline diagnostic only; never used by retrieval, grading, routing, or guard",
            "provenance": "dense_rank, bm25_rank, RRF score, stable chunk IDs, metadata",
            "n_cases": len(cases),
        },
        "cases": cases,
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", output_path)
    for arm in ("baseline10", "corrective10", "union10", "baseline20", "corrective20", "union20", "facet_union"):
        graded = [case["grades"][arm] for case in cases]
        valid = [item for item in graded if not item.get("error")]
        print(arm, "valid", len(valid), "mean_coverage", round(sum(item["coverage"] for item in valid) / len(valid), 4) if valid else None, "generate", sum(item["decision"] == "GENERATE" for item in valid))
    print("guards", {arm: sum(case["guards"][arm]["passed"] for case in cases) for arm in ("union10", "union20", "facet_union")})


if __name__ == "__main__":
    main()
