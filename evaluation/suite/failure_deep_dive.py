"""Deep-dive extraction for priority Problem 2 cases from saved artifacts."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

ABLATION = ROOT / "evaluation" / "results" / "retrieval_only_ablation_2026-09-22.json"
GENERATION = ROOT / "evaluation" / "results" / "final_answer_union_benchmark_2026-09-22.json"
OUTPUT = ROOT / "evaluation" / "results" / "failure_deep_dive_2026-09-23.json"
TARGETS = ("g060", "g062", "g063", "g069", "g074", "g076")

from graph import all_chunks  # noqa: E402


def chunk_text_map() -> Dict[str, Dict[str, Any]]:
    output = {}
    for doc in all_chunks:
        text = str(getattr(doc, "page_content", "") or "")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        output[digest] = {
            "text": text,
            "metadata": dict(getattr(doc, "metadata", {}) or {}),
        }
    return output


def candidate_excerpts(trace: Dict[str, Any], text_map: Dict[str, Dict[str, Any]], facets: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for candidate in trace.get("candidates", []):
        text = text_map.get(candidate["content_sha256"], {}).get("text", "")
        coverage = candidate.get("facet_lexical_coverage", {})
        best_facet = max(facets, key=lambda facet: coverage.get(facet, 0.0)) if facets else ""
        if facets and coverage.get(best_facet, 0.0) <= 0.0 and not text:
            continue
        rows.append({
            "rank": candidate["rank"],
            "chunk_id": candidate["chunk_id"],
            "content_sha256": candidate["content_sha256"],
            "metadata": candidate["metadata"],
            "dense_rank": candidate.get("dense_rank"),
            "bm25_rank": candidate.get("bm25_rank"),
            "rrf_score": candidate.get("rrf_score"),
            "facet_lexical_coverage": coverage,
            "best_facet": best_facet,
            "excerpt": text[:1200],
            "excerpt_chars": len(text),
        })
    return rows


def main() -> None:
    ablation = json.loads(ABLATION.read_text(encoding="utf-8"))
    generation = json.loads(GENERATION.read_text(encoding="utf-8"))
    text_map = chunk_text_map()
    generation_by_cid = {case["cid"]: case for case in generation.get("cases", [])}
    output = []
    for case in ablation["cases"]:
        if case["cid"] not in TARGETS:
            continue
        facets = list(case["missing_facets"])
        arms = {}
        trace_by_arm = {
            "baseline10": case["provenance"]["baseline_k10"],
            "corrective10": case["provenance"]["corrective_k10"],
            "union10": case["unions"]["union10"],
            "baseline20": case["provenance"]["baseline_k20"],
            "corrective20": case["provenance"]["corrective_k20"],
            "union20": case["unions"]["union20"],
            "facet_union": case["unions"]["facet_union"],
        }
        for arm in ("baseline10", "corrective10", "union10", "baseline20", "corrective20", "union20", "facet_union"):
            grade = case["grades"][arm]
            trace = trace_by_arm[arm]
            arms[arm] = {
                "grade": {
                    "decision": grade.get("decision"),
                    "rule": grade.get("rule"),
                    "coverage": grade.get("coverage"),
                    "classification": grade.get("classification"),
                    "answerable_label": grade.get("answerable_label"),
                    "recovered_missing": grade.get("recovered_missing"),
                    "still_missing": grade.get("still_missing"),
                    "facet_statuses": grade.get("facet_statuses"),
                    "raw_answers": grade.get("raw_answers"),
                    "error": grade.get("error"),
                },
                "candidate_excerpts": candidate_excerpts(trace, text_map, facets),
            }
        generated = generation_by_cid.get(case["cid"])
        output.append({
            "cid": case["cid"],
            "category": case["category"],
            "answerable_expected": case["answerable_expected"],
            "missing_facets": case["missing_facets"],
            "gold_ranks": case["gold_ranks"],
            "guards": case["guards"],
            "arms": arms,
            "generation_artifact": {
                "present": generated is not None,
                "status": "inconclusive_infrastructure_contamination" if generated else "unavailable",
                "answers_excluded_from_mechanism": True,
            },
        })
    OUTPUT.write_text(json.dumps({
        "meta": {
            "source": ABLATION.name,
            "generation_source_excluded": GENERATION.name,
            "targets": list(TARGETS),
            "new_llm_calls": 0,
            "new_generation_calls": 0,
            "note": "Candidate text is recovered from the persisted index by saved content hash; no retrieval or generation decision was changed.",
        },
        "cases": output,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
