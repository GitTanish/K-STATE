"""Evaluator consistency and citation audit for g060/g069 from saved artifacts."""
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

INPUT = ROOT / "evaluation" / "results" / "failure_deep_dive_2026-09-23.json"
OUTPUT = ROOT / "evaluation" / "results" / "evaluator_consistency_audit_2026-09-23.json"
TARGETS = ("g060", "g069")
TERMS = {
    "g060": {
        "NFL: no universal best algorithm": ["no free lunch", "no best machine learning algorithm", "no best"],
        "regularization encodes task preferences": ["regularization", "particular task", "task we want"],
        "Geron/Bishop: bias-variance trade-off guides capacity": ["bias", "variance", "capacity", "underfitting", "overfitting"],
    },
    "g069": {
        "DAE input = corrupted point via C(x~|x)": ["corrupted data point", "corruption process", "denoising autoencoder"],
        "target = original x": ["original data point", "predict the original", "reconstruct"],
        "differs from plain undercomplete: no corruption": ["undercomplete", "code dimension", "without corruption"],
    },
}

from graph import all_chunks  # noqa: E402


def text_map() -> Dict[str, str]:
    return {
        hashlib.sha256(str(getattr(doc, "page_content", "") or "").encode("utf-8")).hexdigest(): str(getattr(doc, "page_content", "") or "")
        for doc in all_chunks
    }


def snippets(text: str, terms: List[str]) -> List[Dict[str, Any]]:
    found = []
    lower = text.lower()
    for term in terms:
        start = lower.find(term.lower())
        if start >= 0:
            found.append({
                "term": term,
                "start": start,
                "excerpt": text[max(0, start - 180):start + len(term) + 260],
            })
    return found


def audit_arm(case: Dict[str, Any], arm: str, texts: Dict[str, str]) -> Dict[str, Any]:
    grade = case["arms"][arm]["grade"]
    statuses = grade.get("facet_statuses", {})
    candidates = case["arms"][arm].get("candidate_excerpts", [])
    citations = {}
    for facet, terms in TERMS[case["cid"]].items():
        hits = []
        for candidate in candidates:
            text = texts.get(candidate["content_sha256"], "")
            found = snippets(text, terms)
            if found:
                hits.append({
                    "rank": candidate["rank"],
                    "chunk_id": candidate["chunk_id"],
                    "content_sha256": candidate["content_sha256"],
                    "matches": found,
                })
        citations[facet] = {
            "explicit_claim_found": bool(hits),
            "candidate_hits": hits[:8],
            "hit_count": len(hits),
        }
    all_supported = bool(statuses) and all(status == "SUPPORTED" for status in statuses.values())
    coverage_one = float(grade.get("coverage", 0.0)) >= 1.0
    global_sufficient = grade.get("classification") == "SUFFICIENT"
    answerable_yes = grade.get("answerable_label") is True
    return {
        "arm": arm,
        "decision": grade.get("decision"),
        "rule": grade.get("rule"),
        "coverage": grade.get("coverage"),
        "classification": grade.get("classification"),
        "answerable_label": grade.get("answerable_label"),
        "facet_statuses": statuses,
        "raw_answers": grade.get("raw_answers"),
        "all_facets_supported": all_supported,
        "coverage_one": coverage_one,
        "global_sufficient": global_sufficient,
        "consistency_flags": {
            "facet_global_conflict": all_supported and not global_sufficient,
            "coverage_global_conflict": coverage_one and not global_sufficient,
            "global_without_full_facets": global_sufficient and not all_supported,
            "global_sufficient_not_generate": global_sufficient and grade.get("decision") != "GENERATE",
            "global_sufficient_not_answerable": global_sufficient and not answerable_yes,
        },
        "citation_verification": citations,
    }


def main() -> None:
    data = json.loads(INPUT.read_text(encoding="utf-8"))
    texts = text_map()
    result = []
    for case in data["cases"]:
        if case["cid"] not in TARGETS:
            continue
        arms = ["baseline10", "corrective10", "union10", "baseline20", "corrective20", "union20", "facet_union"]
        result.append({
            "cid": case["cid"],
            "category": case["category"],
            "answerable_expected": case["answerable_expected"],
            "missing_facets": case["missing_facets"],
            "generation_status": case["generation_artifact"],
            "arms": {arm: audit_arm(case, arm, texts) for arm in arms},
        })
    OUTPUT.write_text(json.dumps({
        "meta": {
            "source": INPUT.name,
            "new_llm_calls": 0,
            "new_generation_calls": 0,
            "citation_method": "exact saved-persistence term search over content-hash-matched candidate text; lexical verification, not independent semantic proof",
        },
        "cases": result,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)
    for case in result:
        print("===", case["cid"], "===")
        for arm, audit in case["arms"].items():
            flags = [key for key, value in audit["consistency_flags"].items() if value]
            citation = {facet: value["explicit_claim_found"] for facet, value in audit["citation_verification"].items()}
            print(arm, audit["decision"], audit["classification"], "flags", flags, "citations", citation)


if __name__ == "__main__":
    main()
