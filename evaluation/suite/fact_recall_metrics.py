"""Fact-level retrieval recall against the canonical fact manifest (evidence-only)."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
OUTPUT = ROOT / "evaluation" / "results" / "fact_recall_metrics_2026-09-23.json"
K = 10


def main() -> None:
    from graph import all_chunks, hybrid_retriever
    from retrieval import get_doc_hash
    from provenance import provenance

    provenance_block = provenance()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pos_by_hash = {get_doc_hash(doc): index for index, doc in enumerate(all_chunks)}

    results: list[dict[str, Any]] = []
    retrieved_by_case: dict[str, list[int]] = {}
    for case in manifest["cases"]:
        docs = hybrid_retriever.hybrid_search(case["question"], k=K)[:K]
        positions = []
        for doc in docs:
            position = pos_by_hash.get(get_doc_hash(doc))
            if position is not None:
                positions.append(position)
        retrieved_by_case[case["case_id"]] = positions
        for fact in case["required_facts"]:
            anchor_positions = [anchor["chunk_position"] for anchor in fact["gold_anchors"]]
            ranks = [positions.index(position) + 1 for position in anchor_positions if position in positions]
            results.append({
                "case_id": case["case_id"],
                "case_type": case["case_type"],
                "answerability": case["answerability"],
                "fact_id": fact["fact_id"],
                "statement": fact["statement"],
                "anchor_positions": anchor_positions,
                "anchor_count": len(anchor_positions),
                "best_rank": min(ranks) if ranks else None,
                "full_coverage": bool(ranks) and len(ranks) == len(anchor_positions),
            })

    answerable = [row for row in results if row["answerability"] == "answerable"]
    negative = [row for row in results if row["answerability"] == "unanswerable"]

    def curve(rows: list[dict[str, Any]]) -> dict[str, Any]:
        hits = {k: 0 for k in (1, 3, 5, 10)}
        full = 0
        rr = 0.0
        for row in rows:
            rank = row["best_rank"]
            if rank is not None:
                for k in hits:
                    if rank <= k:
                        hits[k] += 1
                rr += 1.0 / rank
            if row["full_coverage"]:
                full += 1
        total = len(rows)
        return {
            "fact_count": total,
            "recall_at_1": round(hits[1] / total, 4) if total else 0.0,
            "recall_at_3": round(hits[3] / total, 4) if total else 0.0,
            "recall_at_5": round(hits[5] / total, 4) if total else 0.0,
            "recall_at_10": round(hits[10] / total, 4) if total else 0.0,
            "mrr": round(rr / total, 4) if total else 0.0,
            "full_multi_anchor_coverage": full,
            "full_multi_anchor_rate": round(full / total, 4) if total else 0.0,
        }

    by_case_type: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in answerable:
        grouped[row["case_type"]].append(row)
    for case_type, rows in sorted(grouped.items()):
        by_case_type[case_type] = curve(rows)

    negative_retrieved = [row for row in negative if row["best_rank"] is not None]
    case_level = {}
    for case in manifest["cases"]:
        if case["answerability"] != "answerable":
            continue
        gold = {
            anchor["chunk_position"]
            for fact in case["required_facts"]
            for anchor in fact["gold_anchors"]
        }
        positions = retrieved_by_case[case["case_id"]]
        rank = min((positions.index(position) + 1 for position in gold if position in positions), default=None)
        case_level[case["case_id"]] = rank

    result = {
        "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "provenance": provenance_block,
        "k": K,
        "answerable_fact_recall": curve(answerable),
        "answerable_fact_recall_by_case_type": by_case_type,
        "negative_probe_facts": {
            "fact_count": len(negative),
            "distractor_retrieved_at_10": len(negative_retrieved),
            "distractor_retrieval_rate_at_10": round(len(negative_retrieved) / len(negative), 4) if negative else 0.0,
        },
        "case_level": {
            "case_count": len(case_level),
            "any_anchor_in_top_10": sum(rank is not None for rank in case_level.values()),
            "any_anchor_in_top_10_rate": round(sum(rank is not None for rank in case_level.values()) / len(case_level), 4),
            "best_rank_by_case": case_level,
        },
        "unretrieved_fact_ids": [row["fact_id"] for row in answerable if row["best_rank"] is None],
        "facts": results,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "answerable_fact_recall": result["answerable_fact_recall"],
        "answerable_fact_recall_by_case_type": by_case_type,
        "negative_probe_facts": result["negative_probe_facts"],
        "case_level": {key: value for key, value in result["case_level"].items() if key != "best_rank_by_case"},
    }, indent=1))
    print("unretrieved fact count", len(result["unretrieved_fact_ids"]))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
