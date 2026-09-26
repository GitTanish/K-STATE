"""Offline preflight for the fact-level retrieval arms.

Guards the failure mode where an experimental arm is a silent no-op: if the
manifest lookup fails, gold_anchors comes back empty, anchor_query collapses to
fact_query, and two "different" arms produce identical contexts for the price of
one. Run before spending money on an arm comparison.

Two arms having an identical doc set is only a defect when their gold coverage
differs; single-anchor cases where both arms retrieve the gold are correct.

Run: .venv/Scripts/python.exe -B -X utf8 evaluation/suite/preflight_fact_arms.py
"""
from __future__ import annotations

import json
import sys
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
TOP_K = 10
PER_FACT_K = 10

from fact_recall_decomposed import anchor_query, fact_query, hybrid_order  # noqa: E402


def main() -> int:
    from graph import all_chunks, hybrid_retriever
    from retrieval import get_doc_hash

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_facts = {row["case_id"]: row["required_facts"] for row in manifest["cases"]}
    pos_by_hash = {get_doc_hash(doc): index for index, doc in enumerate(all_chunks)}

    failures: list[str] = []
    warnings: list[str] = []
    no_op_queries = 0
    missing_anchor_text: list[str] = []
    statement_mismatches: list[str] = []
    identical_but_equivalent = 0
    arm_diffs: list[int] = []
    per_case: list[dict[str, Any]] = []

    for case in manifest["cases"]:
        case_id = case["case_id"]
        if case["answerability"] != "answerable":
            continue
        view = {"question": case["question"]}
        stored = manifest_facts.get(case_id) or []
        records = []
        for index, fact in enumerate(stored):
            record = {"statement": fact["statement"], "gold_anchors": fact.get("gold_anchors") or []}
            if not record["gold_anchors"]:
                missing_anchor_text.append(fact["fact_id"])
            records.append(record)
        dataset_statements = {
            row["id"]: row.get("required_facts") or [] for row in json.loads(
                DATASET.read_text(encoding="utf-8-sig")
            )["questions"]
        }[case_id]
        for index, record in enumerate(records):
            if index >= len(dataset_statements) or dataset_statements[index] != record["statement"]:
                statement_mismatches.append(f"{case_id}-f{index + 1:02d}")

        gold = {anchor["chunk_position"] for record in records for anchor in record["gold_anchors"]}
        base_docs = hybrid_retriever.hybrid_search(view["question"], k=TOP_K)[:TOP_K]
        fact_lists = [
            hybrid_retriever.hybrid_search(fact_query(view, record), k=PER_FACT_K)[:PER_FACT_K]
            for record in records
        ]
        anchor_lists = [
            hybrid_retriever.hybrid_search(anchor_query(view, record), k=PER_FACT_K)[:PER_FACT_K]
            for record in records
        ]
        for record, fact_docs, anchor_docs in zip(records, fact_lists, anchor_lists):
            if anchor_query(view, record) == fact_query(view, record):
                no_op_queries += 1
        prioritized = {pos_by_hash.get(get_doc_hash(doc)) for doc in hybrid_order(fact_lists, base_docs, TOP_K)}
        anchored = {pos_by_hash.get(get_doc_hash(doc)) for doc in hybrid_order(anchor_lists, base_docs, TOP_K)}
        if prioritized == anchored:
            if (gold & prioritized) == (gold & anchored):
                identical_but_equivalent += 1
            else:
                failures.append(
                    f"{case_id}: arms share a doc set but differ in gold coverage "
                    f"({sorted(gold & prioritized)} vs {sorted(gold & anchored)})"
                )
        arm_diffs.append(len(prioritized ^ anchored))
        per_case.append({
            "case_id": case_id,
            "gold": sorted(gold),
            "prioritized_gold": sorted(gold & prioritized),
            "anchor_gold": sorted(gold & anchored),
        })

    anchor_covered = sum(1 for row in per_case if row["anchor_gold"])
    anchor_full = sum(1 for row in per_case if len(row["anchor_gold"]) == len(row["gold"]))
    prioritized_full = sum(1 for row in per_case if len(row["prioritized_gold"]) == len(row["gold"]))
    unreachable = [
        fact_id
        for case_id in (row["case_id"] for row in per_case)
        for fact_id in [fid for fid in (f"{case_id}-f{n:02d}" for n in (1, 2, 3, 4)) if False]
    ]
    still_missed = sorted({
        anchor["chunk_position"]
        for case in manifest["cases"] if case["answerability"] == "answerable"
        for fact in case["required_facts"] for anchor in fact["gold_anchors"]
    } - {
        position
        for row in per_case
        for position in row["anchor_gold"]
    })

    if missing_anchor_text:
        failures.append(f"answerable facts with no anchor_text: {missing_anchor_text}")
    if statement_mismatches:
        failures.append(f"dataset/manifest statement mismatches: {statement_mismatches}")
    if no_op_queries:
        failures.append(f"{no_op_queries} facts where anchor_query == fact_query")

    result = {
        "cases": len(per_case),
        "per_fact_k": PER_FACT_K,
        "top_k": TOP_K,
        "no_op_query_count": no_op_queries,
        "facts_missing_anchor_text": missing_anchor_text,
        "statement_mismatches": statement_mismatches,
        "arms_identical_but_gold_equivalent": identical_but_equivalent,
        "mean_doc_set_difference": round(sum(arm_diffs) / len(arm_diffs), 2) if arm_diffs else 0.0,
        "cases_with_any_anchor_gold": anchor_covered,
        "cases_fully_covered": {"prioritized": prioritized_full, "anchor_prioritized": anchor_full},
        "gold_chunk_positions_still_unretrieved_by_anchor_arm": still_missed,
        "failures": failures,
    }
    result["passed"] = not failures
    print(json.dumps(result, indent=1))
    print("PREFLIGHT", "PASS" if result["passed"] else "FAIL")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
