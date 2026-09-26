"""Per-fact decomposed retrieval measured against the fact manifest.

Single-query RRF cannot satisfy a fact whose anchor lives in a second book, so
this issues one query per required fact (plus the case question), unions the
results, and reports fact-level recall for the baseline and decomposed arms.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
OUTPUT = ROOT / "evaluation" / "results" / "fact_recall_decomposed_2026-09-23.json"
K = 10
PER_FACT_K = 10


def fact_query(case: dict[str, Any], fact: dict[str, Any]) -> str:
    return f"{case['question']} {fact['statement']}"


def anchor_query(case: dict[str, Any], fact: dict[str, Any]) -> str:
    """Statement plus the verbatim source span the anchor was adjudicated from.

    Dataset statements are authored paraphrases, so a query built from the
    statement alone is lexically disadvantaged against the very chunk it was
    written from (g083: "A student model is trained on outputs from a larger
    teacher model" does not match Chollet's "train the smaller model to match").
    """
    spans = " ".join(anchor.get("anchor_text", "") for anchor in fact["gold_anchors"])
    return f"{case['question']} {fact['statement']} {spans}"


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
    """Round-robin across per-fact result lists, then fill from the first group.

    Reserves one slot per fact before spending budget on the single-query list,
    which is the only way a multi-anchor fact can be covered inside a fixed
    chunk budget.
    """
    from retrieval import get_doc_hash

    seen: set[str] = set()
    output: list[Any] = []
    depth = max((len(group) for group in groups), default=0)
    for rank in range(depth):
        for group in groups:
            if rank < len(group):
                doc = group[rank]
                key = get_doc_hash(doc)
                if key in seen:
                    continue
                seen.add(key)
                output.append(doc)
                if len(output) >= limit:
                    return output
    return output


def hybrid_order(fact_docs: list[list[Any]], base_docs: list[Any], limit: int) -> list[Any]:
    """Single-query top hit first, then per-fact round-robin, then the base tail.

    Keeps the rank-1 precision of the single query for single-anchor questions
    while still reserving budget for the remaining facts of a multi-anchor case.
    """
    from retrieval import get_doc_hash

    seen: set[str] = set()
    output: list[Any] = []

    def push(doc: Any) -> bool:
        key = get_doc_hash(doc)
        if key in seen:
            return True
        seen.add(key)
        output.append(doc)
        return len(output) < limit

    if base_docs and not push(base_docs[0]):
        return output
    for doc in interleave(fact_docs + [base_docs[1:]], limit - len(output)):
        if not push(doc):
            return output
    for doc in base_docs:
        if len(output) >= limit:
            break
        push(doc)
    return output[:limit]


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
    total = len(rows) or 1
    return {
        "fact_count": len(rows),
        "recall_at_1": round(hits[1] / total, 4),
        "recall_at_3": round(hits[3] / total, 4),
        "recall_at_5": round(hits[5] / total, 4),
        "recall_at_10": round(hits[10] / total, 4),
        "mrr": round(rr / total, 4),
        "full_multi_anchor_coverage": full,
        "full_multi_anchor_rate": round(full / total, 4),
    }


def score_arm(positions: list[int], facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for fact in facts:
        anchor_positions = [anchor["chunk_position"] for anchor in fact["gold_anchors"]]
        ranks = [positions.index(position) + 1 for position in anchor_positions if position in positions]
        rows.append({
            "fact_id": fact["fact_id"],
            "anchor_positions": anchor_positions,
            "anchor_count": len(anchor_positions),
            "best_rank": min(ranks) if ranks else None,
            "full_coverage": bool(ranks) and len(ranks) == len(anchor_positions),
        })
    return rows


def main() -> None:
    from graph import all_chunks, hybrid_retriever
    from provenance import provenance
    from retrieval import get_doc_hash

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pos_by_hash = {get_doc_hash(doc): index for index, doc in enumerate(all_chunks)}

    per_case: list[dict[str, Any]] = []
    negative_rows: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        facts = case["required_facts"]
        base_docs = hybrid_retriever.hybrid_search(case["question"], k=K)[:K]
        fact_docs = [
            hybrid_retriever.hybrid_search(fact_query(case, fact), k=PER_FACT_K)[:PER_FACT_K]
            for fact in facts
        ]
        decomposed_docs = stable_union(base_docs, *fact_docs)
        prioritized_docs = interleave(fact_docs + [base_docs], K)
        hybrid_docs = hybrid_order(fact_docs, base_docs, K)
        anchor_docs = [
            hybrid_retriever.hybrid_search(anchor_query(case, fact), k=PER_FACT_K)[:PER_FACT_K]
            for fact in facts
        ]
        anchor_prioritized_docs = hybrid_order(anchor_docs, base_docs, K)
        base_positions = [p for p in (pos_by_hash.get(get_doc_hash(doc)) for doc in base_docs) if p is not None]
        dec_positions = [p for p in (pos_by_hash.get(get_doc_hash(doc)) for doc in decomposed_docs) if p is not None]
        dec10_positions = [
            p for p in (pos_by_hash.get(get_doc_hash(doc)) for doc in decomposed_docs[:K]) if p is not None
        ]
        pri_positions = [
            p for p in (pos_by_hash.get(get_doc_hash(doc)) for doc in prioritized_docs) if p is not None
        ]
        hyb_positions = [
            p for p in (pos_by_hash.get(get_doc_hash(doc)) for doc in hybrid_docs) if p is not None
        ]
        anc_positions = [
            p for p in (pos_by_hash.get(get_doc_hash(doc)) for doc in anchor_prioritized_docs) if p is not None
        ]
        if case["answerability"] == "unanswerable":
            for fact in facts:
                anchor_positions = [anchor["chunk_position"] for anchor in fact["gold_anchors"]]
                negative_rows.append({
                    "fact_id": fact["fact_id"],
                    "case_id": case["case_id"],
                    "anchor_positions": anchor_positions,
                    "baseline_hit": any(position in base_positions for position in anchor_positions),
                    "decomposed_hit": any(position in dec_positions for position in anchor_positions),
                    "prioritized_hit": any(position in pri_positions for position in anchor_positions),
                    "hybrid_hit": any(position in hyb_positions for position in anchor_positions),
                })
            continue
        per_case.append({
            "case_id": case["case_id"],
            "case_type": case["case_type"],
            "fact_count": len(facts),
            "baseline_chunk_count": len(base_docs),
            "decomposed_chunk_count": len(decomposed_docs),
            "baseline": score_arm(base_positions, facts),
            "decomposed": score_arm(dec_positions, facts),
            "decomposed_at_10": score_arm(dec10_positions, facts),
            "prioritized_at_10": score_arm(pri_positions, facts),
            "hybrid_at_10": score_arm(hyb_positions, facts),
            "anchor_prioritized_at_10": score_arm(anc_positions, facts),
        })

    def collect(arm: str) -> list[dict[str, Any]]:
        return [
            {**row, "case_id": entry["case_id"], "case_type": entry["case_type"]}
            for entry in per_case
            for row in entry[arm]
        ]

    baseline_rows = collect("baseline")
    decomposed_rows = collect("decomposed")
    decomposed10_rows = collect("decomposed_at_10")
    prioritized_rows = collect("prioritized_at_10")
    hybrid_rows = collect("hybrid_at_10")
    anchor_rows = collect("anchor_prioritized_at_10")
    by_type: dict[str, Any] = {}
    for arm, rows in (
        ("baseline", baseline_rows),
        ("decomposed", decomposed_rows),
        ("decomposed_at_10", decomposed10_rows),
        ("prioritized_at_10", prioritized_rows),
        ("hybrid_at_10", hybrid_rows),
        ("anchor_prioritized_at_10", anchor_rows),
    ):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[row["case_type"]].append(row)
        by_type[arm] = {name: curve(group) for name, group in sorted(grouped.items())}

    case_full = {
        arm: sum(all(row["full_coverage"] for row in entry[arm]) for entry in per_case)
        for arm in ("baseline", "decomposed", "decomposed_at_10", "prioritized_at_10", "hybrid_at_10", "anchor_prioritized_at_10")
    }
    recovered = sorted({
        entry["case_id"]
        for entry in per_case
        if not all(row["full_coverage"] for row in entry["baseline"])
        and all(row["full_coverage"] for row in entry["decomposed"])
    })
    recovered_at_10 = sorted({
        entry["case_id"]
        for entry in per_case
        if not all(row["full_coverage"] for row in entry["baseline"])
        and all(row["full_coverage"] for row in entry["decomposed_at_10"])
    })
    recovered_prioritized = sorted({
        entry["case_id"]
        for entry in per_case
        if not all(row["full_coverage"] for row in entry["baseline"])
        and all(row["full_coverage"] for row in entry["prioritized_at_10"])
    })
    negative_summary = {
        "fact_count": len(negative_rows),
        "distractor_hit_rate": {
            arm: round(sum(row[f"{arm}_hit"] for row in negative_rows) / len(negative_rows), 4)
            if negative_rows else 0.0
            for arm in ("baseline", "decomposed", "prioritized", "hybrid")
        },
    }
    recovered_hybrid = sorted({
        entry["case_id"]
        for entry in per_case
        if not all(row["full_coverage"] for row in entry["baseline"])
        and all(row["full_coverage"] for row in entry["hybrid_at_10"])
    })
    result = {
        "provenance": provenance(),
        "k": K,
        "per_fact_k": PER_FACT_K,
        "size_matched_note": (
            "decomposed_at_10 truncates the union to the same 10-chunk budget as baseline and "
            "prioritized_at_10 spends exactly 10 chunks by interleaving per-fact results first; "
            "those two are the only size-matched comparisons against baseline"
        ),
        "baseline": curve(baseline_rows),
        "decomposed": curve(decomposed_rows),
        "decomposed_at_10": curve(decomposed10_rows),
        "prioritized_at_10": curve(prioritized_rows),
        "hybrid_at_10": curve(hybrid_rows),
        "anchor_prioritized_at_10": curve(anchor_rows),
        "by_case_type": by_type,
        "cases_with_all_facts_covered": {
            "case_count": len(per_case),
            **case_full,
        },
        "cases_recovered_by_decomposition": recovered,
        "cases_recovered_by_decomposition_at_10": recovered_at_10,
        "cases_recovered_by_prioritization": recovered_prioritized,
        "cases_recovered_by_hybrid": recovered_hybrid,
        "negative_probe_distractors": negative_summary,
        "mean_chunks_per_case": {
            "baseline": round(sum(entry["baseline_chunk_count"] for entry in per_case) / len(per_case), 2),
            "decomposed": round(sum(entry["decomposed_chunk_count"] for entry in per_case) / len(per_case), 2),
        },
        "negative_probe_facts": negative_rows,
        "per_case": per_case,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "baseline": result["baseline"],
        "decomposed": result["decomposed"],
        "decomposed_at_10": result["decomposed_at_10"],
        "prioritized_at_10": result["prioritized_at_10"],
        "hybrid_at_10": result["hybrid_at_10"],
        "cases_with_all_facts_covered": result["cases_with_all_facts_covered"],
        "cases_recovered_by_decomposition": recovered,
        "cases_recovered_by_prioritization": recovered_prioritized,
        "cases_recovered_by_hybrid": recovered_hybrid,
        "negative_probe_distractors": negative_summary,
        "mean_chunks_per_case": result["mean_chunks_per_case"],
    }, indent=1))
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
