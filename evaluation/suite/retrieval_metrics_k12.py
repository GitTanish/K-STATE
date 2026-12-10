"""Retrieval engineering metrics: Recall@12, Precision@12, MRR, Evidence-group coverage.

Uses the hybrid retriever (FAISS + BM25 + RRF) against the books_v2 golden dataset.
Relevance is chunk-grounded: a retrieved chunk is relevant if its 0-based position
in all_chunks appears in the record's gold_chunk_pos.

Run: .venv/Scripts/python.exe evaluation/suite/retrieval_metrics_k12.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
K = 12


def main() -> None:
    from graph import hybrid_retriever, all_chunks
    from retrieval import get_doc_hash

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    items = [q for q in data["questions"] if q["category"] != "unanswerable"]

    pos_by_hash = {get_doc_hash(d): i for i, d in enumerate(all_chunks)}

    per_case = []
    per_cat: dict[str, Counter] = {}

    for item in items:
        docs = hybrid_retriever.hybrid_search(item["question"], k=K)[:K]
        retrieved_positions = []
        for d in docs:
            pos = pos_by_hash.get(get_doc_hash(d))
            if pos is not None:
                retrieved_positions.append(pos)

        gold_pos = set(item.get("gold_chunk_pos", []))
        relevant_retrieved = [p for p in retrieved_positions if p in gold_pos]

        recall_12 = len(relevant_retrieved) / len(gold_pos) if gold_pos else 0.0
        precision_12 = len(relevant_retrieved) / K

        first_rel_rank = None
        for i, pos in enumerate(retrieved_positions, 1):
            if pos in gold_pos:
                first_rel_rank = i
                break
        rr = 1.0 / first_rel_rank if first_rel_rank else 0.0

        fact_anchors = item.get("fact_anchors", [])
        facts_covered = 0
        for fact in fact_anchors:
            anchors = fact.get("anchors", [])
            anchor_positions = {a["chunk_position"] for a in anchors}
            if anchor_positions & set(retrieved_positions):
                facts_covered += 1
        evidence_group_coverage = facts_covered / len(fact_anchors) if fact_anchors else 0.0

        per_case.append({
            "id": item["id"],
            "category": item["category"],
            "recall_at_12": round(recall_12, 4),
            "precision_at_12": round(precision_12, 4),
            "reciprocal_rank": round(rr, 4),
            "first_relevant_rank": first_rel_rank,
            "evidence_group_coverage": round(evidence_group_coverage, 4),
            "gold_chunk_count": len(gold_pos),
            "relevant_retrieved": len(relevant_retrieved),
        })

        st = per_cat.setdefault(item["category"], Counter())
        st["n"] += 1
        st["recall_sum"] += recall_12
        st["precision_sum"] += precision_12
        st["rr_sum"] += rr
        st["egc_sum"] += evidence_group_coverage

    n = len(per_case)
    avg_recall = sum(c["recall_at_12"] for c in per_case) / n
    avg_precision = sum(c["precision_at_12"] for c in per_case) / n
    avg_mrr = sum(c["reciprocal_rank"] for c in per_case) / n
    avg_egc = sum(c["evidence_group_coverage"] for c in per_case) / n

    print(f"Retrieval Engineering Metrics (hybrid RRF, k={K})")
    print("=" * 60)
    print(f"  Recall@12:                {avg_recall:.4f}")
    print(f"  Precision@12:             {avg_precision:.4f}")
    print(f"  MRR:                      {avg_mrr:.4f}")
    print(f"  Evidence-group coverage:  {avg_egc:.4f}")
    print(f"  (averaged over {n} answerable cases)")
    print("-" * 60)
    print(f"  {'Category':<28} {'N':>3} {'R@12':>7} {'P@12':>7} {'MRR':>7} {'EGC':>7}")
    for cat, st in sorted(per_cat.items()):
        cn = st["n"]
        print(f"  {cat:<28} {cn:>3} {st['recall_sum']/cn:>7.4f} {st['precision_sum']/cn:>7.4f} {st['rr_sum']/cn:>7.4f} {st['egc_sum']/cn:>7.4f}")

    output = ROOT / "evaluation" / "results" / "retrieval_metrics_k12.json"
    output.write_text(json.dumps({
        "k": K,
        "n_cases": n,
        "overall": {
            "recall_at_12": round(avg_recall, 4),
            "precision_at_12": round(avg_precision, 4),
            "mrr": round(avg_mrr, 4),
            "evidence_group_coverage": round(avg_egc, 4),
        },
        "by_category": {
            cat: {
                "n": st["n"],
                "recall_at_12": round(st["recall_sum"] / st["n"], 4),
                "precision_at_12": round(st["precision_sum"] / st["n"], 4),
                "mrr": round(st["rr_sum"] / st["n"], 4),
                "evidence_group_coverage": round(st["egc_sum"] / st["n"], 4),
            }
            for cat, st in sorted(per_cat.items())
        },
        "per_case": per_case,
    }, indent=1), encoding="utf-8")
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
