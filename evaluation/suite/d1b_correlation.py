"""D1b: Correlation between retrieval metrics and answer quality.

Zero-cost: both datasets are already on disk. Computes per-case correlation
between k=12 retrieval metrics (Recall@12, Precision@12, MRR, EGC) and
answer-quality metrics (fact_coverage, support_rate) from the frozen
corrective_prioritized run.

Run: .venv/Scripts/python.exe evaluation/suite/d1b_correlation.py
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RETRIEVAL_METRICS = ROOT / "evaluation" / "results" / "retrieval_metrics_k12.json"
ANSWER_QUALITY = ROOT / "evaluation" / "results" / "atomic_ctx20_corrective_full_2026-09-26.json"


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def main() -> None:
    retr = json.loads(RETRIEVAL_METRICS.read_text(encoding="utf-8"))
    answer = json.loads(ANSWER_QUALITY.read_text(encoding="utf-8"))

    answer_cases = {}
    for row in answer.get("rows", []):
        cid = row.get("case_id")
        if cid is None:
            continue
        facts = row.get("per_fact", [])
        if not facts:
            continue
        supported = sum(1 for f in facts if f.get("state") == "supported")
        total = len(facts)
        coverage = supported / total if total else 0.0
        anchor_present = sum(1 for f in facts if f.get("anchor_in_context"))
        answer_cases[cid] = {
            "fact_coverage": coverage,
            "fact_count": total,
            "supported": supported,
            "anchor_in_context_count": anchor_present,
            "anchor_recall": anchor_present / total if total else 0.0,
        }

    retr_cases = {c["id"]: c for c in retr["per_case"]}

    common_ids = sorted(set(retr_cases) & set(answer_cases))
    if not common_ids:
        print("No common case IDs found!")
        print(f"  Retrieval cases: {list(retr_cases)[:5]}...")
        print(f"  Answer cases: {list(answer_cases)[:5]}...")
        return

    print(f"D1b: Retrieval metric <-> answer quality correlation")
    print("=" * 60)
    print(f"  Common cases: {len(common_ids)}")
    print()

    retr_metrics = ["recall_at_12", "precision_at_12", "reciprocal_rank", "evidence_group_coverage"]
    answer_metrics = ["fact_coverage", "anchor_recall"]

    print(f"  {'Retrieval metric':<28} {'Answer metric':<18} {'r':>8} {'n':>5}")
    print(f"  {'-'*28} {'-'*18} {'-'*8} {'-'*5}")
    for rm in retr_metrics:
        for am in answer_metrics:
            xs = [retr_cases[cid][rm] for cid in common_ids]
            ys = [answer_cases[cid][am] for cid in common_ids]
            r = pearson(xs, ys)
            print(f"  {rm:<28} {am:<18} {r:>8.4f} {len(xs):>5}")

    print()
    print("  Per-case data:")
    print(f"  {'Case':<8} {'R@12':>7} {'P@12':>7} {'MRR':>7} {'EGC':>7} {'Facts':>6} {'Supp':>5} {'Cover':>7} {'AnchR':>7}")
    for cid in common_ids:
        rc = retr_cases[cid]
        ac = answer_cases[cid]
        print(f"  {cid:<8} {rc['recall_at_12']:>7.4f} {rc['precision_at_12']:>7.4f} "
              f"{rc['reciprocal_rank']:>7.4f} {rc['evidence_group_coverage']:>7.4f} "
              f"{ac['fact_count']:>6} {ac['supported']:>5} {ac['fact_coverage']:>7.4f} "
              f"{ac['anchor_recall']:>7.4f}")

    print()
    print("  Interpretation:")
    print("  |r| < 0.1: negligible correlation")
    print("  |r| 0.1-0.3: weak correlation")
    print("  |r| 0.3-0.5: moderate correlation")
    print("  |r| > 0.5: strong correlation")

    output = ROOT / "evaluation" / "results" / "d1b_correlation.json"
    result = {
        "n_common_cases": len(common_ids),
        "correlations": {
            rm: {
                am: round(pearson([retr_cases[cid][rm] for cid in common_ids],
                                  [answer_cases[cid][am] for cid in common_ids]), 4)
                for am in answer_metrics
            }
            for rm in retr_metrics
        },
        "per_case": [
            {
                "case_id": cid,
                "recall_at_12": retr_cases[cid]["recall_at_12"],
                "precision_at_12": retr_cases[cid]["precision_at_12"],
                "reciprocal_rank": retr_cases[cid]["reciprocal_rank"],
                "evidence_group_coverage": retr_cases[cid]["evidence_group_coverage"],
                "fact_coverage": answer_cases[cid]["fact_coverage"],
                "fact_count": answer_cases[cid]["fact_count"],
                "supported": answer_cases[cid]["supported"],
                "anchor_recall": answer_cases[cid]["anchor_recall"],
            }
            for cid in common_ids
        ],
    }
    output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\n  Wrote {output}")


if __name__ == "__main__":
    main()
