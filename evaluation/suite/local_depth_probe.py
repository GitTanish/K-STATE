"""Does local retrieval depth beat web rescue for the cases local retrieval missed?

Zero LLM spend. Pure retrieval. For every case whose required-fact anchors were
absent from the frozen 10-chunk context, re-retrieve at increasing depth and ask
where each missing fact's gold anchor actually ranks. Answers whether deepening
local retrieval recovers what the web path could not (web fully rescued 4 of 13).

Reports a rank curve, so the useful depth is visible rather than assumed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
DEPTHS = (10, 15, 20, 25, 30, 40, 50)
WEB_FULLY_RESCUED = 4  # measured in web_evidence_support_2026-09-26.json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atomic", default=str(RESULTS / "atomic_final_production_eval_gpt4omini_2026-09-26.json"))
    parser.add_argument("--local-arm", default="baseline")
    parser.add_argument("--output", default=str(RESULTS / "local_depth_probe_2026-09-26.json"))
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    atomic = json.loads(Path(args.atomic).read_text(encoding="utf-8"))
    by_case = {c["case_id"]: c for c in manifest["cases"]}
    question = {c["id"]: c["question"] for c in dataset["questions"]}
    judged = {(r["case_id"], r["arm"]): r for r in atomic["rows"]}

    targets: list[tuple[str, list[str]]] = []
    for (case_id, arm), row in sorted(judged.items()):
        if arm != args.local_arm:
            continue
        missing = [f["fact_id"] for f in row["per_fact"] if not f["anchor_in_context"]]
        if missing:
            targets.append((case_id, missing))
    print(f"local arm={args.local_arm}: {len(targets)} cases with >=1 anchor missing at k=10")
    print(f"cases: {[c for c, _ in targets]}")

    # graph owns the constructed retriever (vector store + BM25 + embeddings);
    # retrieval.py only exposes the class.
    from graph import hybrid_retriever  # noqa: E402

    depth = max(DEPTHS)
    rows: list[dict[str, Any]] = []
    for case_id, missing in targets:
        docs = hybrid_retriever.hybrid_search(question[case_id], k=depth)[:depth]
        chunk_ids = [str(getattr(d, "id", "") or d.metadata.get("chunk_id", "")) for d in docs]
        fact_ranks: dict[str, Any] = {}
        for fact in by_case[case_id]["required_facts"]:
            if fact["fact_id"] not in missing:
                continue
            gold = {a["chunk_id"] for a in (fact.get("gold_anchors") or []) if a.get("chunk_id")}
            rank = next((i + 1 for i, cid in enumerate(chunk_ids) if cid in gold), None)
            fact_ranks[fact["fact_id"]] = rank
        rows.append({
            "case_id": case_id,
            "n_missing_facts": len(missing),
            "fact_ranks_at_depth": fact_ranks,
            "retrieved_chunks": len(docs),
        })
        found = [r for r in fact_ranks.values() if r is not None]
        print(f"  {case_id}: {len(found)}/{len(missing)} missing anchors found within top {depth} "
              f"at ranks {sorted(found) if found else 'none'}")

    curve: dict[str, Any] = {}
    for k in DEPTHS:
        cases_all = 0
        facts_found = 0
        facts_total = 0
        for row in rows:
            ranks = list(row["fact_ranks_at_depth"].values())
            facts_total += len(ranks)
            facts_found += sum(1 for r in ranks if r is not None and r <= k)
            if ranks and all(r is not None and r <= k for r in ranks):
                cases_all += 1
        curve[f"top_{k}"] = {
            "facts_recovered": facts_found,
            "facts_total": facts_total,
            "fact_recovery_rate": round(facts_found / facts_total, 4) if facts_total else None,
            "cases_fully_recovered": cases_all,
            "case_recovery_rate": round(cases_all / len(rows), 4) if rows else None,
        }

    report = {
        "probe": "local_depth",
        "date": "2026-09-26",
        "local_arm_examined": args.local_arm,
        "n_cases": len(rows),
        "n_missing_facts": sum(r["n_missing_facts"] for r in rows),
        "max_depth_probed": depth,
        "cost": "zero LLM spend; local retrieval only",
        "reference": {
            "web_fully_rescued_cases": WEB_FULLY_RESCUED,
            "web_cases_probed": len(rows),
            "web_case_rescue_rate": round(WEB_FULLY_RESCUED / len(rows), 4) if rows else None,
        },
        "rank_curve": curve,
        "cases": rows,
    }
    out = Path(args.output)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"LOCAL DEPTH PROBE  ({len(rows)} cases, {report['n_missing_facts']} missing facts)")
    print("=" * 72)
    print(f"{'depth':>8} {'facts recovered':>18} {'cases fully recovered':>24}")
    for k in DEPTHS:
        c = curve[f"top_{k}"]
        print(f"{'top ' + str(k):>8} {c['facts_recovered']:>10}/{c['facts_total']:<7} "
              f"{c['cases_fully_recovered']:>14}/{len(rows):<7} = {c['case_recovery_rate']}")
    ref = report["reference"]
    print(f"\nweb reference: fully rescued {ref['web_fully_rescued_cases']}/{ref['web_cases_probed']} "
          f"= {ref['web_case_rescue_rate']}")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
