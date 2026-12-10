"""Historical crosswalk: frozen n=44 vs revised n=44.

Both frozen artifacts are READ ONLY. The historical population is
production_graph_4omini_2026-09-27.json (n_cases 44, all generated because the
harness's label-based refusal is not applied) scored by the frozen atomic judge
(atomic_gen_norefine_enumerate_k20_2026-09-26.json, k_samples 3, context False).

The revised population is the CURRENT manifest, whose ground truth changed even
where the case count did not. Matching denominators do not establish comparability.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
R = ROOT / "evaluation" / "results"
D = ROOT / "evaluation/datasets"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FROZEN_GEN = R / "production_graph_4omini_2026-09-27.json"
FROZEN_JUDGE = R / "atomic_gen_norefine_enumerate_k20_2026-09-26.json"
GEN20 = R / "gen_norefine_enumerate_k20_2026-09-26.json"
MAN = D / "fact_manifest.json"

ARM = "corrective_prioritized_norefine_enumerate"

gen = json.loads(FROZEN_GEN.read_text(encoding="utf-8"))
judge = json.loads(FROZEN_JUDGE.read_text(encoding="utf-8"))
man = json.loads(MAN.read_text(encoding="utf-8"))

hist_rows: Dict[str, Dict[str, Any]] = {
    r["case_id"]: r for r in judge["rows"] if r["arm"] == ARM}
hist_cases = {c["case_id"]: c for c in gen["cases"]}
hist_ids = [c["case_id"] for c in gen["cases"]]

rev_cases = {c["case_id"]: c for c in man["cases"]}
rev_ans = [cid for cid, c in rev_cases.items() if c["answerability"] == "answerable"]
rev_una = [cid for cid, c in rev_cases.items() if c["answerability"] == "unanswerable"]


def agg(ids: List[str], rows: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ids = [i for i in ids if i in rows]
    fulls = [rows[i]["full_coverage"] for i in ids]
    covs = [rows[i]["fact_coverage"] for i in ids]
    macro = sum(covs) / len(covs) if covs else None
    micro = (sum(rows[i]["n_facts"] * rows[i]["fact_coverage"] for i in ids)
             / sum(rows[i]["n_facts"] for i in ids)
             if sum(rows[i]["n_facts"] for i in ids) else None)
    return {
        "n_cases": len(ids),
        "n_facts": sum(rows[i]["n_facts"] for i in ids),
        "full_coverage_numerator": sum(1 for x in fulls if x),
        "full_coverage_rate": round(sum(1 for x in fulls if x) / len(ids), 4) if ids else None,
        "macro_numerator": round(sum(covs), 4),
        "macro_fact_coverage": round(macro, 4),
        "micro_fact_coverage": round(micro, 4),
        "cases": ids,
    }


print("=" * 100)
print("POPULATION 1 - HISTORICAL (frozen, as scored on 2026-09-27, PRE-R3)")
print("=" * 100)
h_ans = [cid for cid in hist_ids
         if cid not in {u["case_id"] for u in judge["unanswerable"]}]
h_una = [u["case_id"] for u in judge["unanswerable"]]
print(f"  production_graph_4omini_2026-09-27.json : n_cases 44 (label-based refusal NOT "
      f"applied, so every answerable case was generated)")
print(f"    answerable judged : {len(h_ans)}  -> {h_ans}")
print(f"    unanswerable      : {len(h_una)} (refused by the harness, 0 generation costs) "
      f"-> {h_una}")
ha = agg(h_ans, hist_rows)
print()
for k in ("n_cases", "n_facts", "full_coverage_numerator", "full_coverage_rate",
          "macro_numerator", "macro_fact_coverage", "micro_fact_coverage"):
    print(f"    {k:<24}: {ha[k]}")
print()
print(f"  g059 in the historical population: {'g059' in ha['cases']}")
r059 = hist_rows["g059"]
print(f"    g059 historical: n_facts={r059['n_facts']} coverage={r059['fact_coverage']} "
      f"full={r059['full_coverage']} unsupported={r059['unsupported_claim']}")
for pf in r059["per_fact"]:
    print(f"      {pf['fact_id']:<12} {pf['state']:<10} anchor_in_ctx={pf['anchor_in_context']}")

print()
print("=" * 100)
print("POPULATION 2 - REVISED (current manifest ground truth)")
print("=" * 100)
print(f"  answerable : {len(rev_ans)}  unanswerable : {len(rev_una)}")
print(f"  answerable ids: {rev_ans}")
print()
print(f"  g059 revised: answerability="
      f"{rev_cases['g059']['answerability']}, category={rev_cases['g059']['category']}")
for f in rev_cases["g059"]["required_facts"]:
    print(f"      {f['fact_id']}: {f['statement'][:80]}")
    for a in f.get("gold_anchors", []):
        print(f"        anchor {a.get('source')} p{a.get('page')}-{a.get('page_end')} "
              f"chunk {a.get('chunk_position')}")

print()
print("=" * 100)
print("GROUND-TRUTH DELTA ON g059 (what changed, and what did not)")
print("=" * 100)
pre_man = json.loads((D / "fact_manifest.json.bak_g059").read_text(encoding="utf-8"))
p = next(c for c in pre_man["cases"] if c["case_id"] == "g059")
print("  before today's adjudication:")
print(f"    answerability={p['answerability']}, required_facts={p['required_facts']}")
print("  after:")
print(f"    answerability={rev_cases['g059']['answerability']}, "
      f"facts={[f['fact_id'] for f in rev_cases['g059']['required_facts']]}")
print("  historical judge saw (pre-R3 dataset): 2 facts, f01 supported, f02 missing")
print("  NOTE: the historical run predates R3 entirely, so its g059 rows describe the")
print("        PRE-R3 wording/evidence, not today's restored facts.")

out = R / "baseline_crosswalk_2026-10-12.json"
out.write_text(json.dumps({
    "created": "2026-10-12",
    "frozen_artifacts": {
        "generation": {"path": "evaluation/results/production_graph_4omini_2026-09-27.json",
                       "n_cases": gen["n_cases"], "wall_clock_s": gen["wall_clock_s"],
                       "config": gen["config"]},
        "judge": {"path": "evaluation/results/atomic_gen_norefine_enumerate_k20_2026-09-26.json",
                  "judge_model": judge["judge_model"], "k_samples": judge["k_samples"],
                  "judged_with_context": judge["judged_with_context"],
                  "metric": judge["metric"], "arm": ARM},
    },
    "population_historical": {
        "label": "PRE-R3, as scored 2026-09-27",
        "n_cases": len(hist_ids),
        "answerable_judged": len(h_ans), "unanswerable_refused": len(h_una),
        "metrics": {k: v for k, v in ha.items() if k != "cases"},
        "g059": {"present": "g059" in ha["cases"], "n_facts": r059["n_facts"],
                 "fact_coverage": r059["fact_coverage"],
                 "full_coverage": r059["full_coverage"],
                 "per_fact": r059["per_fact"]},
    },
    "population_revised": {
        "label": "post-R3, g059 adjudicated 2026-10-12",
        "answerable": len(rev_ans), "unanswerable": len(rev_una),
        "g059": {"answerability": rev_cases["g059"]["answerability"],
                 "category": rev_cases["g059"]["category"],
                 "facts": [f["fact_id"] for f in rev_cases["g059"]["required_facts"]]},
        "note": "population counts match the historical run but ground truth differs; "
                "matching denominators do not establish comparability",
    },
    "comparability": {
        "denominators_match": len(hist_ids) == len(rev_ans) + len(rev_una),
        "ground_truth_identical": False,
        "g059_contribution_is_a_remeasurement": True,
    },
}, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {out}")
print(f"  denominators match (44 == 44): {len(hist_ids) == len(rev_ans) + len(rev_una)}")
print(f"  ground truth identical        : False")
