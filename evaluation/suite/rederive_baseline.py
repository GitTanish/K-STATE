"""Step 1: re-derive the historical baseline metrics from the frozen judge rows.

Rules from JUDGE_PROTOCOL.md section 0 (locked before rescoring):
  fact_coverage_macro = mean over the 44 answerable cases of
                        (facts judged supported / facts required for that case)
  fact_coverage_micro = per-fact mean over all 110 answerable facts
  full_coverage_rate   = cases where every required fact is supported

Read-only against both frozen artifacts.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
R = ROOT / "evaluation" / "results"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

JUDGE = R / "atomic_gen_norefine_enumerate_k20_2026-09-26.json"
ARM = "corrective_prioritized_norefine_enumerate"

judge = json.loads(JUDGE.read_text(encoding="utf-8"))
rows = [r for r in judge["rows"] if r["arm"] == ARM]

print("=" * 96)
print("STEP 1 - RE-DERIVE THE HISTORICAL BASELINE FROM RAW ROWS")
print("=" * 96)
print(f"  rows: {len(rows)}   k_samples={judge['k_samples']}  "
      f"judged_with_context={judge['judged_with_context']}  judge={judge['judge_model']}")
print()

# ---- structural sanity ----
n_facts_total = sum(r["n_facts"] for r in rows)
print(f"  structural: n_cases={len(rows)}  sum(n_facts)={n_facts_total}")
print(f"  artifact by_arm says n_facts=110 -> {n_facts_total == 110}")
print()

# ---- full coverage -----------------------------------------------------------
full_num = sum(1 for r in rows if r["full_coverage"])
full_den = len(rows)
full_rate = full_num / full_den
print(f"  full_coverage_rate")
print(f"    numerator = sum(full_coverage)        = {full_num}")
print(f"    denominator = n_cases                 = {full_den}")
print(f"    recomputed                           = {full_rate:.4f}")
print(f"    artifact by_arm full_coverage_rate   = {judge['by_arm'][ARM]['full_coverage_rate']}")
print(f"    artifact overall full_coverage_rate  = {judge['overall']['full_coverage_rate']}")
print(f"    MATCH by_arm : {abs(full_rate - judge['by_arm'][ARM]['full_coverage_rate']) < 1e-4}")
print(f"    MATCH overall: {abs(full_rate - judge['overall']['full_coverage_rate']) < 1e-4}")
print()

# ---- macro -------------------------------------------------------------------
per_case = [(r["fact_coverage"], r["n_facts"]) for r in rows]
macro_num = sum(v for v, _ in per_case)
macro_den = len(per_case)
macro = macro_num / macro_den
print(f"  fact_coverage_macro")
print(f"    numerator = sum(fact_coverage)       = {macro_num:.4f}")
print(f"    denominator = n_cases                = {macro_den}")
print(f"    recomputed                          = {macro:.4f}")
print(f"    artifact by_arm macro               = {judge['by_arm'][ARM]['fact_coverage_macro']}")
print(f"    artifact overall macro              = {judge['overall']['fact_coverage_macro']}")
print(f"    MATCH by_arm : {abs(macro - judge['by_arm'][ARM]['fact_coverage_macro']) < 1e-4}")
print(f"    MATCH overall: {abs(macro - judge['overall']['fact_coverage_macro']) < 1e-4}")
print()

# ---- micro --------------------------------------------------------------------
supported = 0
for r in rows:
    for pf in r["per_fact"]:
        if pf["state"] == "supported":
            supported += 1
micro_den = n_facts_total
micro = supported / micro_den
print(f"  fact_coverage_micro")
print(f"    numerator = facts with state=supported = {supported}")
print(f"    denominator = sum(n_facts)             = {micro_den}")
print(f"    recomputed                            = {micro:.4f}")
print(f"    artifact by_arm micro                 = {judge['by_arm'][ARM]['fact_coverage_micro']}")
print(f"    artifact overall micro                = {judge['overall']['fact_coverage_micro']}")
print(f"    MATCH by_arm : {abs(micro - judge['by_arm'][ARM]['fact_coverage_micro']) < 1e-4}")
print(f"    MATCH overall: {abs(micro - judge['overall']['fact_coverage_micro']) < 1e-4}")
print()

# ---- g059 in both views -------------------------------------------------------
r059 = next(r for r in rows if r["case_id"] == "g059")
print("  g059 contribution to the historical baseline:")
print(f"    per-case coverage {r059['fact_coverage']} contributes "
      f"{r059['fact_coverage'] / macro_den:.4f} to the macro numerator")
print(f"    full_coverage: {r059['full_coverage']} "
      f"({'contributes 1' if r059['full_coverage'] else 'contributes 0'} of {full_num})")
print(f"    facts: {r059['n_facts']} of {micro_den} in the micro denominator")
print()

verdict = [
    ("full_coverage_rate", abs(full_rate - judge["overall"]["full_coverage_rate"]) < 1e-4),
    ("fact_coverage_macro", abs(macro - judge["overall"]["fact_coverage_macro"]) < 1e-4),
    ("fact_coverage_micro", abs(micro - judge["overall"]["fact_coverage_micro"]) < 1e-4),
]
print("=" * 96)
print("VERDICT")
print("=" * 96)
for name, ok in verdict:
    print(f"  {name:<24} {'REPRODUCED' if ok else 'DISCREPANCY'}")
print()
print(f"  structural counts: n_cases=44 OK={len(rows) == 44}, "
      f"n_facts=110 OK={n_facts_total == 110}")

out = R / "historical_baseline_rederived_2026-10-12.json"
out.write_text(json.dumps({
    "created": "2026-10-12",
    "source": {"judge": "atomic_gen_norefine_enumerate_k20_2026-09-26.json",
               "arm": ARM, "k_samples": judge["k_samples"],
               "judged_with_context": judge["judged_with_context"],
               "judge_model": judge["judge_model"]},
    "rules_source": "evaluation/JUDGE_PROTOCOL.md section 0 (locked before rescoring)",
    "rederived": {
        "n_cases": full_den, "n_facts": micro_den,
        "full_coverage": {"numerator": full_num, "denominator": full_den,
                          "rate": round(full_rate, 4)},
        "fact_coverage_macro": {"numerator": round(macro_num, 4),
                                "denominator": macro_den,
                                "rate": round(macro, 4)},
        "fact_coverage_micro": {"numerator": supported, "denominator": micro_den,
                                "rate": round(micro, 4)},
    },
    "artifact_reported": {
        "by_arm": judge["by_arm"][ARM], "overall": judge["overall"],
    },
    "verdict": {k: v for k, v in verdict},
    "g059": {"fact_coverage": r059["fact_coverage"], "full_coverage": r059["full_coverage"],
             "n_facts": r059["n_facts"],
             "macro_contribution": round(r059["fact_coverage"] / macro_den, 4)},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
