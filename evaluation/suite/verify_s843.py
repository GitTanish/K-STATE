"""Verify-before-believing, applying the new standing check to s8.43.

V1  Cell 2's "six of thirteen read >=0.66" - is that over the per-fact base (6) or
    the collective base (13)? If 13, collective values are standing in for fact values
    (the bug fixed in scoring) and s8.43 carries the mixed base forward.
V2  Which four cases does AND_noul_coll at tau=0.1 refuse? If they are g062, g083,
    g072, g073 then every remaining false abstain is correct-given-context.
V3  A3 conditional on the s8.41 class, so the production-relevant split is explicit.

Run: .venv/Scripts/python.exe verify_s843.py
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
S42 = json.loads((R / "jev_gate_step2_2026-10-12.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
pc = S42["per_case"]

NEG = sorted(c for c, e in pc.items() if e["truth"] == "UNANSWERABLE")
with_facts = [c for c in NEG if mf.get(c)]

print("=" * 92)
print("V1 - Cell 2 base check: per-fact readings on the negative class")
print("=" * 92)
print(f"negatives total           : {len(NEG)}")
print(f"negatives with facts      : {len(with_facts)}  -> {with_facts}")
print(f"negatives without facts   : {len(NEG) - len(with_facts)}  -> "
      f"{sorted(set(NEG) - set(with_facts))}")
print()

fact_nouls, coll_nouls = [], []
for cid in with_facts:
    e = pc[cid]
    pf = e.get("per_fact_canonical") or {}
    for k, v in pf.items():
        if k.startswith("fact_"):
            fact_nouls.append((cid, k, v["mean"]))
    coll_nouls.append((cid, (e.get("collective_canonical") or {}).get("mean")))

print(f"PER-FACT readings on negative class : n={len(fact_nouls)}")
hi_fact = [(c, k, v) for c, k, v in fact_nouls if v >= 0.66]
print(f"   of which noul >= 0.66             : {len(hi_fact)} of {len(fact_nouls)}")
for c, k, v in sorted(hi_fact, key=lambda x: -x[2]):
    stmt = [f["statement"] for f in mf[c] if f["fact_id"] == mf[c][int(k[-2:])]["fact_id"]]
    print(f"      {c}/{k}: {v:.3f}  {stmt[0][:70] if stmt else ''}")
print()
print(f"COLLECTIVE readings on all 13 negatives : n={len(coll_nouls)}")
hi_coll = [(c, v) for c, v in coll_nouls if v is not None and v >= 0.66]
print(f"   of which noul >= 0.66                : {len(hi_coll)} of 13")
print()
print(">> s8.43 said 'six of thirteen read noul >= 0.66'. If the count above is over")
print(f"   n={len(coll_nouls)} (collective), s8.43 mixed bases and must be corrected.")
print(f"   Over the per-fact base the count is {len(hi_fact)} of {len(fact_nouls)}.")
print()

print("=" * 92)
print("V2 - which cases does AND_noul_coll at tau=0.1 refuse?")
print("=" * 92)
tau = 0.1
tau_c = 0.20
refused, fn, skipped = [], [], []
for cid, e in pc.items():
    coll = (e.get("collective_canonical") or {}).get("mean")
    facts = mf.get(cid, [])
    if not facts or coll is None:
        skipped.append(cid)
        continue
    pf = e.get("per_fact_canonical") or {}
    vals = [v["mean"] for k, v in pf.items() if k.startswith("fact_")]
    if not vals:
        skipped.append(cid)
        continue
    pred = (min(vals) >= tau) and (coll >= tau_c)
    truth = e["truth"] == "ANSWERABLE"
    if not pred:
        refused.append(cid)
        if truth:
            fn.append(cid)
print(f"refused by AND_noul_coll (tau=0.1): {len(refused)} -> {sorted(refused)}")
print(f"of which truth=ANSWERABLE (false abstains): {len(fn)} -> {sorted(fn)}")
print(f"skipped (fact-less or no readings): {len(skipped)} -> {sorted(skipped)}")
print()

ref = json.loads((R / "presence_class_refined_2026-10-12.json").read_text(encoding="utf-8"))


def cls_of(cid):
    g = ref.get(cid, {}).get("gate", {})
    return g.get("class_reliable_only") or "no-reliable-anchor"


print("class of each remaining false abstain:")
for cid in sorted(fn):
    print(f"   {cid}: {cls_of(cid)}")
print()

print("=" * 92)
print("V3 - A3 conditional on s8.41 class")
print("=" * 92)
allcases = sorted(pc)
groups: Dict[str, list] = {}
for cid in allcases:
    e = pc[cid]
    if e["truth"] != "ANSWERABLE":
        continue
    c = cls_of(cid)
    coll = (e.get("collective_canonical") or {}).get("mean")
    pf = e.get("per_fact_canonical") or {}
    vals = [v["mean"] for k, v in pf.items() if k.startswith("fact_")]
    ans_noul = (min(vals) >= tau and coll >= tau_c) if (vals and coll is not None) else None
    groups.setdefault(c, []).append((cid, ans_noul))
for c in sorted(groups):
    rows = groups[c]
    n = len(rows)
    n_ans = sum(1 for _, a in rows if a)
    n_unk = sum(1 for _, a in rows if a is None)
    print(f"  {c:<22} n={n:<3} answered-by-gate={n_ans:<3} refused={n - n_ans - n_unk:<3} "
          f"unevaluable={n_unk}")
print()
tot = sum(len(v) for v in groups.values())
tot_ref = sum(1 for v in groups.values() for _, a in v if a is False)
print(f"  TOTAL answerable evaluable: {tot} | answered: {sum(1 for v in groups.values() for _,a in v if a)}"
      f" | refused: {tot_ref} -> A3 = {tot_ref}/{tot} = {tot_ref/tot:.1%}")
