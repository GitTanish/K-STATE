import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

import assembly_offline as A  # noqa: E402

sides, warns = A.gate_sides()
pc = A.pc
mf = A.mf

print("=" * 92)
print("Presence + noul for every case that any leg has trouble with")
print("=" * 92)
print(f"{'case':<7}{'truth':<14}{'minfact noul':>13}{'presence':>10}{'coll noul':>11}  detail")
print("-" * 92)
focus = ["g060", "g062", "g069", "g072", "g073", "g074", "g075", "g071", "g076", "g083",
         "g052", "g057", "g063", "g065", "n001", "g059"]
for cid in focus:
    e = pc[cid]
    facts = mf.get(cid, [])
    if not facts:
        coll = (e.get("collective_canonical") or {}).get("mean")
        ch = e.get("choice_canonical", {})
        print(f"{cid:<7}{e['truth']:<14}{'(no facts)':>13}{'-':>10}{coll if coll else '-':>11}  "
              f"choice {ch.get('true')}T/{ch.get('false')}F")
        continue
    pf = e.get("per_fact_canonical") or {}
    if not pf:
        continue
    mn = min(v["mean"] for v in pf.values() if v)
    lows = [(k, round(v["mean"], 3)) for k, v in pf.items() if v["mean"] < 0.4]
    pres = []
    for f in facts:
        p, how = A.fact_present(cid, f)
        pres.append((f["fact_id"], p, how))
    any_low_present = any(p for _, p, _ in pres) and any(mn < 0.4 for _ in [0])
    coll = (e.get("collective_canonical") or {}).get("mean")
    detail = ", ".join(f"{k}={h}" for k, _, h in pres)
    print(f"{cid:<7}{e['truth']:<14}{mn:>13.3f}{'ALL' if all(p for _, p, _ in pres) else 'SOME':>10}"
          f"{coll if coll else 0:>11.3f}  {detail}")
print()
print("low-noul facts (noul<0.4) with their presence verdict:")
for cid in focus:
    e = pc[cid]
    for f in mf.get(cid, []):
        st = (e.get("per_fact_canonical") or {}).get(f["fact_id"], {})
        if not st or st["mean"] >= 0.4:
            continue
        p, how = A.fact_present(cid, f)
        print(f"  {cid}/{f['fact_id']}: noul={st['mean']:.3f} presence={p} ({how})")
        print(f"      stmt: {f['statement'][:100]}")
print()

print("=" * 92)
print("FULL COMPOSITION TABLE (A3 base 43 answerable-with-facts, A4 base 6 negatives-with-facts)")
print("=" * 92)
for rule in ("noul_only", "AND_noul_presence", "OR_noul_presence", "AND_noul_coll", "AND_all3"):
    print(f"--- {rule}")
    print(f"    {'tau':>5}{'A3':>16}{'A4':>14}")
    for tau in [i / 20 for i in range(21)]:
        r = A.eval_rule(rule, tau, 0.20)
        if r["A3_base"] == 0:
            continue
        ok = (r["A3_rate"] or 0) <= 0.10 and (r["A4_rate"] or 0) <= 0.15
        if tau in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            print(f"    {tau:>5}{r['A3']}/{r['A3_base']}={r['A3_rate']:>7.0%}   "
                  f"{r['A4']}/{r['A4_base']}={r['A4_rate']:>6.0%}  {'PASS' if ok else ''}")
    print()
