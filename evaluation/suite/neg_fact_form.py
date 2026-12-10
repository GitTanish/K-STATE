import json
import sys
import unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
R = ROOT / "evaluation" / "results"
S42 = json.loads((R / "jev_gate_step2_2026-10-12.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
pc = S42["per_case"]

NEG = [c for c, e in pc.items() if e["truth"] == "UNANSWERABLE"]
print("=" * 100)
print("EVERY negative-class required fact, with its per-fact noul")
print("=" * 100)
print(f"{'case':<7}{'fact':<12}{'noul':>7}   statement")
print("-" * 100)
abs_claims = 0
tot = 0
for cid in sorted(NEG):
    e = pc[cid]
    for i, f in enumerate(mf.get(cid, [])):
        key = f"fact_{i:02d}"
        st = (e.get("per_fact_canonical") or {}).get(key)
        if not st:
            continue
        tot += 1
        s = f["statement"]
        low = s.lower()
        is_abs = ("absent" in low or "no " in low[:6] or "never" in low
                  or "not " in low or "0 hits" in low or "only as" in low)
        if is_abs:
            abs_claims += 1
        tag = "ABSENCE-CLAIM" if is_abs else ""
        print(f"{cid:<7}{f['fact_id']:<12}{st['mean']:>7.3f}   {s[:78]}  {tag}")
print()
print(f"facts on the negative class: {tot}, of which formulated as an ABSENCE-CLAIM: {abs_claims}")
print()
abs_nouls = [ (e.get('per_fact_canonical') or {}).get(f'fact_{i:02d}', {}).get('mean')
              for cid in NEG for i, f in enumerate(mf.get(cid, []))
              if (e := pc[cid]).get('per_fact_canonical', {}).get(f'fact_{i:02d}')
              and any(w in f['statement'].lower() for w in ('absent', 'never', 'no ', '0 hits', 'only as')) ]
abs_nouls = [v for v in abs_nouls if v is not None]
pos_nouls = []
for cid in NEG:
    e = pc[cid]
    for i, f in enumerate(mf.get(cid, [])):
        st = (e.get("per_fact_canonical") or {}).get(f"fact_{i:02d}")
        if not st:
            continue
        s = f["statement"].lower()
        if not any(w in s for w in ("absent", "never", "no ", "0 hits", "only as")):
            pos_nouls.append(st["mean"])
if abs_nouls:
    print(f"ABSENCE-CLAIM facts: n={len(abs_nouls)} mean noul={sum(abs_nouls)/len(abs_nouls):.3f} "
          f"min={min(abs_nouls):.3f} max={max(abs_nouls):.3f}")
if pos_nouls:
    print(f"POSITIVE-CLAIM facts on negatives: n={len(pos_nouls)} mean noul={sum(pos_nouls)/len(pos_nouls):.3f} "
          f"min={min(pos_nouls):.3f} max={max(pos_nouls):.3f}")
print()
print(">> per-fact noul asks 'is this statement supported by the evidence?'. For a")
print("   negative-case fact phrased as an ABSENCE claim, YES is the correct answer AND")
print("   it means the question is unanswerable. The per-fact arm therefore reads")
print("   'supported' on exactly the facts that should cause refusal.")
