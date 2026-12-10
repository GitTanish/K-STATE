"""Step 1 forensic audit - read only. No writes."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
D = ROOT / "evaluation/datasets"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(p):
    q = D / p
    if not q.exists():
        return None
    return json.loads(q.read_text(encoding="utf-8-sig"))


files = {
    "books_v2.bak_r3 (pre-R3)": load("books_v2.json.bak_r3"),
    "books_v2 (current)": load("books_v2.json"),
    "fact_manifest.bak_r3 (pre-R3)": load("fact_manifest.json.bak_r3"),
    "fact_manifest (current)": load("fact_manifest.json"),
}

print("=" * 104)
print("STEP 1.3  g059 ACROSS ALL FILES")
print("=" * 104)
FIELDS = ["question", "category", "answerability", "required_sources",
          "expected_book", "required_facts", "fact_anchors", "gold_chunk_ids"]
for label, obj in files.items():
    if obj is None:
        print(f"\n{label}: MISSING")
        continue
    case = next((c for c in (obj.get("questions") or obj.get("cases"))
                 if c.get("id") == "g059" or c.get("case_id") == "g059"), None)
    if not case:
        print(f"\n{label}: g059 NOT FOUND")
        continue
    print(f"\n--- {label}")
    for f in FIELDS:
        v = case.get(f)
        if isinstance(v, list):
            v = v if len(v) <= 2 else f"[{len(v)} items]"
        print(f"   {f:20}: {str(v)[:100]}")
    if len(case.get("required_facts") or []) == 2:
        for i, x in enumerate(case["required_facts"]):
            s = x if isinstance(x, str) else x.get("statement", "")
            print(f"      fact[{i}]: {s[:90]}")

print()
print("=" * 104)
print("STEP 1.2  expected_evidence ACROSS FILES for g055-f01/f02, g077-f01/f02")
print("=" * 104)
bv2 = files["books_v2 (current)"]
man = files["fact_manifest (current)"]
bv2_by = {c["id"]: c for c in bv2["questions"]}
man_by = {
    (c["case_id"], f["fact_id"]): f
    for c in man["cases"] for f in c["required_facts"]
}
for cid, fids in (("g055", ["g055-f01", "g055-f02"]),
                  ("g077", ["g077-f01", "g077-f02"])):
    q = bv2_by[cid]
    bv2_ev = q.get("expected_evidence")
    print(f"\n{cid}")
    print(f"   books_v2.expected_evidence : {str(bv2_ev)[:160]!r}")
    for fid in fids:
        f = man_by.get((cid, fid), {})
        la = f.get("legacy_anchor", {})
        la_ev = la.get("expected_evidence")
        anchors = f.get("gold_anchors") or []
        a_ev = anchors[0].get("anchor_text") if anchors else None
        print(f"   manifest[{fid}].legacy_anchor.expected_evidence:")
        print(f"      {str(la_ev)[:160]!r}")
        print(f"      match books_v2? {la_ev == bv2_ev}")
        print(f"      gold_anchors[0].source={anchors[0].get('source') if anchors else None} "
              f"page={anchors[0].get('page') if anchors else None}")
        print(f"      gold_anchors[0].anchor_text[:160]={str(a_ev)[:160]!r}")
    print(f"   insufficient note: {str(q.get('insufficient_supporting_passage'))[:120]}")

print()
print("=" * 104)
print("STEP 1.1  VALIDATOR INVARIANTS")
print("=" * 104)
v = (ROOT / "evaluation/suite/validate_fact_manifest.py").read_text(encoding="utf-8")
for m in re.finditer(r"^\s*(if .*?:)\s*$", v, re.M):
    line = m.group(1).strip()
    if any(k in line for k in ("errors.append", "!=", "not ", "== ", "len(")):
        ln = v[:m.start()].count("\n") + 1
        print(f"  L{ln}: {line[:150]}")
