"""Settle g059's canonical question from the R3 record. Read-only."""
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
    return json.loads(q.read_text(encoding="utf-8-sig")) if q.exists() else None


bv = load("books_v2.json")
old = load("books_v2.json.bak_r3")
man = load("fact_manifest.json")
oldman = load("fact_manifest.json.bak_r3")

cur = next(c for c in bv["questions"] if c["id"] == "g059")
pre = next(c for c in old["questions"] if c["id"] == "g059")
rc = cur.get("r3_correction", [])

print("=" * 100)
print("g059 - R3 CORRECTION LEDGER (what R3 itself recorded as intended)")
print("=" * 100)
for e in rc:
    print(f"  field : {e['field']}")
    print(f"    old : {str(e['old'])[:150]}")
    print(f"    new : {str(e['new'])[:150]}")
    print(f"    why : {e['reason'][:180]}")
    print()

print("=" * 100)
print("CURRENT vs PRE-R3")
print("=" * 100)
for f in ("question", "category", "answerability", "expected_book",
          "required_sources", "expected_evidence", "reference_answer"):
    print(f"  {f}:")
    print(f"     pre-R3 : {str(pre.get(f))[:130]}")
    print(f"     current: {str(cur.get(f))[:130]}")
print()
print("  pre-R3 required_facts:")
for x in pre.get("required_facts") or []:
    print(f"     - {x[:110]}")
print("  pre-R3 fact_anchors:")
for fa in pre.get("fact_anchors") or []:
    for a in fa.get("anchors", []):
        print(f"     {fa.get('fact_id')} -> {a.get('source')} p{a.get('page')} "
              f"chunk {str(a.get('chunk_id'))[:10]}")
print()
print("  current required_facts:", cur.get("required_facts"))
print("  current fact_anchors  :", cur.get("fact_anchors"))
print("  manifest required_facts:",
      [f["fact_id"] for f in next(c for c in man["cases"]
                                  if c["case_id"] == "g059")["required_facts"]])
