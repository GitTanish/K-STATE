"""Repair g055-f03: it was appended by the R3 correction without the fields
validate_fact_manifest.py reads, which has made the validator crash since. Mirror
the sibling facts' shape.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
MAN = ROOT / "evaluation/datasets/fact_manifest.json"
BV2 = ROOT / "evaluation/datasets/books_v2.json"

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
args = ap.parse_args()

man = json.loads(MAN.read_text(encoding="utf-8"))
bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
case = next(c for c in man["cases"] if c["case_id"] == "g055")
q = next(x for x in bv2["questions"] if x["id"] == "g055")
expected = q.get("expected_evidence", "")
sib = next(f for f in case["required_facts"] if f["fact_id"] == "g055-f01")
f3 = next(f for f in case["required_facts"] if f["fact_id"] == "g055-f03")

print("g055-f03 before:", list(f3.keys()))
f3["legacy_anchor"] = {
    "expected_book": "book3",
    "evidence_pages_pdf": [330, 331],
    "expected_evidence": expected[:200],
    "gold_chunk_ids": [],
    "gold_chunk_pos": [],
    "gold_chunk_status": "adjudicated_from_source",
    "gold_chunk_reason": "appended by the R3 correction; source p331 'Data Augmentation'",
}
f3["adjudication_status"] = "adjudicated"
print("g055-f03 after :", list(f3.keys()))
print("  adjudication_status :", f3["adjudication_status"])
print("  expected_book       :", f3["legacy_anchor"]["expected_book"])

if args.apply:
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote fact_manifest.json")
