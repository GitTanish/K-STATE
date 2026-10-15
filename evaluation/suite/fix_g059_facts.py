"""Give the restored g059 facts the fields validate_fact_manifest.py reads."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
MAN = ROOT / "evaluation/datasets/fact_manifest.json"

EV = ("Whereas the K-means algorithm performs a hard assignment of data points to "
      "clusters, in which each data point is associated uniquely with one cluster, "
      "the EM algorithm makes a soft assignment based on the posterior probabilities. "
      "In fact, we can derive the K-means algorithm as a particular limit of EM for "
      "Gaussian mixtures")

apply = "--apply" in sys.argv
man = json.loads(MAN.read_text(encoding="utf-8"))
case = next(c for c in man["cases"] if c["case_id"] == "g059")

for f in case["required_facts"]:
    f.setdefault("legacy_anchor", {}).update({
        "expected_book": "book1",
        "evidence_pages_pdf": [463, 464],
        "expected_evidence": EV,
        "gold_chunk_ids": [],
        "gold_chunk_pos": [],
        "gold_chunk_status": "adjudicated_from_source",
        "gold_chunk_reason": "Option A: question and label corrected together from the "
                             "R3 record; anchors verified against source_search pages "
                             "463/464",
    })
    f["adjudication_status"] = "adjudicated"
    print(f"{f['fact_id']}: legacy_anchor + adjudication_status now present")

if apply:
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote fact_manifest.json")
