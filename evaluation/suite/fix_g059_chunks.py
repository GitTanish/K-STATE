"""Write the real chunk_id / chunk_position for the two g059 anchors."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
MAN = ROOT / "evaluation/datasets/fact_manifest.json"

apply = "--apply" in sys.argv
man = json.loads(MAN.read_text(encoding="utf-8"))
case = next(c for c in man["cases"] if c["case_id"] == "g059")

# located in chunks.pkl; both spans cross a page boundary so the anchor's page
# records the page the chunk STARTS on, per the manifest's own convention
FIX = {
    "g059-f01": {
        "chunk_id": "e82c2164-8232-4ee2-9941-390383174fee",
        "chunk_position": 1482,
        "page": 462, "page_end": 463, "page_convention": "pdf_0based",
        # chunk markdown emphasises the term: '_k_ -means'
        "anchor_text": "in fact, we can derive the _k_ -means algorithm as a particular "
                       "limit of EM for Gaussian mixtures as follows",
        "note": "chunk markdown emphasises 'k' as _k_ , so the plain-text form does "
                "not appear verbatim; the normalised chunk text does",
    },
    "g059-f02": {
        "chunk_id": "02c441f8-098a-4b7b-a803-2b1ab2064889",
        "chunk_position": 1484,
        "page": 462, "page_end": 463, "page_convention": "pdf_0based",
        "anchor_text": "Thus, in this limit, we obtain a hard assignment of data points "
                       "to clusters, just as in the K-means algorithm, so that "
                       "γ(znk) →rnk where rnk is defined by (9.2).",
        "note": "the limit sentence completes on the following PDF page; the chunk "
                "holds its opening, so the span is boundary-split",
    },
}

for f in case["required_facts"]:
    fid = f["fact_id"]
    if fid not in FIX:
        continue
    fix = FIX[fid]
    for a in f["gold_anchors"]:
        a.update(fix)
    f["legacy_anchor"].update({
        "gold_chunk_ids": [fix["chunk_id"]],
        "gold_chunk_pos": [fix["chunk_position"]],
        "gold_chunk_status": "matched",
        "gold_chunk_reason": "located in chunks.pkl 2026-10-12 during the g059 "
                             "adjudication; spans a page boundary",
    })
    print(f"{fid}: chunk {fix['chunk_position']} / {fix['chunk_id'][:8]}")

if apply:
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote fact_manifest.json")
