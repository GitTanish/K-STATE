"""Encode the hand-applied dataset corrections as declarative overlay decisions.

verify_dataset_pipeline.py replays generate_books_v2.py -> apply_case_adjudications.py
-> promote_fact_anchors.py and diffs against the SHIPPED books_v2.json. It is red
because apply_case_adjudications.py can only carry anchors and a hardcoded g083 block:
it has no mechanism for a reworded question or a corrected expected_evidence. R3's
g055/g077 corrections, the g059 Option A adjudication and the g065-f03 reword were all
applied by hand, so the replay cannot reproduce them.

Fix, non-destructive: derive each hand-corrected case from the SHIPPED file (which is
already validated by validate_fact_manifest.py) and record it as a declarative `set`
overlay, so the pipeline now reproduces what is actually shipped. No data is changed.

Existing decisions (g060, g069, g083) are preserved verbatim.

Run: .venv/Scripts/python.exe build_adjudication_overlay.py --apply
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
D = ROOT / "evaluation/datasets"
BV2 = D / "books_v2.json"
PROP = D / "books_v2_case_adjudication_2026-09-23.json"

# fields the applier will now be taught to overlay verbatim
SET_FIELDS = [
    "question", "category", "answerability", "expected_evidence",
    "reference_answer", "required_facts", "insufficient_supporting_passage",
    "evidence_pages_pdf", "expected_page_ranges", "r3_correction", "expected_book",
    "expected_verdict",
]

CASES = {
    "g055": "R3: question reworded to ask what each book says; expected_evidence "
            "replaced with the verified book2 p255-256 span; the Geron half anchored.",
    "g059": "Option A (2026-10-12): R3 rewrote the question to the Bishop-only form and "
            "verified the Bishop passage but left answerability 'unanswerable' "
            "describing the deleted cross-document comparison. Question, label and "
            "evidence corrected together.",
    "g065": "Phase 4 (2026-10-12): g065-f03 reworded to drop the editorial 'come later' "
            "meta-claim and state the EM/GMM responsibility relation.",
    "g077": "R3: expected_evidence replaced - the original string was fabricated "
            "('2018 imagenet benchmark' appears in 0 pages; the real figure is the "
            "2016 ILSVRC result).",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
    prop = json.loads(PROP.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in bv2["questions"]}

    new_decisions = []
    for cid, reason in CASES.items():
        q = by_id[cid]
        set_block = {f: q.get(f) for f in SET_FIELDS if q.get(f) is not None}
        set_block["fact_anchors"] = q.get("fact_anchors")
        set_block["gold_chunk_ids"] = q.get("gold_chunk_ids")
        set_block["gold_chunk_pos"] = q.get("gold_chunk_pos")
        decision = {
            "case_id": cid,
            "decision": "ACCEPT",
            "reason": reason,
            "source": "shipped books_v2.json, validated by validate_fact_manifest.py",
            "applied_by": "apply_r3_label_corrections.py / phase4 / g059_adjudicate.py",
            "set": set_block,
            "overlay_only": True,
        }
        new_decisions.append(decision)
        print(f"  {cid}: overlaying {len(set_block)} fields")
        for f in sorted(set_block):
            v = set_block[f]
            print(f"      {f}: {str(v)[:74]}")

    existing = prop.get("decisions") or []
    merged = existing + new_decisions
    print()
    print(f"  existing decisions preserved: {[d['case_id'] for d in existing]}")
    print(f"  total decisions now        : {[d['case_id'] for d in merged]}")

    if not args.apply:
        print("\nDRY RUN - nothing written")
        return

    shutil.copy2(PROP, D / "books_v2_case_adjudication_2026-09-23.json.bak_overlay")
    prop["decisions"] = merged
    prop["overlay_extensions"] = {
        "date": "2026-10-12",
        "purpose": "make the pipeline reproduce the shipped dataset by encoding the "
                   "hand-applied corrections as declararable overlays",
        "cases": list(CASES),
    }
    PROP.write_text(json.dumps(prop, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {PROP} (backup: .bak_overlay)")


if __name__ == "__main__":
    main()
