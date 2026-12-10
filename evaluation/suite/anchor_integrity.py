"""Quantify the two s8.41 method weaknesses that g074 exposed.

W1  ANCHOR-TO-FACT MISMATCH: a fact is marked PRESENT when ANY of its anchors is in
    the context. g074-f03 is PRESENT via a p153 anchor about Gaussian priors and
    weight decay - which is f02's evidence - while the anchor for its actual statement
    (the p133 definition) is absent. The check certifies a witness, not the fact.

W2  BOUNDARY-SPLIT: a span present in the STITCHED text but in no single chunk. The
    reading unit is the chunk, so the judge never sees the span whole. s8.41's
    stitched check cannot see this.

Run: .venv/Scripts/python.exe anchor_integrity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}

ctx_raw = {cid: v["text"] for cid, v in CTX["contexts"].items()}
ctx_stitched = {cid: " ".join(t.split()) for cid, t in ctx_raw.items()}
ctx_chunks = {cid: t.split("\n\n") for cid, t in ctx_raw.items()}

tot_anchors = mixed_facts = boundary = 0
mixed_list: List[str] = []
boundary_list: List[str] = []
mismatch_risk: List[str] = []

for cid, facts in mf.items():
    if cid not in ctx_stitched:
        continue
    for f in facts:
        anchors = f.get("gold_anchors") or []
        if not anchors:
            continue
        tot_anchors += len(anchors)
        presence = []
        for a in anchors:
            s = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(s) < 15:
                presence.append(("short", None))
                continue
            st = s.lower() in ctx_stitched[cid].lower()
            ch = any(s.lower() in c.lower() for c in ctx_chunks[cid])
            presence.append(("stitched" if st else "absent", ch))
            if st and not ch:
                boundary += 1
                boundary_list.append(f"{cid}/{f['fact_id']}")
        states = {p for p, _ in presence if p != "short"}
        if len(states) > 1:
            # some anchors present, some absent -> the PRESENT one carries the verdict
            mixed_facts += 1
            mixed_list.append(f"{cid}/{f['fact_id']}")
            mismatch_risk.append(f"{cid}/{f['fact_id']}")

print("=" * 96)
print("s8.41 METHOD INTEGRITY - two weaknesses g074 exposed")
print("=" * 96)
print(f"W2  BOUNDARY-SPLIT: span in stitched text but in NO single chunk")
print(f"    anchors affected: {boundary} of {tot_anchors} ({boundary/tot_anchors:.1%})")
print(f"    cases: {len(set(b.split('/')[0] for b in boundary_list))} "
      f"-> {sorted(set(b.split('/')[0] for b in boundary_list))}")
print()
print(f"W1  ANCHOR-TO-FACT MISMATCH: facts where SOME anchors are present and others are")
print(f"    absent, so the present witness carries the class verdict for the fact")
print(f"    facts affected: {mixed_facts} -> {sorted(mixed_list)}")
print()
print(">> W1 is the one that produced the wrong g074 verdict: g074-f03 was marked")
print("   PRESENT via a weight-decay anchor while the anchor for its own statement")
print("   (the regularization definition) was absent from the context. Jev's 0.05 was")
print("   the CORRECT answer and the fact is anchor-mismatched, not reader-failed.")
print()

print("=" * 96)
print("Consequence for the four A3 refusals under AND_noul_coll")
print("=" * 96)
print("   g062  REACHED          -> input side")
print("   g074  ANCHOR-MISMATCH -> input side (its evidence was never in context)")
print("   g076  REACHED          -> input side")
print("   g083  RANKED-OUT       -> input side")
print("   => all four refusals are correct-given-context. No reader failure remains,")
print("      so 'swap the reader' is dead as a remediation path.")
print()

print("=" * 96)
print("s8.41 VERBATIM class, corrected for W2")
print("=" * 96)
v_total = v_boundary = 0
for cid, facts in mf.items():
    if cid not in ctx_stitched:
        continue
    for f in facts:
        rel = [a for a in (f.get("gold_anchors") or [])
               if not (a.get("anchor_text") or "").startswith("[")]
        use = rel or (f.get("gold_anchors") or [])
        if not use:
            continue
        ok = any(" ".join((a.get("anchor_text") or a.get("text") or "").split()).lower()
                 in ctx_stitched[cid].lower() for a in use
                 if len(" ".join((a.get("anchor_text") or "").split())) >= 15)
        if ok:
            v_total += 1
            if f"{cid}/{f['fact_id']}" in boundary_list:
                v_boundary += 1
print(f"  facts classed VERBATIM by s8.41 (stitched)      : {v_total}")
print(f"  of those, span not in ANY single chunk (W2)     : {v_boundary} "
      f"({v_boundary/v_total:.1%})")
print("  -> the VERBATIM class overstates what the judge can read whole.")

(R / "anchor_integrity_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "W2_boundary_split": {"anchors": boundary, "of_total": tot_anchors,
                          "cases": sorted(set(b.split("/")[0] for b in boundary_list)),
                          "facts": boundary_list},
    "W1_mixed_presence_facts": sorted(mixed_list),
    "verbatim_class_size": v_total,
    "verbatim_affected_by_W2": v_boundary,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'anchor_integrity_2026-10-12.json'}")
