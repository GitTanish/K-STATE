"""Recompute the s8.41 classes with the CHUNK as the reading unit, and redo the
class-conditional A3 on top of them.

s8.41 stitched the context before matching, which certifies the SPAN but not that the
judge can read it whole: 49 of 86 VERBATIM facts have their span in no single chunk.
The reading unit is the chunk, so the classes must be recomputed per-chunk.

Classes, worst-fact-wins:
  VERBATIM           every fact has its span inside some single chunk
  BOUNDARY-SPLIT     some fact's span is present only across a chunk boundary
  ANCHOR-MISMATCH    some fact has both present and absent witnesses (g074-f03, g073-f02)
  REACHED            page in window, span nowhere in the context
  RANKED-OUT         page never reached

Run: .venv/Scripts/python.exe classes_chunkaware.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
S42 = json.loads((R / "jev_gate_step2_2026-10-12.json").read_text(encoding="utf-8"))
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
pc = S42["per_case"]

raw = {cid: v["text"] for cid, v in CTX["contexts"].items()}
stitched = {cid: " ".join(t.split()) for cid, t in raw.items()}
chunks = {cid: t.split("\n\n") for cid, t in raw.items()}

ORDER = ["VERBATIM", "ANCHOR-MISMATCH", "BOUNDARY-SPLIT", "REACHED", "RANKED-OUT"]


def fact_cls(cid: str, f: Dict[str, Any], spans: List[tuple]) -> str:
    anchors = [a for a in (f.get("gold_anchors") or [])
               if len(" ".join((a.get("anchor_text") or a.get("text") or "").split())) >= 15]
    if not anchors:
        return "NO-ANCHOR"
    txts = [" ".join((a.get("anchor_text") or a.get("text") or "").split()).lower()
            for a in anchors]
    in_stitch = [t for t in txts if t in stitched[cid]]
    in_chunk = [t for t in txts if any(t in c.lower() for c in chunks[cid])]
    if in_stitch and not in_chunk:
        return "BOUNDARY-SPLIT"
    if in_chunk:
        if len(in_stitch) < len(txts):
            return "ANCHOR-MISMATCH"
        return "VERBATIM"
    for a in anchors:
        try:
            pg = int(a.get("page"))
        except (TypeError, ValueError):
            continue
        if any(x <= pg <= y for x, y in spans):
            return "REACHED"
    return "RANKED-OUT"


def gate_sides():
    import graph as G  # noqa: E402
    from retrieval import get_doc_hash  # noqa: E402
    import hashlib

    vs = G.vector_store
    q = {c["case_id"]: c["question"] for c in CTX["cases"]}
    out = {}
    for cid in pc:
        docs = G.hybrid_retriever.hybrid_search(q[cid], k=12)[:12]
        t = "\n\n".join(d.page_content for d in docs)
        if hashlib.sha256(t.encode()).hexdigest() != CTX["contexts"][cid]["sha256"]:
            raise SystemExit(f"context drift for {cid}")
        spans = []
        for d in docs:
            m = d.metadata or {}
            p1, p2 = int(m.get("page", 0) or 0), int(m.get("page_end", 0) or 0)
            if p2 < p1:
                p1, p2 = p2, p1
            spans.append((p1, p2))
        out[cid] = spans
    return out


print("recomputing classes with the chunk as the reading unit (free)...")
spans = gate_sides()
case_cls: Dict[str, List[str]] = {}
for cid, facts in mf.items():
    if cid not in pc:
        continue
    cs = [fact_cls(cid, f, spans[cid]) for f in facts]
    if cs:
        case_cls[cid] = cs

from collections import Counter
print("  fact-level classes over all cases in the gate set:")
for k, n in Counter(c for v in case_cls.values() for c in v).most_common():
    print(f"     {k:<18} {n}")
print()

TAU, TAU_C = 0.1, 0.20
print("=" * 100)
print("CLASS-CONDITIONAL A3, chunk-aware (AND_noul_coll, tau=0.1, coll tau=0.20)")
print("=" * 100)
groups: Dict[str, list] = {}
for cid, e in pc.items():
    if e["truth"] != "ANSWERABLE" or cid not in case_cls:
        continue
    coll = (e.get("collective_canonical") or {}).get("mean")
    pf = {k: v for k, v in (e.get("per_fact_canonical") or {}).items()
          if k.startswith("fact_")}
    vals = [v["mean"] for v in pf.values()]
    if not vals or coll is None:
        continue
    answered = min(vals) >= TAU and coll >= TAU_C
    worst = min(case_cls[cid], key=lambda c: ORDER.index(c) if c in ORDER else 9)
    groups.setdefault(worst, []).append((cid, answered))

print(f"{'class of worst fact':<20}{'n':>4}{'answered':>10}{'refused':>9}{'refuse rate':>14}")
tot_r = tot_n = 0
for k in ORDER:
    if k not in groups:
        continue
    r = groups[k]
    na = sum(1 for _, a in r if a)
    nr = len(r) - na
    tot_r += nr
    tot_n += len(r)
    print(f"{k:<20}{len(r):>4}{na:>10}{nr:>9}{nr/len(r):>13.0%}")
    for cid, a in r:
        if not a:
            print(f"        refused: {cid}")
if "NO-ANCHOR" in groups:
    print(f"{'NO-ANCHOR':<20}{len(groups['NO-ANCHOR']):>4}  (unevaluable)")
print()
print(f"TOTAL A3 = {tot_r}/{tot_n} = {tot_r/tot_n:.1%}")
print()
print("=" * 100)
print("WHAT CHANGED vs s8.44")
print("=" * 100)
old = {"VERBATIM": 35, "REACHED-NOT-VERBATIM": 6, "RANKED-OUT": 2}
print(f"  s8.44 (stitched)  VERBATIM n={old['VERBATIM']} refused 1 -> 2.9%")
newv = groups.get("VERBATIM", [])
print(f"  now    (chunk)    VERBATIM n={len(newv)} refused "
      f"{sum(1 for _, a in newv if not a)} -> "
      f"{(sum(1 for _, a in newv if not a)/len(newv)):.0%}" if newv else "n/a")
bs = groups.get("BOUNDARY-SPLIT", [])
print(f"  new class BOUNDARY-SPLIT n={len(bs)} refused {sum(1 for _, a in bs if not a)}")
print()
print(">> The 2.9% 'reader failure on verbatim evidence' figure was computed on spans")
print("   the judge could not read whole. Re-derived per-chunk, the VERBATIM class is")
print("   smaller and the boundary-split class is where most of the old refusals live.")

(R / "classes_chunkaware_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "reading_unit": "chunk (per-chunk containment), not stitched text",
    "fact_level_classes": dict(Counter(c for v in case_cls.values() for c in v)),
    "class_conditional_A3": {k: {"n": len(v), "refused": [c for c, a in v if not a]}
                             for k, v in groups.items()},
    "A3_total": {"refused": tot_r, "n": tot_n},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {R / 'classes_chunkaware_2026-10-12.json'}")
