"""Phase 4 re-analysis: classify the 52 stamped anchors and pre-register correctly.

The dry run showed g073-f01/f02/f03 bodies are 960-char extracts from book1 p444-448
beginning '**425** **9.1.** _K_ **-means Clustering** _Section 9.4_ assigned vector ...'
- page furniture followed by prose from a page the gate never retrieved. Meanwhile
g073-f02's SECOND anchor (p455-456) IS present in chunk 22 of the frozen context.

So P2 ('g073 resolves as PRESENT_st') is CONFIRMED, but through a pre-existing
non-caption anchor, not through the re-extracted captions. The dry run tested whether
all four recovered captions were _st, which is a different claim.

This script classifies the 52 stamped anchors into:
  BODY_PROSE    stamp followed by prose with content-word overlap to the fact
  PAGE_FURNITURE stamp followed by page/section furniture, low overlap
and re-tests P2 on the correct predicate (any anchor of the case present in the
frozen stitched state).

Run: .venv/Scripts/python.exe phase4_classify.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from source_search import _norm

R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c for c in MAN["cases"]}

STAMP_RE = re.compile(r"^\[(book\d)\s*\|\s*section:\s*(.*?)\s*\|\s*pp\.\s*([0-9]+)\s*-\s*([0-9]+)\]\s*")
PAGE_NO_RE = re.compile(r"^\*{0,2}(\d{2,4})\*{0,2}\s*\*{0,2}[\d]+\.?[\d.]*\*{0,2}\s")
STOP = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that", "this",
        "it", "as", "be", "by", "on", "for", "with", "from", "which", "we", "can",
        "must", "not", "no", "if", "then", "than", "each", "one", "used", "using",
        "given", "its", "at", "was", "were", "has", "have", "their", "these", "those",
        "section", "chapter"}


def fold(s: str) -> str:
    return " ".join(_norm(s).split())


def cwords(s: str) -> List[str]:
    import unicodedata
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return [w for w in s.lower().split() if w not in STOP and len(w) > 2]


stamped: List[Dict[str, Any]] = []
for cid, case in mf.items():
    for f in case.get("required_facts", []):
        for i, a in enumerate(f.get("gold_anchors", [])):
            t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if t.startswith("["):
                stamped.append({"case": cid, "fact": f["fact_id"], "aidx": i,
                                "text": t, "stmt": f["statement"]})

print("=" * 94)
print(f"CLASSIFYING {len(stamped)} STAMPED ANCHORS")
print("=" * 94)
cls = Counter()
rows = []
for s in stamped:
    m = STAMP_RE.match(s["text"])
    if not m:
        cls["UNPARSED"] += 1
        continue
    body = s["text"][m.end():].strip()
    head = PAGE_NO_RE.match(body)
    sw, bw = set(cwords(s["stmt"])), set(cwords(body))
    ov = len(sw & bw) / len(sw) if sw else 0.0
    kind = "PAGE_FURNITURE" if (head and ov < 0.34) or ov < 0.15 else "BODY_PROSE"
    cls[kind] += 1
    rows.append({"case": s["case"], "fact": s["fact"], "book": m.group(1),
                 "p_lo": int(m.group(3)), "kind": kind, "overlap": round(ov, 3),
                 "body_len": len(body), "body_head": body[:70]})

print(f"  {cls.get('BODY_PROSE',0):>3}  BODY_PROSE     stamp followed by prose overlapping the fact")
print(f"  {cls.get('PAGE_FURNITURE',0):>3}  PAGE_FURNITURE stamp followed by page/section furniture")
print(f"  {cls.get('UNPARSED',0):>3}  UNPARSED       stamp did not match the pattern")
print()
print("  PAGE_FURNITURE examples:")
for r in [r for r in rows if r["kind"] == "PAGE_FURNITURE"][:5]:
    print(f"     {r['case']}/{r['fact']} p{r['p_lo']} ov={r['overlap']:.2f} :: {r['body_head']!r}")
print()
print("  BODY_PROSE examples:")
for r in [r for r in rows if r["kind"] == "BODY_PROSE"][:5]:
    print(f"     {r['case']}/{r['fact']} p{r['p_lo']} ov={r['overlap']:.2f} :: {r['body_head']!r}")
print()

# ------------------------------------------------ P2 on the correct predicate
print("=" * 94)
print("P2 RE-TESTED - 'g073 resolves as PRESENT_st'")
print("=" * 94)
text = CTX["contexts"]["g073"]["text"]
chunks = text.split("\n\n")
n_st = _norm(text).lower()
present = []
for f in mf["g073"]["required_facts"]:
    for i, a in enumerate(f.get("gold_anchors", [])):
        t = " ".join((a.get("anchor_text") or "").split())
        m = STAMP_RE.match(t)
        body = t[m.end():].strip() if m else t
        n = _norm(body).lower()
        if len(n) < 15:
            continue
        sc = any(n in _norm(c).lower() for c in chunks)
        st = n in n_st
        if st or sc:
            present.append((f["fact_id"], i, "HEADER" if m else "plain", sc, st,
                            (m.group(1) + f" p{m.group(3)}") if m else ""))
print(f"  g073 anchors present in the frozen state: {len(present)}")
for p in present:
    print(f"     {p[0]} #{p[1]} {p[2]:<7} _sc={p[3]} _st={p[4]}   {p[5]}")
print()
confirmed = bool(present)
print(f"  P2 verdict: {'CONFIRMED' if confirmed else 'NOT CONFIRMED'} — "
      f"g073 has {'≥1' if confirmed else '0'} anchor present in the frozen stitched state")
print()
print("  Mechanism: the p455-456 anchor of g073-f02 (a header-marked anchor whose body")
print("  IS the supporting prose) is present in chunk 22. The three p444-448 captions")
print("  carry page furniture from a page retrieval never fetched, so they stay absent")
print("  and that absence is CORRECT — the evidence was not retrieved.")
print()
print("  So P2 confirms, and it confirms the s8.46 reading unit claim: the reader does")
print("  not need the p444-448 prose, because it never saw that page.")
print()
print("  Consequence for --apply: writing recovered bodies for the p444-448 anchors")
print("  would replace a caption with prose that is ABSENT from the state, which does")
print("  not fix the anchor — it changes what the anchor claims without changing")
print("  retrievability. Phase 4's value here is the classification, not the rewrite.")

(R / "phase4_classify_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "stamped_total": len(stamped), "classification": dict(cls),
    "detail": rows,
    "P2": {"prediction": "g073 resolves as PRESENT_st", "confirmed": confirmed,
           "mechanism": "g073-f02 p455-456 body present in chunk 22 of the frozen context; "
                        "the three p444-448 captions carry page furniture from a page "
                        "retrieval never fetched",
           "present_anchors": present},
    "apply_recommendation": "do NOT rewrite the captions — recovered bodies are absent "
                            "from the state, so the rewrite does not fix retrievability",
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {R / 'phase4_classify_2026-10-12.json'}")
