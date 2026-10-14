"""Adjudicate the two disagreement cells from the offline assembly.

Cell 1  verbatim-present-but-low-noul (g071, g074, g077):
  source_search the FACT STATEMENT against the source book.
    fact verbatim in book  + anchor in gate context + low noul -> phrasing failure
      (the fact IS real evidence, stated differently; the per-fact question could
       not match it. s5.1's lexical disadvantage transferred to judging)
    fact absent from source + anchor in context            -> anchor mismatch
      (the audit's g009/g010/g015/g067 pattern)

Cell 2  absent-but-high-noul: report the negative-class members, because for a
  negative the per-fact noul reading HIGH on a deliberately-absent anchor is the
  permissive null, not a recovery.

Run: .venv/Scripts/python.exe adjudicate_cells.py
"""
from __future__ import annotations

import json
import sys
import unicodedata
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

from source_search import load, _norm  # noqa: E402
BOOKS = load()


def norm(s: str) -> str:
    return " ".join(_norm(s).split()).lower()


def norm_soft(s: str) -> str:
    """Aggressive normalisation for a paraphrase-tolerant containment test.

    The manifest statements are authored paraphrases, so an exact substring test
    will usually miss. This strips punctuation and drops very common words so a
    closer lexical overlap test is possible.
    """
    import re as _re
    t = norm(s)
    t = _re.sub(r"[^a-z0-9 ]+", " ", t)
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which"}
    return " ".join(w for w in t.split() if w not in stop)


def book_text(source: str) -> str:
    return norm(BOOKS.get(source, {}).get("pages", [""]) and
                "\n".join(BOOKS.get(source, {}).get("pages", [])))


BOOKS_NORM = {k: norm("\n".join(v["pages"])) for k, v in BOOKS.items()}


def score_overlap(stmt: str, text: str) -> float:
    words = norm_soft(stmt).split()
    if not words:
        return 0.0
    hit = sum(1 for w in words if w in text)
    return hit / len(words)


cell1 = ["g071", "g074", "g077"]
print("=" * 100)
print("CELL 1 - verbatim-present-but-low-noul")
print("=" * 100)
for cid in cell1:
    e = pc[cid]
    facts = mf.get(cid, [])
    ctx = norm(CTX["contexts"][cid]["text"])
    for i, f in enumerate(facts):
        key = f"fact_{i:02d}"
        st = (e.get("per_fact_canonical") or {}).get(key)
        if not st or st["mean"] >= 0.4:
            continue
        # is the fact's own anchor verbatim in the gate context?
        anchors = f.get("gold_anchors") or []
        anch_in = any(norm(a.get("anchor_text") or a.get("text") or "") in ctx
                      for a in anchors if a.get("anchor_text"))
        # is the fact STATEMENT lexically present in the source book?
        best = 0.0
        best_book = None
        for bk, txt in BOOKS_NORM.items():
            ov = score_overlap(f["statement"], txt)
            if ov > best:
                best, best_book = ov, bk
        anchor_books = sorted({a.get("source") for a in anchors if a.get("source")})
        print(f"{cid}/{f['fact_id']}  noul={st['mean']:.3f}")
        print(f"   anchor in gate context : {anch_in}")
        print(f"   anchor source books    : {anchor_books}")
        print(f"   fact-statement overlap : {best:.0%} of content words appear in {best_book}")
        print(f"   statement              : {f['statement'][:150]}")
        if best >= 0.75:
            verdict = "PHRASING - fact is in the source, stated differently"
        elif best >= 0.45:
            verdict = "PARTIAL OVERLAP - needs adjudication"
        else:
            verdict = "ANCHOR-MISMATCH - fact statement not in the source"
        print(f"   -> {verdict}")
        print()

cell2_neg = ["g079", "g081", "g082"]
print("=" * 100)
print("CELL 2 - absent-but-high-noul, NEGATIVE members (the permissive null)")
print("=" * 100)
for cid in cell2_neg:
    e = pc[cid]
    for i, f in enumerate(mf.get(cid, [])):
        key = f"fact_{i:02d}"
        st = (e.get("per_fact_canonical") or {}).get(key)
        if not st:
            continue
        print(f"{cid}/{f['fact_id']}: noul={st['mean']:.3f}   {f['statement'][:95]}")
    print()

print("=" * 100)
print("ANSWERABLE members of cell 2 (anchor-not-verbatim but noul high)")
print("=" * 100)
ans2 = ["g006", "g016", "g054", "g058", "g060", "g062", "g063", "g065", "g070",
        "g072", "g073", "g076", "g083"]
for cid in ans2:
    e = pc[cid]
    pf = e.get("per_fact_canonical") or {}
    if not pf:
        continue
    mn = min(v["mean"] for v in pf.values() if v)
    hi = [k for k, v in pf.items() if v["mean"] >= 0.4]
    print(f"  {cid}: min-fact noul={mn:.3f}, facts>=0.4: {len(hi)}/{len(pf)}")
