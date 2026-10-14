"""Decompose the violated fabrication prediction before accepting the aggregate.

11 of 24 quotes were scored ABSENT from the state. Given this session's
representation-mismatch family (hyphens at line breaks, curly quotes, unicode
subscripts), a fabricated verdict is only trustworthy after ruling out a rendering
difference. Classify each absent quote:

  TRUE_ABSENCE   the quoted content is not in the context at all
  RENDER_MISMATCH it matches after a stronger fold (unquote punctuation, fold
                  unicode sub/superscripts, strip markdown emphasis, drop
                  stopword-insensitive comparison)
  UNTESTABLE     too short to judge

Run: .venv/Scripts/python.exe decompose_fabrication.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
PRE = json.loads((R / "citation_probe_2026-10-12.json").read_text(encoding="utf-8"))
HYPHENS = ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015",
           "\u2212", "\u00ad", "\ufe63", "\uff0d"]


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for h in HYPHENS:
        s = s.replace(h, "")
    s = s.replace("-", "")
    return " ".join(s.split()).lower()


QUOTE_MARKS = " \"\u201c\u201d\u201e\u00ab\u00bb'`\u2018\u2019\u02bc"


def fold2(s: str) -> str:
    """Stronger fold: additionally drop every quote mark, markdown emphasis, and
    collapse unicode punctuation to spaces."""
    s = fold(s)
    s = "".join(" " if ch in QUOTE_MARKS else ch for ch in s)
    s = s.replace("*", " ").replace("_", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def content_words(s: str) -> List[str]:
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which",
            "we", "can", "must", "not", "no", "if", "then", "than", "each", "one",
            "when", "any", "you", "your", "i", "s", "t"}
    return [w for w in fold2(s).split() if w not in stop and len(w) > 2]


absents = []
for case, m in PRE["citations"]["per_case"].items():
    for q in m["quotes"]:
        if q["class"] == "ABSENT":
            absents.append((case, q["quote"]))
for case, m in PRE["arm3"].items():
    for q in m["quotes"]:
        if q["class"] == "ABSENT":
            absents.append((case, q["quote"]))

print("=" * 98)
print(f"DECOMPOSING {len(absents)} ABSENT QUOTES")
print("=" * 98)
cls = Counter()
details = []
for case, quote in absents:
    # use the same context the probe used
    src = case if case in CTX["contexts"] else case.split("/")[0]
    ctx = CTX["contexts"].get(src, {}).get("text", "")
    if len(quote.split()) < 4:
        k = "UNTESTABLE"
    elif fold2(quote) in fold2(ctx):
        k = "RENDER_MISMATCH"
    else:
        # longest common run of content words
        cw = content_words(quote)
        ccw = set(content_words(ctx))
        hit = sum(1 for w in cw if w in ccw)
        frac = hit / len(cw) if cw else 0
        k = "PARTIAL" if frac >= 0.8 else "TRUE_ABSENCE"
        details.append((case, frac, quote))
    cls[k] += 1
    print(f"  {k:<15} {case:<10} {quote[:88]!r}")
print()
print("  class counts:", dict(cls))
print()
true_abs = cls.get("TRUE_ABSENCE", 0)
tot = len(absents)
print(f"  >> TRUE_ABSENCE      : {true_abs}/{tot} = {true_abs/tot:.0%}" if tot else "  none")
print(f"  >> RENDER_MISMATCH   : {cls.get('RENDER_MISMATCH', 0)}/{tot} "
      f"-> the comparator, not the generator, was wrong for these")
print(f"  >> PARTIAL           : {cls.get('PARTIAL', 0)}/{tot} -> assembled from "
      f"present words but not a contiguous span")
print()
n_quotes = sum(m["n_quotes"] for m in PRE["citations"]["per_case"].values()) + \
    sum(m["n_quotes"] for m in PRE["arm3"].values())
n_faithful = sum(m["faithful_st"] for m in PRE["citations"]["per_case"].values()) + \
    sum(m["faithful_st"] for m in PRE["arm3"].values())
print(f"  recomputed fabrication rate excluding RENDER_MISMATCH:")
print(f"     as scored         : {tot}/{n_quotes} = {tot/n_quotes:.3f}")
print(f"     render-mismatch-only excluded : {(tot - cls.get('RENDER_MISMATCH',0))}/{n_quotes} = "
      f"{(tot - cls.get('RENDER_MISMATCH',0))/n_quotes:.3f}")
print(f"     render+partial excluded       : {true_abs}/{n_quotes} = {true_abs/n_quotes:.3f}")
print()
print("  -> whichever line is quoted, the comparator must be named beside it. The")
print("     current fold handles hyphens but NOT quote marks, markdown emphasis, or")
print("     assembled spans, and those are exactly the generator's habits.")

(R / "fabrication_decomposition_2026-10-12.json").write_text(json.dumps({
    "n_absent": tot, "n_quotes": n_quotes, "n_faithful": n_faithful,
    "classes": dict(cls),
    "fabrication_rate_as_scored": round(tot / n_quotes, 4),
    "fabrication_rate_render_excluded": round((tot - cls.get("RENDER_MISMATCH", 0)) / n_quotes, 4),
    "fabrication_rate_true_absence": round(true_abs / n_quotes, 4),
    "absent_detail": [{"case": c, "quote": q[:150]} for c, q in absents],
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {R / 'fabrication_decomposition_2026-10-12.json'}")
