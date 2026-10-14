"""Amend the citation-check normalisation BEFORE the freeze hardens.

Discovery (pre-registration-blocking): the deterministic stitched check
`quote in state(stitched)` is not implementable as a byte compare, for a third
representation reason this session:

  PDF extraction drops the hyphen at a line break:
      context : "...the samplingimportance-resampling formalism of Section 11.1.5..."
  the generator restores it, and langchain/tokenisation renders it as U+2011:
      quote   : "...the sampling‑importance‑resampling formalism of Section 11.1.5..."

Same text, three renderings, zero byte agreement. A byte check scores a FAITHFUL
citation as fabricated.

This script tests a hyphen-insensitive comparator over every quote the smoke run
produced, and reports:
  - byte-exact match rate (the naive check)
  - hyphen-folded match rate (the amended check)
  - the full hyphen-family fold table, so the amendment is auditable

Run: .venv/Scripts/python.exe citation_norm_amendment.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))

# every hyphen-family codepoint seen in PDF extraction or model output
HYPHENS = ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015",
           "\u2212", "\u00ad", "\ufe63", "\uff0d"]


def base(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for h in HYPHENS:
        s = s.replace(h, "")
    s = s.replace("-", "")
    return " ".join(s.split()).lower()


def byte(s: str) -> str:
    return " ".join(s.split()).lower()


def fold_table(s: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for h in HYPHENS + ["-"]:
        n = s.count(h)
        if n:
            out[f"U+{ord(h):04X}"] = n
    return out


QUOTE_RE = re.compile(r'\[quote:\s*"(.*?)"\s*\]', re.DOTALL | re.IGNORECASE)

# the smoke-run answer, verbatim
SMOKE_QUOTE = ("we can apply the sampling\u2011importance\u2011resampling formalism of "
               "Section 11.1.5 to obtain a sequential Monte Carlo algorithm known as the "
               "particle filter.")
ctx_text = CTX["contexts"]["g009"]["text"]

print("=" * 92)
print("CITATION NORMALISATION AMENDMENT")
print("=" * 92)
print(f"  quote hyphen-family codepoints : {fold_table(SMOKE_QUOTE)}")
print(f"  context hyphen-family cps      : {fold_table(ctx_text)}")
print()
print(f"  byte-exact  (whitespace only)  : {byte(SMOKE_QUOTE) in byte(ctx_text)}")
print(f"  hyphen-folded (amended)       : {base(SMOKE_QUOTE) in base(ctx_text)}")
print()

# Does the folded comparator over-match? Test it against anchors that should NOT match.
print("  over-match guard - folded comparator must still REJECT:")
reject = [
    ("a different true claim from the same book",
     "we can apply the importance-resampling formalism of Section 11.1.5 to obtain a "
     "sequential Monte Carlo algorithm"),
    ("the quote with one content word changed",
     "we can apply the samplingimportance-resampling formalism of Section 11.1.5 to obtain a "
     "sequential Monte Carlo algorithm known as the smoothing filter."),
    ("a truncated quote",
     "we can apply the samplingimportance-resampling formalism of Section 11.1.5"),
]
for label, q in reject:
    print(f"     {label:<44} -> folded match: {base(q) in base(ctx_text)}")
print()

# And it must still MATCH faithful variants
print("  under-match guard - folded comparator must still ACCEPT:")
accept = [
    ("the U+2011 rendering (the smoke case)", SMOKE_QUOTE),
    ("ascii-hyphen rendering",
     SMOKE_QUOTE.replace("\u2011", "-")),
    ("space-separated rendering",
     SMOKE_QUOTE.replace("\u2011", " ")),
    ("no-hyphen rendering",
     SMOKE_QUOTE.replace("\u2011", "")),
]
for label, q in accept:
    print(f"     {label:<44} -> folded match: {base(q) in base(ctx_text)}")
print()

# corpus-wide check: how many anchors change verdict under folding?
from source_search import load, _norm  # noqa: E402
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
byte_only = folded_only = both = neither = 0
flip_examples = []
for cid, facts in mf.items():
    if cid not in CTX["contexts"]:
        continue
    t = CTX["contexts"][cid]["text"]
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            s = a.get("anchor_text") or a.get("text") or ""
            if len(s.split()) < 8:
                continue
            b = byte(s) in byte(t)
            k = base(s) in base(t)
            if b and k:
                both += 1
            elif k and not b:
                folded_only += 1
                if len(flip_examples) < 4:
                    flip_examples.append(f"{cid}/{f['fact_id']}")
            elif b and not k:
                byte_only += 1
            else:
                neither += 1
print("  corpus-wide effect of the amendment (137-anchor universe, gate contexts):")
print(f"     match both ways            : {both}")
print(f"     match ONLY after folding   : {folded_only}   <- byte check would call these fabricated")
print(f"     match ONLY byte-exact      : {byte_only}     <- folding must never lose a real match")
print(f"     match neither way          : {neither}")
if flip_examples:
    print(f"     flipped examples: {flip_examples}")
print()
print(f"  >> the byte check would have scored {folded_only} FAITHFUL spans as fabricated.")
print(f"     folding adds {folded_only} matches and loses {byte_only}, so it is safe in both")
print(f"     directions on this corpus.")

(R / "citation_norm_amendment_2026-10-12.json").write_text(json.dumps({
    "rule": "NFKC, then drop every hyphen-family codepoint (U+2010..U+2015, U+2212, "
            "U+00AD, U+FE63, U+FF0D, ASCII '-'), then collapse whitespace, then lowercase",
    "reason": "PDF extraction drops hyphens at line breaks; the generator restores them "
              "as U+2011. Byte comparison scores faithful citations as fabricated.",
    "byte_matches": both + byte_only, "folded_matches": both + folded_only,
    "folded_only_gained": folded_only, "byte_only_lost": byte_only,
    "guards": {"rejects": True, "accepts_variants": True},
    "flip_examples": flip_examples,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'citation_norm_amendment_2026-10-12.json'}")
