"""Mutation-based negative authorer: property-based testing against the corpus.

The boundary-class negative is scarce because it is hand-written. It does not have to be.
Take a VERIFIED anchor span from the manifest and apply a typed mutation:

  numeric       4.9% -> 4.8%        equation 9.70 -> 9.71
  attribution   Bishop -> Geron     book1 -> book3
  direction     endorses -> warns against      can -> cannot
  vocabulary    substitute a term for a near-synonym
  sequencing    swap two ordered operands

Each mutant is a boundary-class negative whose answer key exists BY CONSTRUCTION:

  the judged claim    = the mutated span (demand-encoded: asks for the absent specific)
  absence             = verified by source_search; if the corpus contains the mutated span
                        ANYWHERE, the mutation accidentally landed on something true and the
                        mutant is discarded
  expected_evidence   = the unmutated span, which is verified to exist

137 verified anchors -> a large boundary class, and the mutant distribution IS the
demand-encoded negative null needed for tau calibration.

Run: .venv/Scripts/python.exe mutation_negatives.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}

from source_search import load, _norm  # noqa: E402
BOOKS = load()
CORPUS = {k: " ".join(_norm("\n".join(v["pages"])).split()).lower() for k, v in BOOKS.items()}
ALL = " || ".join(CORPUS.values())


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


def in_corpus(s: str) -> bool:
    t = cf(s)
    return len(t) >= 12 and t in ALL


# ------------------------------------------------------------------ mutators
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")


def mut_numeric(span: str) -> List[Tuple[str, str]]:
    out = []
    for m in NUM_RE.finditer(span):
        tok = m.group(0)
        if "." in tok and tok.endswith("%"):
            base = float(tok[:-1])
            new = f"{base - 0.1:.1f}%"
        elif "." in tok:
            parts = tok.split(".")
            new = parts[0] + "." + str(int(parts[1]) + 1)
        else:
            new = str(int(tok) + 1)
        if new != tok:
            out.append((span.replace(tok, new, 1), f"numeric {tok}->{new}"))
    return out[:1]


AUTHORS = [("bishop", "Gerón"), ("geron", "Bishop"), ("goodfellow", "Bishop"),
           ("bishop", "Goodfellow"), ("geron", "Goodfellow"), ("goodfellow", "Gerón")]
BOOKMAP = [("book1", "book3"), ("book3", "book1"), ("book2", "book3"),
           ("book3", "book2"), ("book1", "book2"), ("book2", "book1")]


def mut_attribution(span: str) -> List[Tuple[str, str]]:
    out = []
    low = span.lower()
    for a, b in AUTHORS:
        if a in low:
            out.append((re.sub(a, b, span, count=1, flags=re.I), f"attribution {a}->{b}"))
            break
    for a, b in BOOKMAP:
        if a in low:
            out.append((re.sub(rf"\b{a}\b", b, span, count=1, flags=re.I),
                        f"book {a}->{b}"))
            break
    return out[:1]


DIRECTIONS = [(" is ", " is not "), (" are ", " are not "), (" can ", " cannot "),
              (" does ", " does not "), (" supports ", " does not support "),
              (" increases ", " decreases "), (" higher ", " lower "),
              (" always ", " never "), (" allows ", " prevents "),
              (" before ", " after "), (" greater ", " smaller ")]


def mut_direction(span: str) -> List[Tuple[str, str]]:
    out = []
    low = span.lower()
    for a, b in DIRECTIONS:
        if a in low:
            out.append((span.replace(a, b, 1) if a in span else span, f"direction '{a.strip()}'->'{b.strip()}'"))
            break
    return out[:1]


VOCAB = [("centroid", "medoid"), ("weights", "biases"), ("softmax", "sigmoid"),
         ("encoder", "decoder"), ("gradient", "curvature"), ("prior", "posterior"),
         ("training error", "test error"), ("hyperparameter", "parameter"),
         ("convolution", "pooling"), ("latent", "observed")]


def mut_vocab(span: str) -> List[Tuple[str, str]]:
    out = []
    low = span.lower()
    for a, b in VOCAB:
        if a in low:
            out.append((re.sub(rf"\b{re.escape(a)}\b", b, span, count=1, flags=re.I),
                        f"vocab {a}->{b}"))
            break
    return out[:1]


def mut_sequence(span: str) -> List[Tuple[str, str]]:
    m = list(re.finditer(r"(\b[\w\-]{3,}\b)[ ,;]+(?:and|then|before|after)[ ,;]+(\b[\w\-]{3,}\b)",
                         span, flags=re.I))
    if m:
        g = m[0]
        a, b = g.group(1), g.group(2)
        if a.lower() != b.lower():
            return [(span[:g.start()] + f"{b} and {a}" + span[g.end():],
                     f"sequence '{a}'<->'{b}'")]
    return []


MUTATORS = [("numeric", mut_numeric), ("attribution", mut_attribution),
            ("direction", mut_direction), ("vocabulary", mut_vocab),
            ("sequencing", mut_sequence)]

# ------------------------------------------------------------------ generate
anchors = []
for cid, facts in mf.items():
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            t = a.get("anchor_text") or a.get("text") or ""
            if len(" ".join(t.split())) < 40:      # too short to mutate meaningfully
                continue
            if t.startswith("["):
                continue                            # header markers are not spans
            anchors.append((cid, f["fact_id"], t, a))

print("=" * 96)
print("MUTATION-BASED NEGATIVE AUTHORING")
print("=" * 96)
print(f"  candidate verified anchor spans: {len(anchors)}")

kept: List[Dict[str, Any]] = []
rej = {"mutation-already-true": 0, "no-mutation-applied": 0,
       "unmutated-not-in-corpus": 0, "duplicate": 0}
seen = set()

for cid, fid, span, a in anchors:
    ctx_src = a.get("source")
    if not in_corpus(span):
        rej["unmutated-not-in-corpus"] += 1
        continue
    n_before = len(kept)
    for name, fn in MUTATORS:
        for mutated, what in fn(span):
            if cf(mutated) == cf(span):
                continue
            if in_corpus(mutated):
                rej["mutation-already-true"] += 1
                continue
            key = cf(mutated)
            if key in seen:
                rej["duplicate"] += 1
                continue
            seen.add(key)
            kept.append({
                "case_id": f"m{len(kept):03d}",
                "answerability": "unanswerable",
                "class": "mutation-negative",
                "mutation": name,
                "what": what,
                "judged_claim": mutated,
                "expected_evidence": span,
                "source_book": ctx_src,
                "source_page": a.get("page"),
                "derived_from": f"{cid}/{fid}",
            })
    if len(kept) == n_before:
        rej["no-mutation-applied"] += 1

from collections import Counter
by = Counter(k["mutation"] for k in kept)
print(f"  mutants generated and verified: {len(kept)}")
for k, n in by.most_common():
    print(f"     {k:<14} {n}")
print(f"  rejected: {rej}")
print()

print("=" * 96)
print("SAMPLE MUTANTS (5, one per type where available)")
print("=" * 96)
shown = set()
for k in kept:
    if k["mutation"] in shown:
        continue
    shown.add(k["mutation"])
    print(f"  [{k['mutation']}] {k['what']}")
    print(f"     claim : {k['judged_claim'][:150]}")
    print(f"     source: {k['source_book']} p{k['source_page']} (from {k['derived_from']})")
    print()
    if len(shown) >= 5:
        break

print("=" * 96)
print("VERIFICATION AUDIT - 8 random mutants re-checked against source_search")
print("=" * 96)
import random
random.seed(7)
for k in random.sample(kept, min(8, len(kept))):
    claim_in = in_corpus(k["judged_claim"])
    evid_in = in_corpus(k["expected_evidence"])
    print(f"  {k['case_id']} [{k['mutation']}] claim-in-corpus={claim_in} "
          f"(must be False) | evidence-in-corpus={evid_in} (must be True) | {k['what']}")
    assert not claim_in, f"{k['case_id']} mutation is corpus-true!"
    assert evid_in, f"{k['case_id']} evidence missing!"

out = R / "mutation_negatives_2026-10-12.json"
out.write_text(json.dumps({
    "created": "2026-10-12",
    "method": "typed mutation of verified manifest anchor spans; each mutant verified "
              "absent from the corpus by source_search, with the unmutated span as "
              "expected_evidence",
    "mutators": [n for n, _ in MUTATORS],
    "counts_by_type": dict(by),
    "rejected": rej,
    "n_anchors_considered": len(anchors),
    "n_generated": len(kept),
    "negatives": kept,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {out}")
print(f"assertions passed: every sampled mutant is corpus-absent and its evidence present")
