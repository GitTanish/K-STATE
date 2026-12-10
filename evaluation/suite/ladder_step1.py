"""Ladder step 1 (free, deterministic) + the fact-syntax audit + the margin check.

H1  g074-f03: is "Regularization is" in the chunk containing the anchor, or anywhere in
    the in-window text? If absent, the state Jev saw was a headless fragment
    "...any modification we make to a learning algorithm..." - H1 (sentence-head
    boundary) is live and step 2 follows.

SENTENCE-HEAD COMPLETENESS  For every anchor on the 43 answerable cases: does the
    anchor sit mid-sentence with no head in-window? This may split the VERBATIM class,
    with g074 as its first member.

FACT-SYNTAX AUDIT  All 123 facts by syntax class, because each class needs a different
    question recipe.

MARGIN FROM TAU  g072/g073 per-fact noul on anchor-absent facts: mid-band = real
    paraphrase support, barely-above-tau = threshold luck.

Run: .venv/Scripts/python.exe ladder_step1.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
S42 = json.loads((R / "jev_gate_step2_2026-10-12.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
pc = S42["per_case"]

TAU = 0.1


def norm(s: str) -> str:
    return " ".join(s.split())


# ------------------------------------------------------------------ H1: g074
print("=" * 100)
print("H1 - g074-f03: is the anchor's sentence head in the frozen gate context?")
print("=" * 100)
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
text = CTX["contexts"]["g074"]["text"]
chunks = text.split("\n\n")
anchor = ("any modification we make to a learning algorithm that is intended to "
          "reduce its generalization error but not its training error")
print(f"  gate context: {len(chunks)} chunks, {len(text)} chars")
hit_chunks = [i for i, c in enumerate(chunks) if norm(anchor) in norm(c)]
print(f"  anchor span found in chunk(s): {hit_chunks}")
for i in hit_chunks:
    c = chunks[i]
    j = norm(c).find(norm(anchor))
    before = norm(c)[:j]
    print(f"  --- chunk {i}: {len(c)} chars, anchor starts at offset {j}")
    print(f"      text BEFORE the anchor in this chunk (last 160 chars):")
    print(f"      ...{before[-160:]!r}")
    ends_sentence = bool(re.search(r'[.!?]["\)\]]?\s*$', before))
    print(f"      preceding text ends a sentence: {ends_sentence}")
print()
subj_hits = [(i, m.start()) for i, c in enumerate(chunks)
             for m in [re.search(r"Regularization\s+is", norm(c))] if m]
print(f"  'Regularization is' found in chunk(s): {[i for i, _ in subj_hits]}")
head_any = any(m for m in re.finditer(r"Regularization\s+is\s+any\s+modification", text))
print(f"  full head 'Regularization is any modification' anywhere in window: {head_any}")
print()
if not subj_hits:
    verdict = "H1 LIVE - the state contains a headless fragment; step 2 (wrapper) settles H2"
elif head_any:
    verdict = "H1 EXCLUDED - the full head IS in-window, so the state does assert it"
else:
    verdict = "PARTIAL - 'Regularization is' in-window but not immediately before the span"
print(f"  >>> {verdict}")
print()

# ------------------------------------------- sentence-head completeness, all cases
print("=" * 100)
print("SENTENCE-HEAD COMPLETENESS over all answerable anchors")
print("=" * 100)


def headless(cid: str, anchor: Dict[str, Any]) -> Tuple[bool, str]:
    a = norm(anchor.get("anchor_text") or anchor.get("text") or "")
    if len(a) < 12:
        return False, "too-short"
    t = CTX["contexts"][cid]["text"]
    chunks = [norm(c) for c in t.split("\n\n")]
    for c in chunks:
        j = c.find(a)
        if j < 0:
            continue
        before = c[:j]
        if not before:
            return True, "anchor starts its chunk"
        if not re.search(r"[.!?][\"\)\]]?\s*$", before):
            return True, "anchor starts mid-sentence"
        return False, "sentence head present"
    return False, "anchor-not-in-context"


rows = []
for cid, e in pc.items():
    if e["truth"] != "ANSWERABLE":
        continue
    for f in mf.get(cid, []):
        for a in (f.get("gold_anchors") or []):
            hl, why = headless(cid, a)
            if hl:
                rows.append((cid, f["fact_id"], why))
print(f"  anchors judged headless: {len(rows)}")
for cid, fid, why in rows:
    print(f"     {cid}/{fid}: {why}")
print()
# does this split the VERBATIM class?
verbatim_headless = sorted({cid for cid, fid, _ in rows})
print(f"  answerable cases with a headless anchor: {len(verbatim_headless)} -> {verbatim_headless}")
print()

# ------------------------------------------------------- fact-syntax audit
print("=" * 100)
print("FACT-SYNTAX AUDIT - all facts in the manifest")
print("=" * 100)


def syntax(stmt: str) -> str:
    s = stmt.strip()
    low = s.lower()
    if any(w in low for w in ("absent", "is covered", "are covered", "no ", "never",
                              "0 hits", "only as", "does not", "not covered")):
        return "presence-claim"
    if re.search(r"[=≈<>]|\\\(|ln |sum_|prod|\blog\b", s):
        return "equation"
    if re.match(r"^[a-z0-9_ ]+\s*[:=]", low) or (
            len(s.split()) <= 6 and not re.match(r"^(the|a|an)\b", low) is False):
        return "definitional-fragment?"
    if len(s.split()) <= 5:
        return "fragment-short"
    return "proposition"


from collections import Counter
cnt = Counter()
examples: Dict[str, list] = {}
for cid, facts in mf.items():
    for f in facts:
        k = syntax(f["statement"])
        cnt[k] += 1
        examples.setdefault(k, [])
        if len(examples[k]) < 4:
            examples[k].append(f"{cid}: {f['statement'][:70]}")
print(f"  total facts: {sum(cnt.values())}")
for k, n in cnt.most_common():
    print(f"     {k:<22} {n}")
    for ex in examples[k]:
        print(f"        {ex}")
print()
print("  NOTE: this is a heuristic first pass. Every class needs manual review before")
print("  it becomes a question recipe; the counts show where the volume sits.")
print()

# ------------------------------------------------------------ margin from tau
print("=" * 100)
print("MARGIN FROM TAU - g072 / g073 per-fact noul on anchor-absent facts")
print("=" * 100)
for cid in ("g072", "g073"):
    e = pc[cid]
    pf = e.get("per_fact_canonical") or {}
    facts = mf.get(cid, [])
    print(f"{cid}:")
    for i, f in enumerate(facts):
        st = pf.get(f"fact_{i:02d}")
        if not st:
            continue
        m = st["mean"]
        verdict = "CLEARS tau" if m >= TAU else "below tau"
        print(f"   fact_{i:02d}: noul={m:.3f}  margin_from_tau={m - TAU:+.3f}  {verdict}"
              f"   {f['statement'][:55]}")
    print()

print("=" * 100)
print("ALL answerable cases: margin-from-tau on the MINIMUM fact (the binding leg)")
print("=" * 100)
margins = []
for cid, e in pc.items():
    if e["truth"] != "ANSWERABLE":
        continue
    pf = {k: v for k, v in (e.get("per_fact_canonical") or {}).items()
          if k.startswith("fact_")}
    if not pf:
        continue
    mn = min(v["mean"] for v in pf.values())
    margins.append((mn - TAU, cid, mn))
margins.sort()
print("  tightest 10 margins (near-zero = threshold luck):")
for d, cid, mn in margins[:10]:
    print(f"     {cid}: min-fact noul={mn:.3f} margin={d:+.3f}")
print()
print("  widest 3:", ", ".join(f"{c}={m:.3f}" for _, c, m in margins[-3:]))
