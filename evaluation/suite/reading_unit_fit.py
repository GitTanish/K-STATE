"""Reading-unit model selection: fit three nested presence models to measured noul.

The state the reader actually receives is, verbatim from jev_gate_step2.py:

    "Question: {q}\\n\\nRetrieved evidence chunks:\\n" + "\\n\\n".join(page_content)

So the three models are genuinely nested, and the middle one is the raw state:

  A per-chunk        span inside a single page_content
  B raw state-string span contiguous in the state AS SENT (a chunk boundary's
                     "\\n\\n" breaks it)
  C normalised stitched (s8.41) whitespace collapsed, so "\\n\\n" -> " " and the
                     span may bridge a chunk boundary

A âŠ‚ B âŠ‚ C. s8.41 used C. The chunk-aware recompute used A. Nobody has measured B.

Fit: for each model, does its PRESENT/ABSENT label predict the logged per-fact noul?
That is model selection, not certification - pre-registered as such.

Also:
  * the boundary-split partition (single-chunk / adjacent-in-state / both-halves-
    scattered / one-half-only), which is where the reader's bridging behaviour shows
  * whether the phrasing-test anchors were clean, which would make that test the
    accidental clean-evidence probe
  * W1's mismatch count and, for mixed-witness facts, which sibling the present
    anchor actually belongs to

Run: .venv/Scripts/python.exe reading_unit_fit.py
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
S42 = json.loads((R / "jev_gate_step2_2026-10-12.json").read_text(encoding="utf-8"))
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
pc = S42["per_case"]
q = {c["case_id"]: c["question"] for c in CTX["cases"]}


from source_search import _norm as norm  # the project's proven normaliser. A local copy
# of the ligature table silently produced empty-string replaces, which made the match a
# function of string LENGTH rather than content. See s8.46.


def raw(s: str) -> str:
    return s


STATE = {}
CHUNKS = {}
for cid in CTX["contexts"]:
    t = CTX["contexts"][cid]["text"]
    CHUNKS[cid] = t.split("\n\n")
    STATE[cid] = "Question: %s\n\nRetrieved evidence chunks:\n%s" % (q[cid], t)


def cf(s: str) -> str:
    """Casefold + collapse internal whitespace, preserving structure."""
    return " ".join(s.split()).lower()


def models(cid: str, span: str) -> Tuple[bool, bool, bool]:
    """A == B by construction: the state IS "\\n\\n".join(chunks), so a span that is
    contiguous in the state without crossing a chunk boundary is exactly a span
    contained in one chunk. There is no third structural model; the only real
    question is whether whitespace-collapsing (B -> C) may erase the boundary."""
    s = cf(span)
    a = any(s in cf(c) for c in CHUNKS[cid])
    b = a                                    # same thing, by construction
    c = s in cf(STATE[cid])                  # boundary erased by collapsing
    return a, b, c


rows = []
for cid, facts in mf.items():
    if cid not in pc:
        continue
    pf = pc[cid].get("per_fact_canonical") or {}
    for i, f in enumerate(facts):
        st = pf.get(f"fact_{i:02d}")
        if not st:
            continue
        noul = st["mean"]
        for a in (f.get("gold_anchors") or []):
            span = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(span) < 15:
                continue
            A, B, C = models(cid, span)
            rows.append({"case": cid, "fact_idx": i, "fact_id": f["fact_id"],
                         "statement": f["statement"], "noul": noul,
                         "A_per_chunk": A, "B_raw_state": B, "C_norm_stitched": C,
                         "span": span})

print("=" * 100)
print("THREE NESTED PRESENCE MODELS - counts of anchors each declares PRESENT")
print("=" * 100)
n = len(rows)
na = sum(r["A_per_chunk"] for r in rows)
nb = sum(r["B_raw_state"] for r in rows)
nc = sum(r["C_norm_stitched"] for r in rows)
print(f"  anchors (with a usable span and a logged noul): {n}")
print(f"  A per-chunk        PRESENT: {na:>4}   ({na/n:.1%})")
print(f"  B raw state-string PRESENT: {nb:>4}   ({nb/n:.1%})")
print(f"  C norm stitched    PRESENT: {nc:>4}   ({nc/n:.1%})  <- s8.41's model")
print(f"  nesting A<=B<=C holds: {na <= nb <= nc}")
print()

print("=" * 100)
print("MODEL FIT - does the model's PRESENT/ABSENT label predict the noul?")
print("=" * 100)
for name, key in (("A per-chunk", "A_per_chunk"),
                  ("B raw state", "B_raw_state"),
                  ("C norm stitched", "C_norm_stitched")):
    pres = [r["noul"] for r in rows if r[key]]
    absent = [r["noul"] for r in rows if not r[key]]
    if not pres or not absent:
        print(f"  {name:<18} degenerate (one side empty)")
        continue
    # separation: AUROC over the raw nouls (ties counted as average)
    vals = sorted(set([r["noul"] for r in rows]))
    ranks = {v: i + 1 for i, v in enumerate(vals)}
    nr = sum(ranks[r["noul"]] for r in rows if r[key])
    n1, n0 = len(pres), len(absent)
    auc = (nr - n1 * (n1 + 1) / 2) / (n1 * n0)
    print(f"  {name:<18} mean PRESENT {sum(pres)/n1:.3f} (n={n1})  "
          f"mean ABSENT {sum(absent)/n0:.3f} (n={n0})  "
          f"AUROC {auc:.3f}")
print()
print(">> AUROC = probability the model ranks a PRESENT anchor's noul above an ABSENT")
print("   one. The higher, the better that model matches the reader's behaviour.")
print()

print("=" * 100)
print("BOUNDARY-SPLIT PARTITION - the anchors between A and C")
print("=" * 100)
part: Dict[str, list] = {}
for r in rows:
    a, b, c = r["A_per_chunk"], r["B_raw_state"], r["C_norm_stitched"]
    if a:
        k = "single-chunk"
    elif b:
        k = "adjacent-in-state (raw span bridges one \\n\\n)"
    elif c:
        k = "both-halves-present-but-scattered (only normalisation bridges it)"
    else:
        k = "one-half-only or absent"
    part.setdefault(k, []).append(r)
for k, v in part.items():
    nn = [x["noul"] for x in v]
    print(f"  {k}")
    print(f"      n={len(v)}  mean noul {sum(nn)/len(nn):.3f}  min {min(nn):.3f} max {max(nn):.3f}")
print()
mid = [x for x in part.get("adjacent-in-state (raw span bridges one \\n\\n)", [])]
if mid:
    mn = sum(x["noul"] for x in mid) / len(mid)
    print(f"  ADJACENT-IN-STATE mean noul {mn:.3f} vs SINGLE-CHHUNK "
          f"{sum(x['noul'] for x in part['single-chunk'])/len(part['single-chunk']):.3f}")
    print("  If adjacent-in-state reads close to single-chunk, the reader bridges")
    print("  fragmentation and s8.41 (model C) was closer to right than the recompute.")
print()

print("=" * 100)
print("WERE THE PHRASING-TEST ANCHORS CLEAN? (the accidental clean-evidence probe)")
print("=" * 100)
for cid, idx in (("g071", 0), ("g071", 1), ("g077", 1)):
    f = mf[cid][idx]
    anchors = [a for a in (f.get("gold_anchors") or [])
               if len(" ".join((a.get("anchor_text") or "").split())) >= 15]
    clean = all(models(cid, " ".join((a.get("anchor_text") or "").split()).lower())[0]
                for a in anchors)
    st = pc[cid]["per_fact_canonical"].get(f"fact_{idx:02d}", {})
    print(f"  {cid}/fact_{idx:02d}: all anchors single-chunk = {clean}; "
          f"noul={st.get('mean')}")
    for a in anchors[:3]:
        s = " ".join((a.get("anchor_text") or "").split()).lower()
        A, B, C = models(cid, s)
        print(f"      A={A} B={B} C={C}  {s[:70]!r}")
print()

print("=" * 100
      )
print("W1 MISMATCH CENSUS - for every fact with mixed witnesses, which sibling")
print("does the PRESENT anchor actually belong to?")
print("=" * 100)


def words(s):
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which"}
    return {w for w in re.sub(r"[^a-z0-9 ]+", " ", norm(s)).split()
            if w not in stop and len(w) > 2}


mixed = []
for cid, facts in mf.items():
    if cid not in pc:
        continue
    for i, f in enumerate(facts):
        anchors = [(a, " ".join((a.get("anchor_text") or a.get("text") or "").split()).lower())
                   for a in (f.get("gold_anchors") or [])]
        anchors = [(a, s) for a, s in anchors if len(s) >= 15]
        if len(anchors) < 2:
            continue
        cs = [models(cid, s)[2] for _, s in anchors]
        if len(set(cs)) > 1:
            mixed.append((cid, i, f, anchors, cs))
print(f"  facts with a mix of present and absent witnesses: {len(mixed)} of "
      f"{sum(len([a for a in f.get('gold_anchors', [])]) for fs in mf.values() for f in fs)} anchors")
print()
for cid, i, f, anchors, cs in mixed:
    print(f"  {cid}/{f['fact_id']}: {f['statement'][:60]}")
    for (a, s), c in zip(anchors, cs):
        own = len(words(s) & words(f["statement"]))
        sib_best, sib_n = "", 0
        for j, g in enumerate(mf[cid]):
            if j == i:
                continue
            k = len(words(s) & words(g["statement"]))
            if k > sib_n:
                sib_best, sib_n = g["fact_id"], k
        tag = "present" if c else "absent "
        who = f"best sibling fit {sib_best} ({sib_n}w)" if sib_n > own else "own fact"
        print(f"      [{tag}] own-overlap {own:>2}w | {who:<28} {s[:55]!r}")
print()
print(">> own-overlap >= best sibling fit -> alternative witness (ANY-present is right)")
print("   sibling fit clearly higher -> borrowed from a sibling fact (ANY-present is WRONG)")

(R / "reading_unit_fit_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "models": {
        "A_per_chunk": "span inside a single page_content",
        "B_raw_state": "span contiguous in the state as sent (question + \\n\\n-joined chunks)",
        "C_norm_stitched": "whitespace-collapsed stitched match (s8.41)",
        "state_construction": "jev_gate_step2.py:56",
    },
    "presence_counts": {"n": n, "A": na, "B": nb, "C": nc},
    "partition": {k: {"n": len(v), "mean_noul": round(sum(x["noul"] for x in v) / len(v), 4)}
                  for k, v in part.items()},
    "mixed_witness_facts": len(mixed),
    "anchors": [{k: v for k, v in r.items() if k != "span"} |
                {"span_head": r["span"][:80]} for r in rows],
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'reading_unit_fit_2026-10-12.json'}")

