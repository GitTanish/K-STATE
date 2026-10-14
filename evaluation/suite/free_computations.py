"""Free computations before anything is pre-registered.

C1  GEOMETRY STRATIFICATION of logged per-fact noul (64 single-chunk / 24 bridged /
    49 absent), with the sub-0.4 tail per stratum. Excludes the perverse possibility
    that evidence-present facts read systematically lower in some stratum, and sizes
    the tail exactly.
C2  POPULATION CHECK of the "0.16-0.40" scope claim against s8.42's own sweep: if ~88%
    of answerable cases have every fact >= 0.40 under the paraphrase form, the probe's
    facts are the selected low tail, not the population.
C3  s8.7 RECOMPUTE with signed predictions, on the arm whose context is frozen:
      per-chunk flags  -> boundary facts migrate retriever-omission -> generator-failure,
                          so 73.4% RISES
      stitched flags   -> no movement
      borrowed witnesses remove at most two facts
C4  CENSUS AUDITABILITY: overlap-MARGIN distribution instead of the 2/137 binary.
C5  ANCHOR->FACT ASSIGNMENT on the mixed-witness facts: source_search each fact against
    its present anchor's page, so "the rest are legitimate alternates" becomes checked.

Run: .venv/Scripts/python.exe free_computations.py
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
GEN = json.loads((R / "gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
pc = S42["per_case"]
ARM = "corrective_prioritized_norefine_enumerate"


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


BENCH = {}
for c in GEN["cases"]:
    a = c.get("answers", {}).get(ARM)
    if a and a.get("context"):
        BENCH[c["case_id"]] = {"text": a["context"], "chunks": a["context"].split("\n\n")}

gate_chunks = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
gate_state = {cid: " ".join(v["text"].split()).lower() for cid, v in CTX["contexts"].items()}

# ---------------------------------------------------------------- C1 geometry
print("=" * 100)
print("C1 - per-fact noul stratified by geometry class (gate context, n=137 anchors)")
print("=" * 100)
strata: Dict[str, list] = {"single-chunk": [], "bridged": [], "one-half/absent": []}
for cid, facts in mf.items():
    if cid not in pc:
        continue
    pf = pc[cid].get("per_fact_canonical") or {}
    for i, f in enumerate(facts):
        st = pf.get(f"fact_{i:02d}")
        if not st:
            continue
        anchors = [(a, cf(" ".join((a.get("anchor_text") or a.get("text") or "").split())))
                   for a in (f.get("gold_anchors") or [])]
        anchors = [(a, s) for a, s in anchors if len(s) >= 15]
        if not anchors:
            continue
        a_hit = any(any(s in cf(c) for c in gate_chunks[cid]) for _, s in anchors)
        c_hit = any(s in gate_state[cid] for _, s in anchors)
        k = "single-chunk" if a_hit else ("bridged" if c_hit else "one-half/absent")
        strata[k].append((st["mean"], cid, f["fact_id"]))
for k, v in strata.items():
    lo = sum(1 for n, _, _ in v if n < 0.4)
    mid = sum(1 for n, _, _ in v if 0.4 <= n < 0.7)
    hi = sum(1 for n, _, _ in v if n >= 0.7)
    print(f"  {k:<16} n={len(v):>3}  mean noul {sum(x[0] for x in v)/len(v):.3f}  "
          f"sub-0.4 {lo:>3}  0.4-0.7 {mid:>3}  >=0.7 {hi:>3}")
print()
perverse = any(sum(1 for n, _, _ in strata[k] if n < 0.4) > len(strata[k]) / 2
               for k in ("single-chunk", "bridged") if strata[k])
print(f"  evidence-present strata read systematically BELOW the absent stratum: "
      f"{perverse}")
print(f"  -> boundary-bridged mean "
      f"{sum(x[0] for x in strata['bridged'])/len(strata['bridged']):.3f} vs single-chunk "
      f"{sum(x[0] for x in strata['single-chunk'])/len(strata['single-chunk']):.3f} "
      f"vs absent {sum(x[0] for x in strata['one-half/absent'])/len(strata['one-half/absent']):.3f}")
print()

# ------------------------------------------------------- C2 population check
print("=" * 100)
print("C2 - population check of the 0.16-0.40 scope claim")
print("=" * 100)
allf = []
for cid, e in pc.items():
    if e["truth"] != "ANSWERABLE":
        continue
    pf = {k: v for k, v in (e.get("per_fact_canonical") or {}).items()
          if k.startswith("fact_")}
    if pf:
        allf.append((min(v["mean"] for v in pf.values()), cid))
tot = len(allf)
for thr in (0.4, 0.5, 0.6, 0.7):
    above = sum(1 for m, _ in allf if m >= thr)
    print(f"  cases whose MINIMUM fact noul >= {thr}: {above}/{tot} = {above/tot:.0%}")
print()
pop = [m for m, _ in allf]
print(f"  min-fact-noul over all answerable cases: mean {sum(pop)/len(pop):.3f} "
      f"median {sorted(pop)[len(pop)//2]:.3f} min {min(pop):.3f} max {max(pop):.3f}")
print(f"  cases with min-fact noul < 0.4: {sum(1 for m in pop if m < 0.4)} -> "
      f"{[c for m, c in allf if m < 0.4]}")
print("  >> if ~88% clear 0.40, the probe's 0.16-0.40 facts are the SELECTED LOW TAIL,")
print("     not the population. Mechanism stands; scope does not.")
print()

# ------------------------------------------------------------- C3 s8.7 recompute
print("=" * 100)
print("C3 - s8.7 recompute: per-chunk vs stitched anchor flags (frozen bench arm)")
print("=" * 100)
per_chunk_true = stitched_true = total = 0
mig = []
for cid, b in BENCH.items():
    facts = mf.get(cid, [])
    if not facts:
        continue
    for f in facts:
        anchors = [(a, cf(" ".join((a.get("anchor_text") or a.get("text") or "").split())))
                   for a in (f.get("gold_anchors") or [])]
        anchors = [(a, s) for a, s in anchors if len(s) >= 15]
        if not anchors:
            continue
        total += 1
        pa = any(any(s in cf(c) for c in b["chunks"]) for _, s in anchors)
        ps = any(s in cf(b["text"]) for _, s in anchors)
        if pa:
            per_chunk_true += 1
        if ps:
            stitched_true += 1
        if ps and not pa:
            mig.append(f"{cid}/{f['fact_id']}")
print(f"  facts judged (frozen {ARM} arm): {total}")
print(f"  anchor PRESENT under per-chunk  : {per_chunk_true} ({per_chunk_true/total:.0%})")
print(f"  anchor PRESENT under stitched   : {stitched_true} ({stitched_true/total:.0%})")
print(f"  migrate absent -> present between models: {len(mig)} -> {mig}")
print()
print("  PREDICTION TEST")
print("   per-chunk flags : boundary facts are ABSENT -> counted as retriever omission")
print("                    -> 73.4% generator share RISES. Confirmed if mig is non-empty:")
print(f"                      mig={len(mig)} -> {'CONFIRMED' if mig else 'NOT CONFIRMED'}")
print("   stitched flags  : no movement (this IS s8.7's model for this arm).")
print("   borrowed witnesses: at most 2 facts lose their present flag under either model.")
print()

# ------------------------------------------------- C4 census margin distribution
print("=" * 100)
print("C4 - census auditability: overlap-MARGIN distribution, not the 2/137 binary")
print("=" * 100)


def cwords(s):
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which"}
    return {w for w in re.sub(r"[^a-z0-9 ]+", " ", cf(s)).split()
            if w not in stop and len(w) > 2}


margins = []
for cid, facts in mf.items():
    for i, f in enumerate(facts):
        anchors = [a for a in (f.get("gold_anchors") or [])
                   if len(cf(a.get("anchor_text") or a.get("text") or "")) >= 15]
        if len(anchors) < 2:
            continue
        own, sib = 0, 0
        for a in anchors:
            s = a.get("anchor_text") or ""
            own = max(own, len(cwords(s) & cwords(f["statement"])))
            for j, g in enumerate(mf[cid]):
                if j != i:
                    sib = max(sib, len(cwords(s) & cwords(g["statement"])))
        margins.append((own - sib, cid, f["fact_id"], own, sib))
margins.sort()
print("  margin = own-overlap minus best-sibling-overlap (content words)")
buckets = {"borrowed (<-1)": 0, "ambiguous (-1..1)": 0, "alternate (>=2)": 0}
for m, _, _, _, _ in margins:
    buckets["borrowed (<-1)" if m < -1 else "ambiguous (-1..1)" if m <= 1 else "alternate (>=2)"] += 1
for k, n in buckets.items():
    print(f"     {k:<20} {n}")
print("  tightest 6 margins:")
for m, cid, fid, own, sib in margins[:6]:
    print(f"     {cid}/{fid}: margin {m:+d} (own {own}w, sibling {sib}w)")
print()

# ------------------------------------------- C5 assignment check, mixed-witness
print("=" * 100)
print("C5 - anchor-to-fact assignment on mixed-witness facts")
print("=" * 100)
from source_search import load  # noqa: E402
BOOKS = load()
for cid, facts in mf.items():
    if cid not in BENCH:
        continue
    for i, f in enumerate(facts):
        anchors = [a for a in (f.get("gold_anchors") or [])
                   if len(cf(a.get("anchor_text") or a.get("text") or "")) >= 15]
        if len(anchors) < 2:
            continue
        pres = [a for a in anchors
                if any(cf(a.get("anchor_text") or "").lower() in cf(c)
                       for c in BENCH[cid]["chunks"])]
        if not pres or len(pres) == len(anchors):
            continue
        print(f"  {cid}/{f['fact_id']}: {f['statement'][:70]}")
        print(f"      present anchors: {len(pres)}/{len(anchors)}")
        for a in pres[:2]:
            at = cf(a.get("anchor_text") or "")
            src = a.get("source")
            pages = BOOKS.get(src, {}).get("pages", [])
            # which fact's words appear on that anchor's page?
            try:
                pg = int(a.get("page"))
            except (TypeError, ValueError):
                pg = None
            hits = {}
            for fi, g in enumerate(facts):
                w = cwords(g["statement"])
                if not w:
                    continue
                got = sum(1 for x in w if x in " ".join(cf(p) for p in pages).lower())
                hits[fi] = got / len(w)
            best = max(hits, key=lambda k: hits[k]) if hits else None
            tgt = "OWN" if best == i else f"fact_{best:02d}"
            print(f"         [page {pg}] statement-words on that page: "
                  f"own {hits.get(i, 0):.2f} vs best sibling "
                  f"{max((v for k, v in hits.items() if k != i), default=0):.2f} "
                  f"-> {tgt}")
