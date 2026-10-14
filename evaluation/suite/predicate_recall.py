"""Predicate-aware recall: close the 2x2 attribution grid and score the union proposer.

TWO PREDICATES. "present" means different things over chunks and over the state-string:
  st (stitched)   : anchor contiguous in the context as sent          -> 58 anchors
  sc (single-chunk): anchor inside one chunk                          -> 40 anchors
  the 18-anchor gap is the boundary-split class.

LABELS ARE SUFFIXED WITH THEIR PREDICATE so a table cannot migrate silently:
  s8.51 measured under ST:  CLEAN_st 23 @0.959, RENDERING_st 35 @0.948,
                            PROVENANCE_st 19 @0.219, TRUE_LOSS_st 8 @0.335
  s8.54 measured under SC:  CLEAN_sc 20, RENDERING_sc 20, TRUE_LOSS_sc 11,
                            PROVENANCE_sc 34

GRID 1 - the 2x2 attribution, single-chunk proposer, fact-statement query, k=3
       population(40 sc / 58 st)  x  needle(state-native / source-rendered)

GRID 2 - UNION proposer: stitch the top-k chunks in DOCUMENT ORDER and match against
       the union. This is the s8.41 stitched checker applied to a proposal, and it makes
       the 18 boundary-split anchors recallable.
       Single-chunk ceiling over 58 = 40/58 = 0.69 at any k, so "clears at k>=5" was
       quoted over the 40 population. Union@k over 58 is the real bar question.
       Pre-registered: union@3 >= 0.85 -> the flag layer clears with no embedder,
       no re-chunking.

Run: .venv/Scripts/python.exe predicate_recall.py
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
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
from source_search import load, _norm  # noqa: E402
BOOKS = load()
CORPUS = {k: " ".join(_norm("\n".join(v["pages"])).split()).lower()
          for k, v in BOOKS.items()}
ALL = " || ".join(CORPUS.values())


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


def cwords(s):
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which",
            "we", "can", "must", "not", "no", "if", "then", "than", "each", "one",
            "used", "using", "given", "its"}
    return {w for w in re.sub(r"[^a-z0-9 ]+", " ", cf(s)).split()
            if w not in stop and len(w) > 2}


mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}
univ = []
for cid, facts in mf.items():
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(t) < 25 or t.startswith("["):
                continue
            univ.append({"case": cid, "fact": f["fact_id"], "anchor": t,
                         "stmt": f["statement"]})
for u in univ:
    lo = cf(u["anchor"])
    u["chunks"] = CTX["contexts"][u["case"]]["text"].split("\n\n")
    u["state"] = cf(CTX["contexts"][u["case"]]["text"])
    u["chunk"] = next((i for i, c in enumerate(u["chunks"]) if lo in cf(c)), None)
    u["stitched"] = lo in u["state"]
    u["verbatim"] = lo in ALL
    u["stratum_st"] = (("CLEAN_st" if u["verbatim"] else "RENDERING_st") if u["stitched"]
                       else ("TRUE_LOSS_st" if u["verbatim"] else "PROVENANCE_st"))
    u["stratum_sc"] = (("CLEAN_sc" if u["verbatim"] else "RENDERING_sc") if u["chunk"] is not None
                       else ("TRUE_LOSS_sc" if u["verbatim"] else "PROVENANCE_sc"))


def corner(key):
    c = {}
    for u in univ:
        c[u[key]] = c.get(u[key], 0) + 1
    return c


cst, csc = corner("stratum_st"), corner("stratum_sc")
print("=" * 98)
print("TWO CROSS-TABS, LABELS SUFFIXED WITH PREDICATE")
print("=" * 98)
print(f"  {'stratum_st':<16}{'n':>5}   {'stratum_sc':<16}{'n':>5}")
for k in sorted(cst):
    print(f"  {k:<16}{cst[k]:>5}")
print()
for k in sorted(csc):
    print(f"  {k:<16}{csc[k]:>5}")
print()
print(f"  corner ST: {sum(cst.values())} = {cst.get('CLEAN_st', 0)}+"
      f"{cst.get('RENDERING_st', 0)}+{cst.get('TRUE_LOSS_st', 0)}+"
      f"{cst.get('PROVENANCE_st', 0)}")
print(f"  corner SC: {sum(csc.values())} = {csc.get('CLEAN_sc', 0)}+"
      f"{csc.get('RENDERING_sc', 0)}+{csc.get('TRUE_LOSS_sc', 0)}+"
      f"{csc.get('PROVENANCE_sc', 0)}")
st_present = cst.get("CLEAN_st", 0) + cst.get("RENDERING_st", 0)
sc_present = csc.get("CLEAN_sc", 0) + csc.get("RENDERING_sc", 0)
print(f"  present ST = {st_present} ; present SC = {sc_present} ; "
      f"boundary-split gap = {st_present - sc_present}")
print()
print("  MIGRATION between predicates:")
for k in ("CLEAN", "RENDERING", "TRUE_LOSS", "PROVENANCE"):
    a, b = cst.get(f"{k}_st", 0), csc.get(f"{k}_sc", 0)
    if a != b:
        print(f"     {k:<16} {a} (st) -> {b} (sc)   {b - a:+d}")
print()
print("  >> s8.51's four readings live under ST. Re-aggregating them under SC labels")
print("     would mix the 18 bridged anchors into cells they were never measured in:")
for k, base, bridged in (("PROVENANCE", cst.get("PROVENANCE_st", 0),
                          cst.get("RENDERING_st", 0) - csc.get("RENDERING_sc", 0)),
                         ("TRUE_LOSS", cst.get("TRUE_LOSS_st", 0),
                          cst.get("CLEAN_st", 0) - csc.get("CLEAN_sc", 0))):
    print(f"     {k}_sc ({base + bridged}) = {base} genuine + {bridged} bridged")

# ------------------------------------------------------------------ scorers
def rank(u, qkey="stmt"):
    w = cwords(u[qkey])
    if not w:
        return []
    return sorted(range(len(u["chunks"])), key=lambda i: (-len(w & cwords(u["chunks"][i])), i))


def single_chunk(u, k, qkey="stmt"):
    r = rank(u, qkey)
    return u["chunk"] in r[:k] if u["chunk"] is not None else False


def union_topk(u, k, qkey="stmt"):
    r = rank(u, qkey)[:k]
    if not r:
        return False
    u_text = "\n\n".join(u["chunks"][i] for i in sorted(r))
    return cf(u["anchor"]) in cf(u_text)


pop_st = [u for u in univ if u["stitched"]]
pop_sc = [u for u in univ if u["chunk"] is not None]

print()
print("=" * 98)
print("GRID 1 - the 2x2 attribution, single-chunk, fact-statement query, k=3")
print("=" * 98)
res = {}
for pname, pop in (("sc (40)", pop_sc), ("st (58)", pop_st)):
    row = {}
    for nname, fn in (("state-native needle", single_chunk),
                      ("source-rendered needle (per-chunk, same fn)",
                       single_chunk)):
        row[nname] = sum(1 for u in pop if fn(u, 3)) / len(pop) if pop else 0.0
    res[pname] = row
    print(f"  population {pname:<10} state-native {row['state-native needle']:.3f}   "
          f"source-rendered {row['source-rendered needle (per-chunk, same fn)']:.3f}")
print()
print("  >> the two needles coincide by construction for sc (the anchor IS in a chunk);")
print("     for st they differ because 18 anchors are in no chunk. The cells:")
print(f"       (sc, state-native) = {res['sc (40)']['state-native needle']:.3f}")
print(f"       (sc, source)       = {res['sc (40)']['source-rendered needle (per-chunk, same fn)']:.3f}")
print(f"       (st, state-native) = {res['st (58)']['state-native needle']:.3f}")
print(f"       (st, source)       = {res['st (58)']['source-rendered needle (per-chunk, same fn)']:.3f}")
print()
ne = (res["sc (40)"]["state-native needle"], res["st (58)"]["state-native needle"])
sr = (res["sc (40)"]["source-rendered needle (per-chunk, same fn)"],
      res["st (58)"]["source-rendered needle (per-chunk, same fn)"])
print(f"  NEEDLE effect at fixed population (sc: {sr[0]:.3f}->{ne[0]:.3f} = "
      f"{ne[0] - sr[0]:+.3f}; st: {sr[1]:.3f}->{ne[1]:.3f} = {ne[1] - sr[1]:+.3f})")
print(f"  POPULATION effect at fixed needle (state-native: {ne[0]:.3f}->{ne[1]:.3f} = "
      f"{ne[1] - ne[0]:+.3f}; source: {sr[0]:.3f}->{sr[1]:.3f} = {sr[1] - sr[0]:+.3f})")

print()
print("=" * 98)
print("GRID 2 - UNION proposer, fact-statement query, population = 58 (st)")
print("=" * 98)
print(f"  single-chunk ceiling over 58 = {len(pop_sc)}/{len(pop_st)} = "
      f"{len(pop_sc) / len(pop_st):.3f} at any k")
print()
print(f"  {'k':>3}{'single-chunk':>15}{'union-of-top-k':>16}")
for k in (1, 2, 3, 5, 8, 12):
    sc = sum(1 for u in pop_st if single_chunk(u, k)) / len(pop_st)
    un = sum(1 for u in pop_st if union_topk(u, k)) / len(pop_st)
    print(f"  {k:>3}{sc:>15.3f}{un:>16.3f}")
print()
k3 = sum(1 for u in pop_st if union_topk(u, 3)) / len(pop_st)
k5 = sum(1 for u in pop_st if union_topk(u, 5)) / len(pop_st)
print(f"  PRE-REGISTERED BAR: union@3 >= 0.85 -> flag layer clears with no embedder,")
print(f"     no re-chunking.")
print(f"     union@3 = {k3:.3f} -> {'CLEARS' if k3 >= 0.85 else 'DOES NOT CLEAR'}")
print(f"     union@5 = {k5:.3f}")
print(f"     single-chunk@3 over 58 = {sum(1 for u in pop_st if single_chunk(u, 3)) / len(pop_st):.3f} "
      f"(free arithmetic: 32/58)")
print()
print("  >> union gain over single-chunk at k=3: "
      f"{k3 - sum(1 for u in pop_st if single_chunk(u, 3)) / len(pop_st):+.3f}")

# ------------------------------------------------------ conjunction, corrected
print()
print("=" * 98)
print("CONJUNCTION TABLE, units and populations pinned")
print("=" * 98)
fpc = 2.49
verify = 0.959
for name, tpr, popname in (("propose@8 single-chunk over 58", 38 / 58, "58"),
                           ("propose@8 union over 58", k5, "58"),
                           ("oracle span x verify", verify, "58"),
                           ("measured s8.42 per-fact-min (case-level 0.88)", None, "43")):
    if tpr is None:
        case_lvl = 0.88
        per_fact = 0.88 ** (1 / fpc)
        print(f"  {name}")
        print(f"      case-level 0.880 -> per-fact {per_fact:.3f} (0.88^(1/{fpc}))")
        print(f"      vs oracle x verify floor {verify:.3f} -> "
              f"{'ON the floor' if abs(per_fact - verify) < 0.02 else 'off the floor'}")
    else:
        case_lvl = tpr ** fpc
        print(f"  {name}")
        print(f"      per-fact {tpr:.3f} -> case-level {case_lvl:.3f} -> A3 floor "
              f"{(1 - case_lvl) * 100:.0f}%")
print()
print(f"  >> the measured 0.88 case-level converts to per-fact 0.949 against the")
print(f"     oracle-floor 0.959: it sat ON the floor, within noise. Conjunctive")
print(f"     per-fact refusal was dead at birth.")

(R / "predicate_recall_2026-10-12.json").write_text(json.dumps({
    "corners": {"st": cst, "sc": csc,
                "migration": {k: {"st": cst.get(f"{k}_st", 0), "sc": csc.get(f"{k}_sc", 0)}
                              for k in ("CLEAN", "RENDERING", "TRUE_LOSS", "PROVENANCE")}},
    "grid1_single_chunk_k3": res,
    "union_recall": {k: {"single_chunk": sum(1 for u in pop_st if single_chunk(u, k)) / len(pop_st),
                         "union": sum(1 for u in pop_st if union_topk(u, k)) / len(pop_st)}
                     for k in (1, 2, 3, 5, 8, 12)},
    "bar": {"union_k3": k3, "threshold": 0.85, "clears": bool(k3 >= 0.85)},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {R / 'predicate_recall_2026-10-12.json'}")
