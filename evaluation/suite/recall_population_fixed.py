"""Recall@k on the CORRECT population: the 58 anchors whose evidence is in the state.

The previous run measured over all 85 non-header anchors, bridging a state-native needle
for the 27 whose anchors are absent from the context. That dissolved TRUE_LOSS and
PROVENANCE and quoted recall against an unstated population. Oracle @1 = 1.00 over 85 was
impossible because 27 of the 85 have no anchor in any chunk.

POPULATION, pinned and printed with the corner:
  CLEAN     23  source-verbatim AND anchor present in a chunk
  RENDERING 35  not source-verbatim, anchor present in a chunk
  TRUE_LOSS  8  source-verbatim, anchor absent  <- EXCLUDED: nothing to recall
  PROVENANCE 19 not source-verbatim, absent     <- EXCLUDED: nothing to recall
  corner: 23 + 35 + 8 + 19 = 85

The needle for a RENDERING anchor IS locatable (it is in the state, just not verbatim in
the source_search corpus), so source-rendered and state-native needles coincide over the
58 - the F3 discrepancy was population, not needle.

Pre-registered bar: production recall@3 >= 0.85.

Run: .venv/Scripts/python.exe recall_population_fixed.py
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
SPAN = json.loads((R / "span_population_2026-10-12.json").read_text(encoding="utf-8"))
MUT = json.loads((R / "mutation_negatives_2026-10-12.json").read_text(encoding="utf-8"))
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
    u["chunk"] = next((i for i, c in enumerate(u["chunks"]) if lo in cf(c)), None)
    u["verbatim"] = lo in ALL
    u["present"] = u["chunk"] is not None
    u["stratum"] = (("CLEAN" if u["verbatim"] else "RENDERING") if u["present"] else
                    ("TRUE_LOSS" if u["verbatim"] else "PROVENANCE"))

corner = {"CLEAN": 0, "RENDERING": 0, "TRUE_LOSS": 0, "PROVENANCE": 0}
for u in univ:
    corner[u["stratum"]] += 1
pop = [u for u in univ if u["present"]]

print("=" * 96)
print("POPULATION AND CORNER")
print("=" * 96)
print(f"  manifest non-header anchors (>=25 chars) : {len(univ)}")
for k, v in corner.items():
    note = "  <- in population (recall)" if k in ("CLEAN", "RENDERING") else \
           "  <- EXCLUDED, no anchor in any chunk"
    print(f"    {k:<12}{v:>4}{note}")
print(f"  corner: {sum(corner.values())} = "
      f"{corner['CLEAN']}+{corner['RENDERING']}+{corner['TRUE_LOSS']}+{corner['PROVENANCE']}")
print(f"  RECALL POPULATION = {len(pop)} anchors "
      f"({corner['CLEAN']} CLEAN + {corner['RENDERING']} RENDERING)")
print()


def recall(items: List[Dict[str, Any]], qkey: str, k: int) -> float:
    hit = 0
    for u in items:
        w = cwords(u[qkey])
        if not w:
            continue
        scored = sorted(range(len(u["chunks"])),
                        key=lambda i: (-len(w & cwords(u["chunks"][i])), i))
        if u["chunk"] in scored[:k]:
            hit += 1
    return hit / len(items) if items else 0.0


def cnt(items, k):
    h = 0
    for u in items:
        w = cwords(u["stmt"])
        if not w:
            continue
        s = sorted(range(len(u["chunks"])), key=lambda i: (-len(w & cwords(u["chunks"][i])), i))
        if u["chunk"] in s[:k]:
            h += 1
    return h


cl = [u for u in pop if u["stratum"] == "CLEAN"]
rd = [u for u in pop if u["stratum"] == "RENDERING"]
print("=" * 96)
print("RECALL@k  -  query = FACT STATEMENT (production), population = 58")
print("=" * 96)
print(f"  {'k':>3}{'hits/58':>10}{'ALL':>8}{'CLEAN(23)':>12}{'RENDERING(35)':>16}")
for k in (1, 2, 3, 5, 8):
    print(f"  {k:>3}{cnt(pop, k):>10}{recall(pop, 'stmt', k):>8.2f}"
          f"{recall(cl, 'stmt', k):>12.2f}{recall(rd, 'stmt', k):>16.2f}")
print()
print("  source-rendered vs state-native needle coincide over the 58 (the RENDERING")
print("  anchor IS in the state). Check: production @3 vs the F3 source-rendered figure")
print(f"     state-native needle now : {recall(pop, 'stmt', 3):.3f}")
f3 = (0.52 * corner["CLEAN"] + 0.30 * corner["RENDERING"]) / len(pop)
print(f"     F3 source-rendered      : {f3:.3f}  (predicted from its own stratum rates)")
print()
r3 = recall(pop, "stmt", 3)
print(f"  PRE-REGISTERED BAR: production recall@3 >= 0.85 -> propose-then-verify viable")
print(f"     measured: {r3:.3f}  ({cnt(pop, 3)}/{len(pop)})  -> "
      f"{'CLEARS' if r3 >= 0.85 else 'DOES NOT CLEAR'}")
print(f"     @5 {recall(pop, 'stmt', 5):.3f}   @8 {recall(pop, 'stmt', 8):.3f}")
print()

# ------------------------------------------------- conjunction arithmetic
print("=" * 96)
print("CONJUNCTION ARITHMETIC - why per-fact refusal is architecturally dead")
print("=" * 96)
FPC = sum(len(f["statement"]) and 1 for f in [])  # placeholder
facts_per_case = None
n_facts = sum(len(f["statement"]) > 0 and 1 for f in [])
import statistics
fpcs = [len([1 for f in facts]) for cid, facts in mf.items() if cid in
        {c["case_id"] for c in CTX["cases"]} and facts]
fpc = sum(fpcs) / len(fpcs)
print(f"  mean facts per answerable case: {fpc:.2f}")
print()
print(f"  {'per-fact pipeline':<40}{'per-fact TPR':>14}{'case-level':>12}{'A3 floor':>10}")
for name, tpr in (("propose@8 (0.88) x verify (0.959)", 0.88 * 0.959),
                  ("oracle span x verify (0.959)", 0.959),
                  ("measured s8.42 per-fact-min tau=0.40", 0.88)):
    case = tpr ** fpc
    print(f"  {name:<40}{tpr:>14.3f}{case:>12.2f}{(1 - case) * 100:>9.0f}%")
print()
print("  measured s8.42 per-fact-min A3 at tau=0.40: 5/43 = 12%  <- sits ON the")
print("  predicted floor for a conjunctive gate at per-fact TPR 0.88 with gold-adjacent")
print("  questions and aligned contexts.")
print()
print("  >> A conjunctive per-fact gate at TPR <= 0.96 is at the 10% bar BEFORE any")
print("     proposer or citation loss, and every added stage multiplies below 1.")
print("     So per-fact refusal is dead regardless of recall@k, and citation grounding")
print("     is dead too IF wired conjunctively.")

(R / "recall_population_fixed_2026-10-12.json").write_text(json.dumps({
    "corner": corner, "recall_population": len(pop),
    "recall_at_k": {k: {"all": recall(pop, "stmt", k),
                        "clean": recall(cl, "stmt", k),
                        "rendering": recall(rd, "stmt", k),
                        "hits": cnt(pop, k)} for k in (1, 2, 3, 5, 8)},
    "facts_per_case_mean": round(fpc, 3),
    "conjunction": {name: {"per_fact_tpr": round(0.88 * 0.959 if "propose" in name
                                                 else 0.959 if "oracle" in name else 0.88, 4),
                           "case_level": round(tpr ** fpc, 4)}
                    for name, _ in [("propose@8 x verify", 0), ("oracle x verify", 0),
                                    ("measured", 0)]},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {R / 'recall_population_fixed_2026-10-12.json'}")
