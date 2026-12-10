"""F2 bookkeeping completion + re-instrumented recall@k.

PART 1  The six unaccounted mutants. `em` required delta<0.1 AND twin>=0.6; `real`
        required delta>=0.1. Mutants with delta<0.1 whose TWIN ALSO READS LOW fall through
        both definitions - 26 + 10 = 36, not 42. Name them, and their mutation types,
        because if all six are sequencing the filter's catch rate must be re-measured
        rather than 81% carried forward.

PART 2  Recall@k re-instrumented with the three pins:
  POPULATION    print it and the corner number. F3 used "present-evidence facts whose
                anchor's chunk could be located" = 40; the present-evidence population is
                the 58 anchors. Reproduce with the corner.
  QUERY TEXT    two query forms: the manifest ANCHOR (benchmark-oracle) and the FACT
                STATEMENT (production-realistic: production facts are F1-derived
                paraphrases with no anchor). The gap is s5.1 in its production-decisive
                form.
  NEEDLE        source-rendered anchor (what F3 scored) and a STATE-NATIVE needle that
                bridges the RENDERING stratum.

Bar pre-registered: recall@3 >= 0.85 with the selector -> propose-then-verify viable.

Run: .venv/Scripts/python.py recall_reinstrumented.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

# =========================================================== PART 1: the six
print("=" * 100)
print("PART 1 - THE SIX UNACCOUNTED MUTANTS")
print("=" * 100)
rows = SPAN["per_call_rows"]
mc: Dict[str, list] = defaultdict(list)
tw: Dict[str, list] = defaultdict(list)
for r in rows:
    if r["stratum"] == "MUTANT_CLAIM":
        mc[r["claim"]].append(r["verdict"])
    elif r["stratum"] == "MUTANT_TWIN":
        tw[r["claim"]].append(r["verdict"])
by_claim = {m["judged_claim"][:200]: m for m in MUT["negatives"]}
joined = []
for claim, vals in mc.items():
    m = by_claim.get(claim)
    if not m:
        continue
    tv = tw.get(m["expected_evidence"][:200], [])
    if not tv:
        continue
    mm, tt = sum(vals) / len(vals), sum(tv) / len(tv)
    joined.append({"mut_id": m["case_id"], "mutation": m["mutation"],
                   "mutant": mm, "twin": tt, "delta": tt - mm})

dis = [j for j in joined if j["delta"] >= 0.1]
und = [j for j in joined if j["delta"] < 0.1 and j["twin"] >= 0.6]
twlow = [j for j in joined if j["delta"] < 0.1 and j["twin"] < 0.6]
print(f"  mutant/twin pairs joined: {len(joined)}")
print(f"    DISCRIMINATED  (delta>=0.1)              : {len(dis)}")
print(f"    UNDISCRIMINATED (delta<0.1, twin>=0.6)   : {len(und)}")
print(f"    TWIN-ALSO-LOW   (delta<0.1, twin<0.6)   : {len(twlow)}   <-- the six")
print(f"  check: {len(dis)}+{len(und)}+{len(twlow)} = {len(dis) + len(und) + len(twlow)}")
print()
print("  the six, named, with types:")
for j in twlow:
    print(f"     {j['mut_id']} [{j['mutation']}] twin={j['twin']:.3f} "
          f"mutant={j['mutant']:.3f} delta={j['delta']:+.3f}")
print()
tc = Counter(j["mutation"] for j in twlow)
print(f"  types of the six: {dict(tc)}")
print(f"  types of the {len(und)} undiscriminated: "
      f"{dict(Counter(j['mutation'] for j in und))}")
print()
all_seq = (tc.get("sequencing", 0) == len(twlow))
print(f"  all six are sequencing: {all_seq}")
if all_seq:
    print("  -> undiscriminated+unknown = "
          f"{len(und) + len(twlow)}, all sequencing. \
Of these, {len(twlow)} have a twin that ALSO reads low,")
    print("     so they are not 'empty edits read correctly' but UNINTERPRETABLE pairs -")
    print("     the unmutated span is itself not read as supported. The operand-significance")
    print("     filter enriches the sequencing class, so the filtered catch rate must be")
    print("     re-measured rather than 81% carried forward.")
print()
# honest catch-rate denominators
semantic_types = ("direction", "vocabulary", "numeric")
sem = [j for j in joined if j["mutation"] in semantic_types]
sem_caught = len(dis)
print(f"  SEMANTIC mutants (direction/vocabulary/numeric): {len(sem)}")
print(f"     caught: {sum(1 for j in sem if j['delta'] >= 0.1)}/{len(sem)}")
seq = [j for j in joined if j["mutation"] == "sequencing"]
seq_empty = sum(1 for j in seq if j["delta"] < 0.1)
print(f"  SEQUENCING mutants: {len(seq)}, of which twin-high/undiscriminated {len(und)}, "
      f"twin-low {len(twlow)}, caught {len(seq) - seq_empty - len(twlow)}")
print()
print("  DENOMINATORS, printed:")
print(f"     caught by semantic type      : {len(dis)}/{len(dis) + len(und) + len(twlow)} "
      f"= {len(dis) / len(joined):.0%} of all 42")
print(f"     caught among SEMANTIC only   : {sum(1 for j in sem if j['delta'] >= 0.1)}/{len(sem)} "
      f"= {sum(1 for j in sem if j['delta'] >= 0.1) / len(sem):.0%}")
print(f"     caught among INTERPRETABLE   : {len(dis)}/{len(dis) + len(und)} "
      f"= {len(dis) / (len(dis) + len(und)):.0%}")

# ================================================= PART 2: recall@k re-instrumented
print()
print("=" * 100)
print("PART 2 - RECALL@k RE-INSTRUMENTED")
print("=" * 100)

gate_cases = {c["case_id"] for c in CTX["cases"]}
univ = []
for cid, facts in mf.items():
    if cid not in gate_cases:
        continue
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(t) < 25 or t.startswith("["):
                continue
            univ.append({"case": cid, "fact": f["fact_id"], "anchor": t,
                         "stmt": f["statement"]})
print(f"  POPULATION (pinned): {len(univ)} anchors in the 56 gate cases")
for u in univ:
    lo = cf(u["anchor"])
    ch = CTX["contexts"][u["case"]]["text"].split("\n\n")
    u["chunks"] = ch
    hit = next((i for i, c in enumerate(ch) if lo in cf(c)), None)
    u["src_chunk"] = hit                       # source-rendered needle
    if hit is None:                            # state-native needle: highest overlap
        aw = cwords(u["anchor"])
        best, bi = -1, None
        for i, c in enumerate(ch):
            ov = len(aw & cwords(c))
            if ov > best:
                best, bi = ov, i
        u["nat_chunk"] = bi
    else:
        u["nat_chunk"] = hit
    u["present"] = hit is not None
    u["stratum"] = "CLEAN" if lo in ALL else "RENDERING"

pres = [u for u in univ if u["nat_chunk"] is not None]
print(f"  present-evidence (state-native needle locatable): {len(pres)}")
print(f"    CLEAN    : {sum(1 for u in pres if u['stratum'] == 'CLEAN')}")
print(f"    RENDERING: {sum(1 for u in pres if u['stratum'] == 'RENDERING')}")
print(f"  corner: {len(univ)} = {sum(1 for u in univ if u['nat_chunk'] is not None)} located "
      f"+ {sum(1 for u in univ if u['nat_chunk'] is None)} not locatable")
print(f"  (F3's 40 was 'source-rendered needle found among the chunks', which drops the "
      f"RENDERING stratum by construction.)")
print()


def recall(items: List[Dict[str, Any]], qkey: str, needle_key: str, k: int) -> float:
    hit = 0
    for u in items:
        w = cwords(u[qkey])
        if not w:
            continue
        scored = sorted(range(len(u["chunks"])),
                        key=lambda i: (-len(w & cwords(u["chunks"][i])), i))
        if u[needle_key] in scored[:k]:
            hit += 1
    return hit / len(items) if items else 0.0


print("  RECALL@k, query = FACT STATEMENT (production-realistic), needle = STATE-NATIVE")
print(f"     {'k':>3}{'ALL':>8}{'CLEAN':>9}{'RENDERING':>12}")
for k in (1, 2, 3, 5, 8):
    cl = [u for u in pres if u["stratum"] == "CLEAN"]
    rd = [u for u in pres if u["stratum"] == "RENDERING"]
    print(f"     {k:>3}{recall(pres, 'stmt', 'nat_chunk', k):>8.2f}"
          f"{recall(cl, 'stmt', 'nat_chunk', k):>9.2f}"
          f"{recall(rd, 'stmt', 'nat_chunk', k):>12.2f}")
print()
print("  RECALL@k, query = MANIFEST ANCHOR (benchmark-oracle), needle = STATE-NATIVE")
print(f"     {'k':>3}{'ALL':>8}{'CLEAN':>9}{'RENDERING':>12}")
for k in (1, 2, 3, 5, 8):
    cl = [u for u in pres if u["stratum"] == "CLEAN"]
    rd = [u for u in pres if u["stratum"] == "RENDERING"]
    print(f"     {k:>3}{recall(pres, 'anchor', 'nat_chunk', k):>8.2f}"
          f"{recall(cl, 'anchor', 'nat_chunk', k):>9.2f}"
          f"{recall(rd, 'anchor', 'nat_chunk', k):>12.2f}")
print()
print("  SAME, needle = SOURCE-RENDERED (what F3 scored)")
print(f"     {'k':>3}{'ALL':>8}{'CLEAN':>9}{'RENDERING':>12}")
for k in (1, 2, 3, 5, 8):
    cl = [u for u in pres if u["stratum"] == "CLEAN"]
    rd = [u for u in pres if u["stratum"] == "RENDERING"]
    print(f"     {k:>3}{recall(pres, 'stmt', 'src_chunk', k):>8.2f}"
          f"{recall(cl, 'stmt', 'src_chunk', k):>9.2f}"
          f"{recall(rd, 'stmt', 'src_chunk', k):>12.2f}")
print()
stmt3 = recall(pres, "stmt", "nat_chunk", 3)
anch3 = recall(pres, "anchor", "nat_chunk", 3)
print(f"  PRE-REGISTERED BAR: recall@3 >= 0.85 -> propose-then-verify viable.")
print(f"     production query @3 (state-native): {stmt3:.3f}  -> "
      f"{'CLEARS' if stmt3 >= 0.85 else 'DOES NOT CLEAR'}")
print(f"     oracle     query @3 (state-native): {anch3:.3f}")
print(f"     gap (oracle - production)          : {anch3 - stmt3:+.3f}  "
      f"<- s5.1's lexical disadvantage, production-decisive")
print()

# ------------------------------------------------------- g073 prediction check
print("=" * 100)
print("g073 PREDICTION - header-marker anchors of five")
print("=" * 100)
f73 = mf["g073"]
n_anchor = sum(len(f.get("gold_anchors") or []) for f in f73)
n_header = sum(1 for f in f73 for a in (f.get("gold_anchors") or [])
               if (a.get("anchor_text") or "").strip().startswith("["))
print(f"  g073 anchors: {n_anchor} total, {n_header} header markers")
st = CTX["contexts"]["g073"]["text"]
for f in f73:
    for a in (f.get("gold_anchors") or []):
        at = a.get("anchor_text") or ""
        lo = cf(at)
        h = at.strip().startswith("[")
        found = any(lo in cf(c) for c in st.split("\n\n")) or lo in cf(st)
        print(f"     {f['fact_id']:<10} header={h!s:<5} in-state={found!s:<5} p{a.get('page')}"
              f"  {at[:66]!r}")

(R / "recall_reinstrumented_2026-10-12.json").write_text(json.dumps({
    "f2_bookkeeping": {"joined": len(joined), "discriminated": len(dis),
                       "undiscriminated": len(und), "twin_also_low": len(twlow),
                       "six_named": twlow,
                       "semantic_caught": f"{sum(1 for j in sem if j['delta'] >= 0.1)}/{len(sem)}",
                       "interpretable_caught": f"{len(dis)}/{len(dis) + len(und)}"},
    "recall_population": {"anchors": len(univ), "located": len(pres),
                          "clean": sum(1 for u in pres if u["stratum"] == "CLEAN"),
                          "rendering": sum(1 for u in pres if u["stratum"] == "RENDERING")},
    "recall_at_k": {
        "production_query_state_native": {k: recall(pres, "stmt", "nat_chunk", k)
                                         for k in (1, 2, 3, 5, 8)},
        "oracle_query_state_native": {k: recall(pres, "anchor", "nat_chunk", k)
                                      for k in (1, 2, 3, 5, 8)},
        "production_query_source_rendered": {k: recall(pres, "stmt", "src_chunk", k)
                                             for k in (1, 2, 3, 5, 8)},
    },
    "g073": {"anchors": n_anchor, "header_markers": n_header},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {R / 'recall_reinstrumented_2026-10-12.json'}")
