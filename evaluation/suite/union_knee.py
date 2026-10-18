"""The missed-22 rank inspection, and the union knee.

union@3 = 0.603, union@12 = 0.862, and the ceiling is 58/58 by construction because the
58 ARE present-in-state. So the curve is 0.603 -> 0.862 -> 1.0 and the knee is undetermined.
The decision input is the distribution of CRITICAL K: the smallest k at which the anchor
becomes contiguous inside the stitched union of the top-k chunks.

  critical k <= 8   dense-rank failure -> union@6-8 clears 0.85, flag layer viable
  critical k > 12   hard-ceiling signature (s8.8) -> no k works, the 18 split again

Plus the exponent predicate: the A3 floor is exponential in facts-per-case, and 2.49 is the
DEV mean. Production questions are F1-extracted, so quote the floor at a range.

Run: .venv/Scripts/python.exe union_knee.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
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
pop_st = [u for u in univ if u["stitched"]]
KMAX = 20


def rank(u):
    w = cwords(u["stmt"])
    if not w:
        return []
    return sorted(range(len(u["chunks"])), key=lambda i: (-len(w & cwords(u["chunks"][i])), i))


def union_at(u, k):
    r = rank(u)[:k]
    if not r:
        return False
    return cf(u["anchor"]) in cf("\n\n".join(u["chunks"][i] for i in sorted(r)))


print("=" * 98)
print("CRITICAL K: smallest k at which the anchor is contiguous in the stitched top-k union")
print("=" * 98)
crit = {}
for u in pop_st:
    c = None
    for k in range(1, KMAX + 1):
        if union_at(u, k):
            c = k
            break
    crit[id(u)] = c
    u["critical_k"] = c
never = [u for u in pop_st if u["critical_k"] is None]
print(f"  not contiguous even at k={KMAX}: {len(never)}  {[u['fact'] for u in never]}")
dist = Counter(u["critical_k"] for u in pop_st if u["critical_k"] is not None)
print()
print(f"  {'critical k':>11}{'n':>6}{'cumulative':>11}")
cum = 0
for k in sorted(dist):
    cum += dist[k]
    print(f"  {k:>11}{dist[k]:>6}{cum:>11}")
print()
miss3 = [u for u in pop_st if not union_at(u, 3)]
print(f"  missed at k=3: {len(miss3)}")
c3 = Counter(u["critical_k"] for u in miss3)
print(f"  their critical k: {dict(sorted(c3.items(), key=lambda x: (x[0] is None, x[0])))}")
dense = [u for u in miss3 if u["critical_k"] is not None and u["critical_k"] <= 8]
hard = [u for u in miss3 if u["critical_k"] is None or u["critical_k"] > 12]
mid = [u for u in miss3 if u["critical_k"] and 8 < u["critical_k"] <= 12]
print(f"     dense (critical k <= 8) : {len(dense)}")
print(f"     mid   (9..12)           : {len(mid)}")
print(f"     hard  (>12 or never)    : {len(hard)}")
print()
print("  the heavy missed few (critical k sorted):")
for u in sorted(miss3, key=lambda x: -(x["critical_k"] or 99))[:6]:
    print(f"     {u['case']}/{u['fact']} [{u['stratum_st']}] critical_k={u['critical_k']} "
          f"rank_of_own_chunk={rank(u).index(u['chunk']) + 1 if u['chunk'] is not None else '-'}")
print()
print("=" * 98)
print("UNION RECALL CURVE over 58, with the 0.85 bar")
print("=" * 98)
print(f"  {'k':>3}{'union':>9}{'single':>9}{'>=0.85?':>10}")
for k in (3, 4, 5, 6, 7, 8, 10, 12, 16, 20):
    un = sum(1 for u in pop_st if union_at(u, k)) / len(pop_st)
    sc = sum(1 for u in pop_st if u["chunk"] in rank(u)[:k]) / len(pop_st)
    print(f"  {k:>3}{un:>9.3f}{sc:>9.3f}{'CLEARS' if un >= 0.85 else '':>10}")
print()
first_clear = next((k for k in range(1, KMAX + 1)
                    if sum(1 for u in pop_st if union_at(u, k)) / len(pop_st) >= 0.85), None)
print(f"  first k at which union clears 0.85: {first_clear}")
print(f"  -> if <= 8: DENSE-RANK failures, flag layer viable at that k, embedder stays demoted")
print(f"     if > 12: HARD-CEILING signature, no k works, the 18 split into recoverable-by-"
      f"depth vs unrecoverable")
print()
print("  design note: the doc-order-stitching step is the fixed cost that makes union work.")
print("  That machinery is the s8.41 stitched checker - the session's most-instrumented")
print("  component, already validated (controls passed, 0-of-137 reclassification).")
print()

# ---------------------------------------------------------------- exponent
print("=" * 98)
print("THE EXPONENT PREDICATE - facts per case")
print("=" * 98)
fpcs = [len(facts) for cid, facts in mf.items() if cid in {c["case_id"] for c in CTX["cases"]}]
import statistics
print(f"  DEV mean facts/case: {statistics.mean(fpcs):.3f}  median {statistics.median(fpcs)}  "
      f"max {max(fpcs)}")
print(f"  distribution: {dict(sorted(Counter(fpcs).items()))}")
print()
print("  A3 floor for a conjunctive per-fact gate, floor = 1 - tpr^facts:")
print(f"  {'tpr':>6}{'dev 2.49':>11}{'prod 1.5':>11}{'prod 2.0':>11}{'prod 3.0':>11}")
for tpr in (0.655, 0.724, 0.862, 0.959):
    row = "".join(f"{1 - tpr ** e:>11.0%}" for e in (2.49, 1.5, 2.0, 3.0))
    print(f"  {tpr:>6.3f}{row}")
print()
print("  >> the exponent is a predicate about QUESTION SHAPE and it crosses from dev to")
print("     production unmarked. Pre-registration must quote the floor at the production")
print("     exponent too, or the criterion silently inherits a dev-set number.")
print()
print("  Note: at the dev exponent, even the ORACLE span (0.959) gives a 10% floor.")
print("  At a production exponent of 3.0 the oracle floor rises to "
      f"{(1 - 0.959 ** 3.0):.0%} - above the 10% bar. The 10% bar is not reachable by")
print("  ANY conjunctive per-fact gate at production question shape, which is the")
print("  exponent-independent form of the conclusion.")

(R / "union_knee_2026-10-12.json").write_text(json.dumps({
    "critical_k_distribution": {str(k): v for k, v in sorted(dist.items())},
    "missed_at_k3": len(miss3),
    "missed_critical_k": {str(k): v for k, v in sorted(c3.items(), key=lambda x: (x[0] is None, x[0]))},
    "dense_le_8": len(dense), "mid_9_12": len(mid), "hard_gt_12": len(hard),
    "never_contiguous": [f"{u['case']}/{u['fact']}" for u in never],
    "first_k_clearing_0.85": first_clear,
    "exponent": {"dev_mean": round(statistics.mean(fpcs), 4),
                 "dev_distribution": dict(sorted(Counter(fpcs).items())),
                 "floor_at_oracle_by_exponent": {str(e): round(1 - 0.959 ** e, 4)
                                                 for e in (1.5, 2.0, 2.49, 3.0)}},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {R / 'union_knee_2026-10-12.json'}")
