"""Totals row + population line for the anchor cross-tab.

Rule: a count prints its population AND its total. Two reconstructions of the same
cross-tab disagreed (85 vs 93), so print it from the artifact rather than from prose.

Also settles: of the 19 provenance-unresolved anchors, how many are supported through
non-designated text by MEASUREMENT (fact statement source-searched against its own
book) rather than by inference from anchor-non-verbatimness.

Run: .venv/Scripts/python.exe totals_row.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}

from source_search import load, _norm  # noqa: E402
BOOKS = load()
CORPUS = {k: " ".join(_norm("\n".join(v["pages"])).split()).lower()
          for k, v in BOOKS.items()}
ALLCORP = " || ".join(CORPUS.values())


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


gate_chunks = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
gate_state = {cid: cf(v["text"]) for cid, v in CTX["contexts"].items()}

universe = []
for cid, facts in mf.items():
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(t) < 25 or t.startswith("["):
                continue
            universe.append({"case": cid, "fact": f["fact_id"], "text": t,
                             "src": a.get("source"), "page": a.get("page"),
                             "stmt": f["statement"]})

for u in universe:
    lo = cf(u["text"])
    u["verbatim"] = lo in ALLCORP
    g = u["case"]
    u["in_ctx"] = (g in gate_state) and (lo in gate_state[g]
                                         or any(lo in cf(c) for c in gate_chunks[g]))

N = len(universe)
cv = sum(u["verbatim"] for u in universe)
ic = sum(u["in_ctx"] for u in universe)
both = sum(u["verbatim"] and u["in_ctx"] for u in universe)
cv_abs = sum(u["verbatim"] and not u["in_ctx"] for u in universe)
nv_ic = sum(not u["verbatim"] and u["in_ctx"] for u in universe)
nv_abs = sum(not u["verbatim"] and not u["in_ctx"] for u in universe)

print("=" * 92)
print("ANCHOR CROSS-TAB - TOTALS ROW")
print("=" * 92)
print(f"  population (pinned universe): {N}   non-header manifest anchors, >=25 chars")
print()
print(f"  {'':<26}{'source-verbatim':>18}{'not-verbatim':>15}{'TOTAL':>8}")
print("  " + "-" * 66)
print(f"  {'in gate context':<26}{both:>18}{nv_ic:>15}{ic:>8}")
print(f"  {'absent from gate ctx':<26}{cv_abs:>18}{nv_abs:>15}{N - ic:>8}")
print("  " + "-" * 66)
print(f"  {'TOTAL':<26}{cv:>18}{N - cv:>15}{N:>8}")
print()
print(f"  arithmetic check: {both}+{cv_abs}+{nv_ic}+{nv_abs} = "
      f"{both + cv_abs + nv_ic + nv_abs} (population {N})")
print(f"  column check: {both}+{nv_ic} = {both + nv_ic} in-context; "
      f"{cv_abs}+{nv_abs} = {cv_abs + nv_abs} absent")
print()
print("  >> the cell 'source-verbatim, in context' is the CLEAN stratum = "
      f"{both}, not {cv}:")
print(f"     {cv} is the whole source-verbatim column, which includes the {cv_abs}")
print(f"     absent anchors. A reconstruction that adds {cv}+{cv_abs}+{nv_ic}+{nv_abs} "
      f"double-counts the {cv_abs}.")
print()

# ------------------------------------------------ measure, don't infer, the 19
print("=" * 92)
print("PROVENANCE STRATUM - measured, not inferred")
print("=" * 92)
print("  For each not-verbatim + absent anchor, source_search the FACT STATEMENT against")
print("  its own book. High content-word overlap = supported through non-designated text")
print("  (a measurement). Low overlap = the fact's evidence is genuinely missing.")
print()


def cwords(s):
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that",
            "this", "it", "as", "be", "by", "on", "for", "with", "from", "which"}
    return [w for w in re.sub(r"[^a-z0-9 ]+", " ", cf(s)).split()
            if w not in stop and len(w) > 2]


res = []
for u in universe:
    if u["verbatim"] or u["in_ctx"]:
        continue
    words = cwords(u["stmt"])
    if not words:
        continue
    bk = CORPUS.get(u["src"], "")
    got = sum(1 for w in words if w in bk)
    res.append((got / len(words), u))
res.sort(key=lambda x: x[0])
hi = sum(1 for r, _ in res if r >= 0.6)
mid = sum(1 for r, _ in res if 0.3 <= r < 0.6)
lo = sum(1 for r, _ in res if r < 0.3)
print(f"  provenance-unresolved anchors: {len(res)}")
print(f"     fact-statement overlap with its own book, >=0.60 : {hi}")
print(f"     0.30-0.59                                       : {mid}")
print(f"     <0.30                                           : {lo}")
print(f"     -> SUPPORTED THROUGH NON-DESIGNATED TEXT: {hi}/{len(res)} = "
      f"{hi/len(res):.0%} (measured)" if res else "  none")
print()
print("  lowest 4 and highest 4:")
for r, u in res[:4]:
    print(f"     {r:.2f}  {u['case']}/{u['fact']}: {u['stmt'][:62]}")
print("     ...")
for r, u in res[-4:]:
    print(f"     {r:.2f}  {u['case']}/{u['fact']}: {u['stmt'][:62]}")
print()

# ------------------------------------------------------------- strata for run
strata = {"CLEAN": [], "RENDERING": [], "PROVENANCE": [], "TRUE_LOSS": []}
for u in universe:
    k = ("CLEAN" if u["verbatim"] else "RENDERING") if u["in_ctx"] else \
        (("TRUE_LOSS" if u["verbatim"] else "PROVENANCE"))
    strata[k].append(u)
print("=" * 92)
print("RUN STRATA (population = %d anchors, plus paired mutants)" % N)
print("=" * 92)
for k, v in strata.items():
    print(f"  {k:<12} n={len(v):<4} prediction "
          + {"CLEAN": ">=0.90", "RENDERING": "within 0.10 of CLEAN",
             "PROVENANCE": "0.40-0.70 mid band", "TRUE_LOSS": "low"}[k])
print()

(R / "anchor_totals_2026-10-12.json").write_text(json.dumps({
    "population": N,
    "cross_tab": {"in_context_verbatim": both, "in_context_not_verbatim": nv_ic,
                  "absent_verbatim": cv_abs, "absent_not_verbatim": nv_abs,
                  "totals": {"in_context": ic, "absent": N - ic,
                             "verbatim": cv, "not_verbatim": N - cv}},
    "strata": {k: len(v) for k, v in strata.items()},
    "provenance_measured": {"n": len(res), "overlap_ge_0.6": hi,
                            "overlap_0.3_0.59": mid, "overlap_lt_0.3": lo},
    "provenance_detail": [{"case": u["case"], "fact": u["fact"],
                           "overlap": round(r, 3), "stmt": u["stmt"][:80]}
                          for r, u in res],
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {R / 'anchor_totals_2026-10-12.json'}")
