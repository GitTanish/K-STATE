"""Free checks that set the population run's design.

A  CROSS-TAB  corpus-verbatim x context-present on ONE pinned anchor universe, to
   reconcile the 88-present (s8.46) and 85-verbatim (s8.49) counts and pin a canonical
   extraction for every verbatim claim.
B  g080 ANCHOR CLASSIFICATION - clean-85 or paraphrase-54? Decides whether the -0.23 is
   span-form drag or form-mismatch.
C  ABSENT-STRATUM DECOMPOSITION - split the one-half/absent anchors by corpus-verbatimness.
   Verbatim = true retrieval loss. Paraphrase = facts supported through non-designated
   text (s8.7's 38-fact class, measured directly).
D  MUTATOR UPGRADES - attribution first-class, number-bearing anchors mined deliberately.

Run: .venv/Scripts/python.exe anchor_reconciliation.py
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

from source_search import load, _norm  # noqa: E402
BOOKS = load()
CORPUS = {k: " ".join(_norm("\n".join(v["pages"])).split()).lower()
          for k, v in BOOKS.items()}
ALLCORP = " || ".join(CORPUS.values())


def cf(s: str) -> str:
    return " ".join(s.split()).lower()


gate_chunks = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
gate_state = {cid: cf(v["text"]) for cid, v in CTX["contexts"].items()}

# --------------------------------------------------- A: pinned universe + cross-tab
print("=" * 104)
print("A - CROSS-TAB on one pinned anchor universe")
print("=" * 104)

universe = []
for cid, facts in mf.items():
    for f in facts:
        for a in (f.get("gold_anchors") or []):
            t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(t) < 25:
                continue
            header = t.startswith("[")
            universe.append({"case": cid, "fact": f["fact_id"], "text": t,
                             "header": header, "src": a.get("source"),
                             "page": a.get("page"), "anchor": a})

nonheader = [u for u in universe if not u["header"]]
print(f"  manifest anchors with usable text (>=25 chars): {len(universe)}")
print(f"  of which header-marker anchors               : {sum(u['header'] for u in universe)}")
print(f"  PINNED UNIVERSE (non-header)                 : {len(nonheader)}")
print()

for u in nonheader:
    lo = cf(u["text"])
    u["corpus_verbatim"] = lo in ALLCORP
    g = u["case"]
    if g in gate_state:
        u["ctx_single"] = any(lo in cf(c) for c in gate_chunks[g])
        u["ctx_stitched"] = lo in gate_state[g]
    else:
        u["ctx_single"] = u["ctx_stitched"] = None

cv = sum(u["corpus_verbatim"] for u in nonheader)
cs = sum(u["ctx_stitched"] for u in nonheader if u["ctx_stitched"] is not None)
both = sum(u["corpus_verbatim"] and u["ctx_stitched"] for u in nonheader
           if u["ctx_stitched"] is not None)
print(f"  corpus-verbatim         : {cv}")
print(f"  context-present (stitch): {cs}  (over the {sum(1 for u in nonheader if u['ctx_stitched'] is not None)} anchors in the 56 gate cases)")
print(f"  BOTH                    : {both}")
print()
print("  cross-tab (context rows x corpus cols), over gate cases only:")
gg = [u for u in nonheader if u["ctx_stitched"] is not None]
rows = {("single", True), }
tab = {}
for u in gg:
    r = "single/stitched" if u["ctx_stitched"] else ("single-only" if u["ctx_single"] else "absent")
    c = "corpus-verbatim" if u["corpus_verbatim"] else "not-verbatim"
    tab[(r, c)] = tab.get((r, c), 0) + 1
print(f"     {'':<18}{'corpus-verbatim':>18}{'not-verbatim':>14}")
for r in ("single/stitched", "single-only", "absent"):
    print(f"     {r:<18}{tab.get((r, 'corpus-verbatim'), 0):>18}"
          f"{tab.get((r, 'not-verbatim'), 0):>14}")
print()
impossible = sum(1 for u in gg if u["ctx_stitched"] and not u["corpus_verbatim"])
print(f"  present-in-context BUT NOT verbatim-in-corpus: {impossible}")
print("  -> if >0, the two text extractions differ (pymupdf4llm chunk vs PyMuPDF page).")
print()

# ------------------------------------------------------------------ B: g080
print("=" * 104
      )
print("B - g080 ANCHOR CLASSIFICATION (the -0.23 control)")
print("=" * 104
      )
for u in nonheader:
    if u["case"] != "g080":
        continue
    st = pc["g080"]["per_fact_canonical"].get(
        f"fact_{[f['fact_id'] for f in mf['g080']].index(u['fact']):02d}", {})
    print(f"  {u['fact']}: corpus_verbatim={u['corpus_verbatim']}  "
          f"ctx_single={u['ctx_single']} ctx_stitched={u['ctx_stitched']}")
    print(f"     noul(paraphrase)={st.get('mean')}")
    print(f"     src={u['src']} p{u['page']}")
    print(f"     text: {u['text'][:110]!r}")
    print()
print(f"  >> if every g080 anchor is corpus_verbatim=True, g080 is in the CLEAN-85 set and")
print(f"     the -0.23 is genuine span-form drag. If any is False, that anchor's 'span")
print(f"     question' was a paraphrase question in span clothing -> form-mismatch.")

# ------------------------------------------------------- C: absent decomposition
print()
print("=" * 104)
print("C - ABSENT-STRATUM DECOMPOSITION by corpus-verbatimness")
print("=" * 104)
for cid, facts in mf.items():
    pass
strata: Dict[str, list] = {}
for u in gg:
    if u["ctx_stitched"]:
        k = "present"
    elif u["ctx_single"]:
        k = "present"
    else:
        k = "absent"
    v = "corpus-verbatim" if u["corpus_verbatim"] else "authored-paraphrase"
    strata.setdefault(k, []).append(u)
for k in ("present", "absent"):
    vv = strata.get(k, [])
    a = [u for u in vv if u["corpus_verbatim"]]
    b = [u for u in vv if not u["corpus_verbatim"]]
    print(f"  {k:<8} n={len(vv):<4} corpus-verbatim {len(a):<4} "
          f"authored-paraphrase {len(b)}")
abs_v = [u for u in strata.get("absent", []) if u["corpus_verbatim"]]
abs_p = [u for u in strata.get("absent", []) if not u["corpus_verbatim"]]
print()
print(f"  absent + corpus-verbatim     : {len(abs_v)}  -> TRUE RETRIEVAL LOSS")
print(f"  absent + authored-paraphrase  : {len(abs_p)}  -> SUPPORT THROUGH")
print( "     NON-DESIGNATED TEXT (s8.7's 38-fact class, measured directly)")
print()
if abs_v and abs_p:
    print("  examples of each:")
    for lbl, grp in (("TRUE RETRIEVAL LOSS", abs_v[:3]), ("NON-DESIGNATED SUPPORT", abs_p[:3])):
        print(f"    {lbl}:")
        for u in grp:
            print(f"       {u['case']}/{u['fact']} p{u['page']}: {u['text'][:80]!r}")

# ------------------------------------------------------------- D: mutator upgrade
print()
print("=" * 104)
print("D - MUTATOR UPGRADES: attribution first-class, number-bearing anchors mined")
print("=" * 104)
NUMBERED = [u for u in nonheader if re.search(r"\d+(?:\.\d+)?%?", u["text"])]
AUTH = [u for u in nonheader
        if re.search(r"\b(Bishop|Geron|Goodfellow)\b", u["text"], re.I)
        or re.search(r"\bbook[123]\b", u["text"], re.I)]
print(f"  number-bearing anchors: {len(NUMBERED)} (numeric mutator was 2 of 42)")
print(f"  attribution-bearing   : {len(AUTH)} (attribution mutator was 0 of 42)")
print()
print("  attribution-bearing samples:")
for u in AUTH[:4]:
    print(f"     {u['case']}/{u['fact']} p{u['page']}: {u['text'][:95]!r}")
print()
print(">> attribution is the g055/g059 hazard class and the mutator that currently yields")
print("   nothing, because the anchors carry no author names to swap. The upgrade swaps the")
print("   SOURCE of the anchor (book/page metadata) onto the claim instead: take a span")
print("   from book1 and attribute it to book3. Mineable with the metadata already present.")

(R / "anchor_reconciliation_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "pinned_universe": {"total_usable": len(universe), "header_marker": sum(u["header"] for u in universe),
                        "non_header": len(nonheader)},
    "counts": {"corpus_verbatim": cv, "context_present_stitched": cs, "both": both,
               "present_but_not_corpus_verbatim": impossible},
    "cross_tab": {f"{r}|{c}": n for (r, c), n in tab.items()},
    "absent_decomposition": {
        "true_retrieval_loss": len(abs_v),
        "non_designated_support": len(abs_p),
        "examples_retrieval_loss": [f"{u['case']}/{u['fact']}" for u in abs_v[:10]],
        "examples_non_designated": [f"{u['case']}/{u['fact']}" for u in abs_p[:10]],
    },
    "mutator_targets": {"number_bearing": len(NUMBERED),
                        "attribution_bearing": len(AUTH)},
    "g080_anchors": [{"fact": u["fact"], "corpus_verbatim": u["corpus_verbatim"],
                      "ctx_single": u["ctx_single"], "ctx_stitched": u["ctx_stitched"],
                      "page": u["page"], "src": u["src"]}
                     for u in nonheader if u["case"] == "g080"],
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'anchor_reconciliation_2026-10-12.json'}")
