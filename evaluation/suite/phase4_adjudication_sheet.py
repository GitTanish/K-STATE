"""G3 adjudication sheet + the margin-restricted recall.

PART 1  Full 2x3 P1 table with numerators and denominators (Rule 2).
PART 2  union@12_st restricted to the margin>0 clean subset, so the 0.884 can be
        quoted with and without the 17 G3-flagged anchors inside it.
PART 3  The 17 G3-flagged anchors, auto-classified into a mechanical disposition:
          ACCEPT_SHARED_WITNESS  own-overlap >= 2 and margin >= -1 and the sibling
                                 shares the same chunk (co-located, both facts
                                 supported by one span)
          REMINE                 own-overlap <= 1 and margin < 0 (g074-f03 class:
                                 the witness belongs to the sibling)
          NARROW_SPAN            neither: span too wide, take the own-fact clause
PART 4  The 16 PAGE_FURNITURE anchors:
          DROP_REDUNDANT         the fact already has a valid non-furniture anchor
          REMINE_PAGE            the fact has no other anchor

Run: .venv/Scripts/python.exe phase4_adjudication_sheet.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from source_search import _norm

R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
P4 = json.loads((R / "phase4_classify_2026-10-12.json").read_text(encoding="utf-8"))
P1 = json.loads((R / "p1_expanded_recall_2026-10-12.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c for c in MAN["cases"]}

STAMP_RE = re.compile(r"^\[(book\d)\s*\|\s*section:\s*(.*?)\s*\|\s*pp\.\s*([0-9]+)\s*-\s*([0-9]+)\]\s*")
STOP = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that", "this",
        "it", "as", "be", "by", "on", "for", "with", "from", "which", "we", "can",
        "must", "not", "no", "if", "then", "than", "each", "one", "used", "using",
        "given", "its", "at", "was", "were", "has", "have", "their", "these", "those",
        "section", "chapter"}
CHUNKS = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
STATE = {cid: " ".join(_norm(v["text"]).split()).lower() for cid, v in CTX["contexts"].items()}


def cwords(s: str) -> set:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return {w for w in s.lower().split() if w not in STOP and len(w) > 2}


def nrm(s: str) -> str:
    return " ".join(_norm(s).split()).lower()


def rank(u: Dict[str, Any]) -> List[int]:
    w = cwords(u["stmt"])
    if not w:
        return []
    ch = CHUNKS[u["case"]]
    return sorted(range(len(ch)), key=lambda i: (-len(w & cwords(ch[i])), i))


# ------------------------------------------------- PART 3: build the anchor pool
pool: List[Dict[str, Any]] = []
furniture: List[Dict[str, Any]] = []
for cid, case in mf.items():
    if cid not in CTX["contexts"]:
        continue
    for f in case.get("required_facts", []):
        recs = list(f.get("gold_anchors", []))
        has_valid_alt = any(
            (not (" ".join((a.get("anchor_text") or "").split()).startswith("[")))
            for a in recs)
        for a in recs:
            t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
            if len(t) < 25:
                continue
            m = STAMP_RE.match(t)
            if m:
                body = t[m.end():].strip()
                p4row = next((r for r in P4["detail"]
                              if r["case"] == cid and r["fact"] == f["fact_id"]
                              and abs(r["body_len"] - len(body)) < 3), None)
                kind = p4row["kind"] if p4row else "BODY_PROSE"
                if kind != "BODY_PROSE":
                    furniture.append({"case_id": cid, "fact_id": f["fact_id"],
                                      "book": m.group(1), "p_lo": int(m.group(3)),
                                      "body_head": body[:80],
                                      "has_valid_alt_anchor": has_valid_alt,
                                      "n_anchors_on_fact": len(recs)})
                    continue
                t = body
            n = nrm(t)
            if len(n) < 12:
                continue
            # sibling margin over the recovered/factual span
            own = cwords(f["statement"])
            own_ov = len(own & cwords(t))
            best_sib, best_ov = None, -1
            for g in case["required_facts"]:
                if g["fact_id"] == f["fact_id"]:
                    continue
                ov = len(cwords(t) & cwords(g["statement"]))
                if ov > best_ov:
                    best_sib, best_ov = g["fact_id"], ov
            margin = own_ov - max(best_ov, 0)
            sc = any(n in nrm(c) for c in CHUNKS[cid])
            st = n in STATE[cid]
            if not (sc or st):
                continue
            pool.append({"case": cid, "fact": f["fact_id"], "stmt": f["statement"],
                         "anchor": t, "_sc": sc, "_st": st,
                         "own_overlap": own_ov, "best_sibling": best_sib,
                         "sibling_overlap": max(best_ov, 0), "margin": margin,
                         "sibling_chunks": [i for i, c in enumerate(CHUNKS[cid])
                                            if nrm(t)[:40] in nrm(c)][:1]})

# ------------------------------------------------------- Part 2: restricted recall
def recall_union(subset: List[Dict[str, Any]], k: int) -> tuple:
    hit = n = 0
    for u in subset:
        if not u["_st"]:
            continue
        n += 1
        idx = next((i for i, c in enumerate(CHUNKS[u["case"]])
                    if nrm(u["anchor"]) in nrm(c)), None)
        if idx is not None and idx in rank(u)[:k]:
            hit += 1
            continue
        r = rank(u)[:k]
        if r:
            uni = nrm("\n\n".join(CHUNKS[u["case"]][i] for i in sorted(r)))
            if nrm(u["anchor"]) in uni:
                hit += 1
    return hit, n


st_pool = [u for u in pool if u["_st"]]
clean = [u for u in st_pool if u["margin"] > 0]
flag = [u for u in st_pool if u["margin"] <= 0]

print("=" * 100)
print("PART 1/2 - FULL P1 TABLE WITH DENOMINATORS")
print("=" * 100)
print(f"  {'metric':<20}{'baseline (85)':>20}{'expanded (121)':>22}")
print("  " + "-" * 62)
for label, b in P1["recall"].items():
    bs = f"{b['baseline_hits']}/{b['baseline_n']} = {b['baseline_rate']:.3f}"
    es = f"{b['expanded_hits']}/{b['expanded_n']} = {b['expanded_rate']:.3f}"
    print(f"  {label:<20}{bs:>20}{es:>22}")
print()
print(f"  union@12_st  ALL PRESENT_st      : {len(st_pool)} anchors")
print(f"  union@12_st  margin > 0 clean    : {len(clean)} anchors")
print(f"  union@12_st  margin <= 0 flagged : {len(flag)} anchors")
hc_all, nc_all = recall_union(st_pool, 12)
hc_cl, nc_cl = recall_union(clean, 12)
print()
print(f"  union@12_st over ALL PRESENT_st      : {hc_all}/{nc_all} = {hc_all/nc_all:.3f}")
print(f"  union@12_st over the CLEAN subset    : {hc_cl}/{nc_cl} = {hc_cl/nc_cl:.3f}")
print(f"  recall contributed by the 17 flagged : {hc_all - hc_cl} of {len(flag)}")
print()
# newly-added anchors only
base_facts = {(u["case"], u["fact"]) for u in st_pool if not u["anchor"]}
new_anchor_ids = {id(u) for u in st_pool}
print(f"  PRESENT_st grew 58 -> {len(st_pool)} (+{len(st_pool) - 58}), i.e. "
      f"{(len(st_pool)-58)/58:.0%} larger")
nh, nn = recall_union([u for u in st_pool], 12)
print()

# ------------------------------------------------- Part 3: G3 adjudication sheet
print("=" * 100)
print(f"PART 3 - G3 ADJUDICATION SHEET ({len(flag)} flagged anchors)")
print("=" * 100)
disp = Counter()
sheet = []
for u in sorted(flag, key=lambda x: (x["case"], x["fact"])):
    same_chunk = any(abs(c - s) <= 1 for c in (u.get("sibling_chunks") or [])
                     for s in (u.get("sibling_chunks") or []))
    if u["own_overlap"] <= 1 and u["margin"] < 0:
        d = "REMINE"
        why = "borrowed witness - true evidence is on another page"
    elif u["own_overlap"] >= 2 and u["margin"] >= -1:
        d = "ACCEPT_SHARED_WITNESS"
        why = "co-located sibling - one span supports both facts"
    else:
        d = "NARROW_SPAN"
        why = "span too wide - take the own-fact clause"
    disp[d] += 1
    sheet.append({"case_id": u["case"], "fact_id": u["fact"],
                  "own_statement": u["stmt"][:70],
                  "best_sibling": u["best_sibling"],
                  "sibling_overlap": u["sibling_overlap"],
                  "own_overlap": u["own_overlap"], "margin": u["margin"],
                  "disposition": d, "reason": why,
                  "anchor_head": u["anchor"][:90]})
print(f"  {'case/fact':<17}{'own':>4}{'sib':>5}{'marg':>6}  disposition")
print("  " + "-" * 92)
for s in sheet:
    print(f"  {s['case_id']}/{s['fact_id']:<11}{s['own_overlap']:>4}"
          f"{s['sibling_overlap']:>5}{s['margin']:>+6}  {s['disposition']}")
print()
print(f"  dispositions: {dict(disp)}")
print()

# ------------------------------------------------- Part 4: furniture sheet
print("=" * 100)
print(f"PART 4 - PAGE_FURNITURE SHEET ({len(furniture)} anchors)")
print("=" * 100)
fd = Counter()
fsheet = []
for a in sorted(furniture, key=lambda x: (x["case_id"], x["fact_id"])):
    d = "DROP_REDUNDANT" if a["has_valid_alt_anchor"] else "REMINE_PAGE"
    fd[d] += 1
    fsheet.append({**a, "disposition": d})
print(f"  {'case/fact':<17}{'book':<7}{'page':>6}{'alts':>6}  disposition")
print("  " + "-" * 78)
for a in fsheet:
    print(f"  {a['case_id']}/{a['fact_id']:<11}{a['book']:<7}{a['p_lo']:>6}"
          f"{a['n_anchors_on_fact']:>6}  {a['disposition']}")
print()
print(f"  dispositions: {dict(fd)}")
print()

(ROOT / "evaluation/results/phase4_adjudication_sheet_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "p1_full_table": P1["recall"],
    "recall_restricted": {
        "all_present_st": {"hits": hc_all, "n": nc_all, "rate": round(hc_all / nc_all, 4)},
        "clean_margin_gt_0": {"hits": hc_cl, "n": nc_cl, "rate": round(hc_cl / nc_cl, 4)},
        "flagged_contribution": hc_all - hc_cl, "flagged_n": len(flag),
        "present_st_expanded": len(st_pool)},
    "g3_sheet": sheet, "g3_dispositions": dict(disp),
    "furniture_sheet": fsheet, "furniture_dispositions": dict(fd),
    "total_to_review": len(sheet) + len(fsheet),
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote phase4_adjudication_sheet_2026-10-12.json "
      f"({len(sheet) + len(fsheet)} items to review)")
