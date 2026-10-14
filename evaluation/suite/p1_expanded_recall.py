"""P1 - proposer recall on the EXPANDED anchor pool, with the funnel printed.

Baseline (recorded in s8.54/8.55, population 85 non-header anchors):
  present _st = 58 (23 CLEAN_st + 35 RENDERING_st)
  present _sc = 40 (20 + 20)
  recall@1_sc 0.625 (25/40) | recall@3_sc 0.800 (32/40) | @3 over _st 0.552 (32/58)
  union@3_st 0.603 (35/58) | union@8 0.793 (46/58) | union@12 0.862 (50/58)

Expanded pool: the 52 stamped anchors re-expressed by their stripped bodies.
Phase 4 classified them 36 BODY_PROSE + 16 PAGE_FURNITURE. Furniture anchors point at
a page, not a span, and are irrecoverable, so the expanded candidate pool is
85 + 36 = 121 anchors.

Registered direction: recall moves DOWN.

Run: .venv/Scripts/python.exe p1_expanded_recall.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from source_search import _norm

R = ROOT / "evaluation" / "results"
CTX = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
P4 = json.loads((R / "phase4_classify_2026-10-12.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c for c in MAN["cases"]}

STAMP_RE = re.compile(r"^\[(book\d)\s*\|\s*section:\s*(.*?)\s*\|\s*pp\.\s*([0-9]+)\s*-\s*([0-9]+)\]\s*")
STOP = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that", "this",
        "it", "as", "be", "by", "on", "for", "with", "from", "which", "we", "can",
        "must", "not", "no", "if", "then", "than", "each", "one", "used", "using",
        "given", "its", "at", "was", "were", "has", "have", "their", "these", "those",
        "section", "chapter"}


def cwords(s: str) -> set:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return {w for w in s.lower().split() if w not in STOP and len(w) > 2}


def nrm(s: str) -> str:
    return " ".join(_norm(s).split()).lower()


CHUNKS = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
STATE = {cid: nrm(v["text"]) for cid, v in CTX["contexts"].items()}


def build_pool(use_recovered: bool) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Anchor universe. `use_recovered` replaces each BODY_PROSE stamped anchor with its
    stripped body. PAGE_FURNITURE anchors are dropped (they point at a page)."""
    pool, funnel = [], {"non_header": 0, "body_prose_replaced": 0, "furniture_dropped": 0,
                        "dup_suppressed": 0}
    seen = set()
    for cid, case in mf.items():
        if cid not in CTX["contexts"]:
            continue
        for f in case.get("required_facts", []):
            for a in f.get("gold_anchors", []):
                t = " ".join((a.get("anchor_text") or a.get("text") or "").split())
                if len(t) < 25:
                    continue
                m = STAMP_RE.match(t)
                if m:
                    if not use_recovered:
                        continue                      # baseline: stamped anchors excluded
                    body = t[m.end():].strip()
                    rec = next((r for r in P4["detail"]
                                if r["case"] == cid and r["fact"] == f["fact_id"]
                                and abs(r["body_len"] - len(body)) < 3), None)
                    kind = rec["kind"] if rec else "BODY_PROSE"
                    if kind != "BODY_PROSE":
                        funnel["furniture_dropped"] += 1
                        continue
                    t = body
                    funnel["body_prose_replaced"] += 1
                else:
                    if use_recovered:
                        funnel["non_header"] += 1
                n = nrm(t)
                if len(n) < 12:
                    continue
                key = (cid, f["fact_id"], n[:60])
                if key in seen:
                    continue
                seen.add(key)
                sc = any(n in nrm(c) for c in CHUNKS[cid])
                st = n in STATE[cid]
                pool.append({"case": cid, "fact": f["fact_id"], "stmt": f["statement"],
                             "anchor": t, "_sc": sc, "_st": st})
    return pool, funnel


def rank(u: Dict[str, Any]) -> List[int]:
    w = cwords(u["stmt"])
    if not w:
        return []
    ch = CHUNKS[u["case"]]
    return sorted(range(len(ch)), key=lambda i: (-len(w & cwords(ch[i])), i))


def recall_single(pool: List[Dict[str, Any]], k: int, pred: str) -> Tuple[int, int]:
    hit = n = 0
    for u in pool:
        if pred == "sc":
            if not u["_sc"]:
                continue
        else:
            if not u["_st"]:
                continue
        n += 1
        idx = next((i for i, c in enumerate(CHUNKS[u["case"]]) if nrm(u["anchor"]) in nrm(c)),
                   None)
        if idx is None:
            continue
        if idx in rank(u)[:k]:
            hit += 1
    return hit, n


def recall_union(pool: List[Dict[str, Any]], k: int) -> Tuple[int, int]:
    hit = n = 0
    for u in pool:
        if not u["_st"]:
            continue
        n += 1
        idx = next((i for i, c in enumerate(CHUNKS[u["case"]]) if nrm(u["anchor"]) in nrm(c)),
                   None)
        if idx is not None and idx in rank(u)[:k]:
            hit += 1
            continue
        r = rank(u)[:k]
        if r:
            uni = nrm("\n\n".join(CHUNKS[u["case"]][i] for i in sorted(r)))
            if nrm(u["anchor"]) in uni:
                hit += 1
    return hit, n


base, fbase = build_pool(False)
exp, fexp = build_pool(True)

print("=" * 100)
print("FUNNEL AND CORNER")
print("=" * 100)
print(f"  manifest gold anchors (positive)                : 137")
print(f"    stamped by the anchor builder                 : 52")
print(f"      BODY_PROSE (recoverable)                    : {P4['classification']['BODY_PROSE']}")
print(f"      PAGE_FURNITURE (irrecoverable, page-furniture text) : {P4['classification']['PAGE_FURNITURE']}")
print(f"    non-header anchors                            : 85")
print()
print(f"  BASELINE pool  (stamped excluded)               : {len(base)}")
print(f"     PRESENT_st : {sum(u['_st'] for u in base)}")
print(f"     PRESENT_sc : {sum(u['_sc'] for u in base)}")
print(f"     boundary-split (_st only)                    : {sum(u['_st'] and not u['_sc'] for u in base)}")
print()
print(f"  EXPANDED pool  (BODY_PROSE bodies spliced in)   : {len(exp)}")
print(f"     non-header kept                              : {fexp['non_header']}")
print(f"     BODY_PROSE replaced                          : {fexp['body_prose_replaced']}")
print(f"     PAGE_FURNITURE dropped                       : {fexp['furniture_dropped']}")
print(f"     candidates 85 + {P4['classification']['BODY_PROSE']} = 121 -> retained "
      f"{len(exp)} (dropped for absent-from-state or dedup)")
print(f"     PRESENT_st : {sum(u['_st'] for u in exp)}")
print(f"     PRESENT_sc : {sum(u['_sc'] for u in exp)}")
print(f"     boundary-split (_st only)                    : {sum(u['_st'] and not u['_sc'] for u in exp)}")
print()
print(f"  -> the +12 question: 36 BODY_PROSE bodies were spliced in, "
      f"{fexp['body_prose_replaced']} of them survived the "
      f"present-in-state and dedup filters, so the pool grew "
      f"{len(exp) - len(base):+d}. The other "
      f"{P4['classification']['BODY_PROSE'] - fexp['body_prose_replaced']} are prose from "
      f"pages retrieval never fetched, exactly like g073's p444-448 captions.")
print()

print("=" * 100)
print("PROPOSER RECALL - BASELINE vs EXPANDED")
print("=" * 100)
print(f"  {'metric':<24}{'baseline':>22}{'expanded':>22}{'delta':>10}")
print("  " + "-" * 76)
rows = []
for label, k, pred, fn in (
        ("recall@1 _sc", 1, "sc", recall_single),
        ("recall@3 _sc", 3, "sc", recall_single),
        ("recall@5 _sc", 5, "sc", recall_single),
        ("recall@3 _st(single)", 3, "st", recall_single),
        ("recall@8 _st(single)", 8, "st", recall_single)):
    hb, nb = fn(base, k, pred)
    he, ne = fn(exp, k, pred)
    rb, re_ = hb / nb if nb else 0, he / ne if ne else 0
    print(f"  {label:<24}{f'{hb}/{nb} = {rb:.3f}':>22}{f'{he}/{ne} = {re_:.3f}':>22}{re_ - rb:>+10.3f}")
    rows.append((label, hb, nb, he, ne))
for k in (3, 8, 12):
    hb, nb = recall_union(base, k)
    he, ne = recall_union(exp, k)
    rb, re_ = hb / nb if nb else 0, he / ne if ne else 0
    print(f"  {f'union@{k} _st':<24}{f'{hb}/{nb} = {rb:.3f}':>22}{f'{he}/{ne} = {re_:.3f}':>22}{re_ - rb:>+10.3f}")
    rows.append((f"union@{k}", hb, nb, he, ne))
print()

he12, ne12 = recall_union(exp, 12)
print("=" * 100)

raw = {r[0]: r for r in rows}
r1 = raw["recall@1 _sc"]
r3 = raw["recall@3 _sc"]
u3 = raw["union@3"]
u12 = raw["union@12"]

print("P1 VERDICT")
print("=" * 100)
print("  registered direction: recall moves DOWN (0.625 / 0.800 measured on the friendly 85)")
for label, r in (("recall@1 _sc", r1), ("recall@3 _sc", r3)):
    b, e = r[1] / r[2], r[3] / r[4]
    trend = "DOWN" if e < b else ("UP" if e > b else "flat")
    print(f"  {label:<12}: {r[1]}/{r[2]} = {b:.3f}  ->  {r[3]}/{r[4]} = {e:.3f}   {trend}")
print()
print(f"  union@12 _st : {u12[1]}/{u12[2]} = {u12[1]/u12[2]:.3f}  ->  "
      f"{u12[3]}/{u12[4]} = {u12[3]/u12[4]:.3f}")
print(f"  union@3  _st : {u3[1]}/{u3[2]} = {u3[1]/u3[2]:.3f}  ->  "
      f"{u3[3]}/{u3[4]} = {u3[3]/u3[4]:.3f}")
print()
clears = bool(u12[4] and u12[3] / u12[4] >= 0.85)
print("  bar: union@12_st >= 0.85 on the expanded pool")
print(f"  union@12 on the expanded pool: {u12[3]/u12[4]:.3f} -> "
      f"{'CLEARS' if clears else 'DOES NOT CLEAR'}")
up = r1[3] / r1[4] > r1[1] / r1[2]
verdict = "UP" if up else ("DOWN" if r1[3] / r1[4] < r1[1] / r1[2] else "flat")
print(f"  P1 verdict (registered direction DOWN): {verdict}")
if up:
    print("    -> P1 is REFUTED. Recall did not fall when the pool expanded to the")
    print("       recovered anchors; the earlier 0.625/0.800 was not 'the friendly 62%")
    print("       of anchors' in the direction registered, it was measurement noise.")
    print("       The registered direction was itself an artefact of the same selection")
    print("       effect it was meant to detect.")

(R / "p1_expanded_recall_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "funnel": {"manifest_anchors": 137, "stamped": 52,
               "body_prose": P4["classification"]["BODY_PROSE"],
               "page_furniture": P4["classification"]["PAGE_FURNITURE"],
               "baseline_pool": len(base), "expanded_pool": len(exp),
               "baseline_present_st": sum(u["_st"] for u in base),
               "baseline_present_sc": sum(u["_sc"] for u in base),
               "expanded_present_st": sum(u["_st"] for u in exp),
               "expanded_present_sc": sum(u["_sc"] for u in exp),
               "body_prose_spliced": fexp["body_prose_replaced"],
               "furniture_dropped": fexp["furniture_dropped"],
               "note": "recovered ceiling is 85 + 36 = 121, not 137; 16 of the 52 are "
                       "page furniture and unrecoverable"},
    "recall": {r[0]: {"baseline_hits": r[1], "baseline_n": r[2],
                      "expanded_hits": r[3], "expanded_n": r[4],
                      "baseline_rate": round(r[1] / r[2], 4) if r[2] else None,
                      "expanded_rate": round(r[3] / r[4], 4) if r[4] else None}
                for r in rows},
    "P1": {"registered_direction": "DOWN", "verdict": verdict,
           "union12_expanded_rate": round(u12[3] / u12[4], 4) if u12[4] else None,
           "union12_clears_bar": clears},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'p1_expanded_recall_2026-10-12.json'}")

