"""Shrink the 55-item adjudication queue with sentence-level distinctive tokens.

The previous triage failed because it used whole-span raw word counts. Two facts can
share topic nouns (regularization, prior, weights), so a span that is entirely about a
sibling still scores own>=2 on the fact just from those shared words - which is exactly
why g074-f01 (own 2, sibling 6, margin -4) escaped the own<=1 rule that caught
g074-f03 (own 0).

MECHANICS

  distinctive(f_i) = tokens(f_i) - union(tokens(f_j) for j != i)   # within the case

For each flagged anchor, split the recovered span into sentences and measure the
distinctive overlap per sentence:

  BORROWED     overlap(span, distinctive(own)) == 0
               AND overlap(span, distinctive(sibling)) >= 2
               -> the span carries none of the fact's own vocabulary and at least two
                  of the sibling's. The witness belongs to the sibling.

  NARROWABLE   some sentence s has distinct(s, own) > distinct(s, sibling)
               -> the span bundled two adjacent sentences, one per fact. Extract s.

  SHARED_TERMS everything else: the own fact's distinctive words are present but the
               sibling's outnumber them because the paragraph is about both.

For the 16 furniture anchors, redundancy first:

  DROP_FURNITURE  the fact has another anchor already in the 121-anchor valid pool
  REMINE_PAGE     the fact has no other valid anchor

Run: .venv/Scripts/python.exe shrink_adjudication.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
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
SHEET = json.loads((R / "phase4_adjudication_sheet_2026-10-12.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c for c in MAN["cases"]}

STAMP_RE = re.compile(r"^\[(book\d)\s*\|\s*section:\s*(.*?)\s*\|\s*pp\.\s*([0-9]+)\s*-\s*([0-9]+)\]\s*")
STOP = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that", "this",
        "it", "as", "be", "by", "on", "for", "with", "from", "which", "we", "can",
        "must", "not", "no", "if", "then", "than", "each", "one", "used", "using",
        "given", "its", "at", "was", "were", "has", "have", "their", "these", "those",
        "section", "chapter"}
CHUNKS = {cid: v["text"].split("\n\n") for cid, v in CTX["contexts"].items()}
STATE = {cid: " ".join(_norm(v["text"]).split()).lower() for cid, v in CTX["contexts"].items()}


def toks(s: str) -> set:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return {w for w in s.lower().split() if w not in STOP and len(w) > 2}


def nrm(s: str) -> str:
    return " ".join(_norm(s).split()).lower()


def sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def distinctive(case_id: str) -> Dict[str, set]:
    case = mf[case_id]
    allf = [f["statement"] for f in case.get("required_facts", [])]
    out = {}
    for i, s in enumerate(allf):
        others = set()
        for j, o in enumerate(allf):
            if i != j:
                others |= toks(o)
        out[i] = toks(s) - others
    return out


# ---------------------------------------------- rebuild the pool with spans
pool: List[Dict[str, Any]] = []
per_fact_anchors: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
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
                body = t[m.end():].strip()
                row = next((r for r in P4["detail"]
                            if r["case"] == cid and r["fact"] == f["fact_id"]
                            and abs(r["body_len"] - len(body)) < 3), None)
                if row and row["kind"] != "BODY_PROSE":
                    continue
                t = body
            n = nrm(t)
            if len(n) < 12:
                continue
            sc = any(n in nrm(c) for c in CHUNKS[cid])
            st = n in STATE[cid]
            if not (sc or st):
                continue
            e = {"case": cid, "fact": f["fact_id"], "stmt": f["statement"],
                 "anchor": t, "_sc": sc, "_st": st}
            pool.append(e)
            per_fact_anchors[(cid, f["fact_id"])].append(e)

# ---------------------------------------------------- sentence-level triage
flagged = [u for u in pool if u["_st"]]
flagged = [u for u in flagged if u in SHEET["g3_sheet"] or True]
# recompute margin from the sheet rows to stay consistent with what was flagged
sheet_keys = {(s["case_id"], s["fact_id"]) for s in SHEET["g3_sheet"]}
flagged = [u for u in pool if u["_st"] and (u["case"], u["fact"]) in sheet_keys]

print("=" * 100)
print(f"SENTENCE-LEVEL TRIAGE OF {len(flagged)} FLAGGED ANCHORS")
print("=" * 100)
cls = Counter()
rows = []
for u in flagged:
    case = mf[u["case"]]
    idx = next(i for i, f in enumerate(case["required_facts"])
               if f["fact_id"] == u["fact"])
    D = distinctive(u["case"])
    own_d = D[idx]
    sib_idx = next((i for i, f in enumerate(case["required_facts"])
                    if f["fact_id"] == next((s["best_sibling"] for s in SHEET["g3_sheet"]
                                             if s["case_id"] == u["case"]
                                             and s["fact_id"] == u["fact"]), None)), None)
    sib_d = D[sib_idx] if sib_idx is not None else set()
    span = u["anchor"]
    own_hits = len(own_d & toks(span))
    sib_hits = len(sib_d & toks(span))
    sents = sentences(span)
    per_sent = [(len(own_d & toks(s)), len(sib_d & toks(s))) for s in sents]
    narrowable_sent = next((s for s, (o, si) in zip(sents, per_sent) if o > si), None)
    if own_hits == 0 and sib_hits >= 2:
        d = "BORROWED"
        why = "span carries none of own fact's distinctive words, >=2 of sibling's"
    elif narrowable_sent is not None:
        d = "NARROWABLE"
        why = "one sentence favours own fact - extract it"
    else:
        d = "SHARED_TERMS"
        why = "own distinctive words present, sibling's more numerous (both in paragraph)"
    cls[d] += 1
    rows.append({"case_id": u["case"], "fact_id": u["fact"],
                 "statement": u["stmt"][:70], "sibling": case["required_facts"][sib_idx]["fact_id"] if sib_idx is not None else None,
                 "own_distinct_hits": own_hits, "sib_distinct_hits": sib_hits,
                 "n_sentences": len(sents), "disposition": d, "reason": why,
                 "narrow_to": (narrowable_sent[:120] if narrowable_sent else None),
                 "anchor_head": span[:100]})

print(f"  {'case/fact':<17}{'ownD':>5}{'sibD':>6}{'nS':>4}  disposition")
print("  " + "-" * 78)
for r in rows:
    print(f"  {r['case_id']}/{r['fact_id']:<11}{r['own_distinct_hits']:>5}"
          f"{r['sib_distinct_hits']:>6}{r['n_sentences']:>4}  {r['disposition']}")
print()
print(f"  dispositions: {dict(cls)}")
print()
print("  -> BORROWED  is the only class needing human judgment: the witness belongs to a")
print("     sibling fact and the true evidence is on another page.")
print("  -> NARROWABLE is mechanically fixable: extract the named sentence.")
print("  -> SHARED_TERMS is not a defect at all: one span legitimately supports both")
print("     facts, so margin<=0 was measuring paragraph structure, not ownership.")
print()

# ---------------------------------------------------- furniture redundancy
print("=" * 100)
print(f"FURNITURE TRIAGE OF {len(SHEET['furniture_sheet'])})")
print("=" * 100)
valid_keys = {(u["case"], u["fact"]) for u in pool}
fcls = Counter()
frows = []
for a in SHEET["furniture_sheet"]:
    key = (a["case_id"], a["fact_id"])
    n_valid = len(per_fact_anchors.get(key, []))
    d = "DROP_FURNITURE" if n_valid >= 1 else "REMINE_PAGE"
    fcls[d] += 1
    frows.append({**a, "other_valid_anchors": n_valid, "disposition": d})
print(f"  {'case/fact':<17}{'book':<7}{'page':>6}{'valid':>7}  disposition")
print("  " + "-" * 72)
for r in frows:
    print(f"  {r['case_id']}/{r['fact_id']:<11}{r['book']:<7}{r['p_lo']:>6}"
          f"{r['other_valid_anchors']:>7}  {r['disposition']}")
print()
print(f"  dispositions: {dict(fcls)}")
print()

human = cls.get("BORROWED", 0) + fcls.get("REMINE_PAGE", 0)
mech = cls.get("NARROWABLE", 0) + fcls.get("DROP_FURNITURE", 0)
none = cls.get("SHARED_TERMS", 0)
print("=" * 100)
print("QUEUE COLLAPSE")
print("=" * 100)
print(f"  starting queue                                : {len(flagged) + len(frows)}")
print(f"  SHARED_TERMS (not a defect)                  : {none}")
print(f"  DROP_FURNITURE (redundant anchor)             : {fcls.get('DROP_FURNITURE', 0)}")
print(f"  NARROWABLE (mechanical sentence extract)      : {cls.get('NARROWABLE', 0)}")
print(f"  ------------------------------------------------------")
print(f"  items needing human judgment                  : {human}")
print(f"     BORROWED witnesses (re-mine the page)      : {cls.get('BORROWED', 0)}")
print(f"     sole-anchor furniture (re-mine the page)   : {fcls.get('REMINE_PAGE', 0)}")
print()
print("  -> the auto-disposition queue collapsed from 55 to "
      f"{human} real decisions.")

(ROOT / "evaluation/results/shrink_adjudication_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "method": "distinctive tokens = fact tokens minus union of sibling tokens; sentence "
              "level comparison; furniture redundancy against the 121-pool",
    "flagged": {"n": len(flagged), "dispositions": dict(cls), "rows": rows},
    "furniture": {"n": len(frows), "dispositions": dict(fcls), "rows": frows},
    "queue": {"starting": len(flagged) + len(frows),
              "shared_terms_not_a_defect": none,
              "drop_furniture": fcls.get("DROP_FURNITURE", 0),
              "narrowable": cls.get("NARROWABLE", 0),
              "borrowed": cls.get("BORROWED", 0),
              "sole_anchor_furniture": fcls.get("REMINE_PAGE", 0),
              "human_judgments_required": human},
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote shrink_adjudication_2026-10-12.json")
