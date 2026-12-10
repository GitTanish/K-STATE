"""Correct s8.43 and run the phrase-anchored per-fact question.

CORRECTION 1  s8.43 said "six of thirteen negative facts read noul >= 0.66".
              The per-fact base is 13 readings across 6 fact-bearing negative cases;
              the count >= 0.66 is SEVEN. The base was right, the count was wrong.

CORRECTION 2  s8.43 predicted "any conjunctive composition refuses g072/g073".
              True for AND_noul_presence (both have presence_all=False), FALSE for
              AND_noul_coll, which refuses g062, g074, g076, g083 instead. g072 and
              g073 are ANSWERED by that rule. And g074's refusal is a PHRASING
              refusal (min-fact noul 0.059), not an input-alignment one - so "every
              remaining false abstain is correct-given-context" does NOT hold.

PART A  extend the s8.41 presence class to all 43 answerable cases so the
        class-conditional A3 is real rather than one bucket.
PART B  the phrasing test: re-ask the per-fact question carrying the verbatim anchor
        span instead of the authored paraphrase. Pre-registered prediction:
        g074-f03 jumps from 0.059 to high. Controls: an already-high fact stays high,
        a genuinely-low negative fact stays low.

Run: .venv/Scripts/python.exe phrasing_test.py
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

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
TAU, TAU_C = 0.1, 0.20

from source_search import load, _norm  # noqa: E402
BOOKS = load()
BOOKS_NORM = {k: " ".join(_norm("\n".join(v["pages"])).split()) for k, v in BOOKS.items()}


def norm(s: str) -> str:
    return " ".join(_norm(s).split()).lower()


# ------------------------------------------------------------------ PART A
def gate_sides():
    import graph as G  # noqa: E402
    from retrieval import get_doc_hash  # noqa: E402
    import hashlib

    vs = G.vector_store
    hash_to_id = {}
    for i, d in enumerate(G.all_chunks):
        did = vs.index_to_docstore_id.get(i)
        if did is not None:
            hash_to_id[get_doc_hash(d)] = did
    q = {c["case_id"]: c["question"] for c in CTX["cases"]}
    out = {}
    for cid in pc:
        docs = G.hybrid_retriever.hybrid_search(q[cid], k=12)[:12]
        text = "\n\n".join(d.page_content for d in docs)
        if hashlib.sha256(text.encode()).hexdigest() != CTX["contexts"][cid]["sha256"]:
            raise SystemExit(f"context drift for {cid}")
        spans = []
        for d in docs:
            m = d.metadata or {}
            p1, p2 = int(m.get("page", 0) or 0), int(m.get("page_end", 0) or 0)
            if p2 < p1:
                p1, p2 = p2, p1
            spans.append((p1, p2))
        out[cid] = {"text": norm(text), "spans": spans,
                    "ids": [hash_to_id.get(get_doc_hash(d), "") for d in docs]}
    return out


def kind(t: str) -> str:
    t = (t or "").strip()
    if not t:
        return "EMPTY"
    if t.startswith("["):
        return "HEADER-MARKER"
    if len(t) < 25:
        return "VERY-SHORT"
    return "RELIABLE"


def fact_class(cid: str, fact: Dict[str, Any], side: Dict[str, Any]) -> str:
    anchors = fact.get("gold_anchors") or []
    rel = [a for a in anchors if kind(a.get("anchor_text") or a.get("text") or "") == "RELIABLE"]
    use = rel if rel else anchors
    if not use:
        return "NO-ANCHOR"
    for a in use:
        t = norm(a.get("anchor_text") or a.get("text") or "")
        if t and t in side["text"]:
            return "VERBATIM"
    for a in use:
        try:
            pg = int(a.get("page"))
        except (TypeError, ValueError):
            continue
        if any(x <= pg <= y for x, y in side["spans"]):
            return "REACHED-NOT-VERBATIM"
    return "RANKED-OUT"


print("extending the s8.41 class to all 43 answerable cases (free)...")
sides = gate_sides()
cls: Dict[str, Dict[str, str]] = {}
for cid in pc:
    if pc[cid]["truth"] != "ANSWERABLE":
        continue
    cls[cid] = {f["fact_id"]: fact_class(cid, f, sides[cid]) for f in mf.get(cid, [])}

from collections import Counter
cnt = Counter(v for d in cls.values() for v in d.values())
print("  fact-level classes over 43 answerable cases:")
for k, n in cnt.most_common():
    print(f"     {k:<22} {n}")
print()

# class-conditional A3 under AND_noul_coll
print("=" * 92)
print("A3 CONDITIONAL ON CLASS (AND_noul_coll, tau=0.1, coll tau=0.20)")
print("=" * 92)
rows = []
for cid, e in pc.items():
    coll = (e.get("collective_canonical") or {}).get("mean")
    pf = e.get("per_fact_canonical") or {}
    vals = [v["mean"] for k, v in pf.items() if k.startswith("fact_")]
    if not vals or coll is None or not mf.get(cid):
        continue
    pred = min(vals) >= TAU and coll >= TAU_C
    if e["truth"] != "ANSWERABLE":
        continue
    kls = list(cls[cid].values())
    worst = ("VERBATIM" if "VERBATIM" in kls else
             "REACHED-NOT-VERBATIM" if "REACHED-NOT-VERBATIM" in kls else
             "RANKED-OUT")
    rows.append((cid, worst, pred))
agg: Dict[str, list] = {}
for cid, w, pred in rows:
    agg.setdefault(w, []).append((cid, pred))
print(f"{'class of the hardest fact':<24}{'n':>4}{'answered':>10}{'refused':>9}")
for w in ("VERBATIM", "REACHED-NOT-VERBATIM", "RANKED-OUT", "NO-ANCHOR"):
    if w not in agg:
        continue
    r = agg[w]
    na = sum(1 for _, p in r if p)
    print(f"{w:<24}{len(r):>4}{na:>10}{len(r) - na:>9}")
    for cid, p in r:
        if not p:
            print(f"        refused: {cid}  (class {w})")
print()
tot_ref = sum(1 for _, _, p in rows if not p)
print(f"TOTAL A3 = {tot_ref}/{len(rows)} = {tot_ref/len(rows):.1%}")
input_side = [cid for cid, w, p in rows if not p and w != "VERBATIM"]
phrasing = [cid for cid, w, p in rows if not p and w == "VERBATIM"]
print(f"  input-alignment refusals (correct-given-context): {sorted(input_side)}")
print(f"  phrasing/reader refusals on verbatim evidence     : {sorted(phrasing)}")
print()

# ------------------------------------------------------------------ PART B
TARGETS = [
    ("g074", 2, "predicted jump: 0.059 -> high"),
    ("g071", 0, "0.281"),
    ("g071", 1, "0.164"),
    ("g077", 1, "0.398"),
    ("g080", 0, "CONTROL already-high 0.963"),
    ("g079", 2, "CONTROL low 0.058 - must stay low"),
    ("g081", 0, "CONTROL low 0.074 - must stay low"),
]

VERBATIM_SPANS = {
    ("g074", 2): "Regularization is any modification we make to a learning "
                 "algorithm that is intended to reduce its generalization error "
                 "but not its training error.",
}


def anchor_span(cid: str, idx: int) -> str:
    if (cid, idx) in VERBATIM_SPANS:
        return VERBATIM_SPANS[(cid, idx)]
    anchors = mf[cid][idx].get("gold_anchors") or []
    rel = [a for a in anchors if kind(a.get("anchor_text") or "") == "RELIABLE"]
    use = rel if rel else anchors
    return (use[0].get("anchor_text") or use[0].get("text") or "")[:400] if use else ""


print("=" * 92)
print("PART B - phrasing test: per-fact question carrying the anchor span")
print("=" * 92)
from jev_adapter import JevClient  # noqa: E402
import threading

local = threading.local()
client = JevClient(model="jev-1.13.0")

Q_PARAPHRASE = ("Is the following statement supported by the supplied evidence? "
                "Statement: \"%s\" Judge only the supplied evidence; do not use "
                "outside knowledge.")
Q_SPAN = ("Is the following statement supported by the supplied evidence? "
          "Statement, quoted verbatim from the source: \"%s\" Judge only the "
          "supplied evidence; do not use outside knowledge.")

results = []
for cid, idx, note in TARGETS:
    facts = mf.get(cid, [])
    if idx >= len(facts):
        continue
    key = f"fact_{idx:02d}"
    base = (pc[cid].get("per_fact_canonical") or {}).get(key, {}).get("mean")
    span = anchor_span(cid, idx)
    if not span:
        continue
    state = "Question: %s\n\nRetrieved evidence chunks:\n%s" % (
        CTX["cases"][[c["case_id"] for c in CTX["cases"]].index(cid)]["question"],
        CTX["contexts"][cid]["text"])
    # run the SAME question in both phrasings, 3 reps each
    vals_p, vals_s = [], []
    for rep in range(3):
        for label, tmpl, sink in (("paraphrase", Q_PARAPHRASE, vals_p),
                                  ("anchor-span", Q_SPAN, vals_s)):
            q = {key: {"type": "noul", "instructions": tmpl % span,
                       "criteria": {
                           "true": "The supplied evidence supports this statement.",
                           "false": "The supplied evidence does not support this statement."}}}
            try:
                r = client.call(state=state, questions=q)
                v = ((r.response_json or {}).get("answers", {}).get(key, {}) or {}).get("noul")
                if v is not None:
                    sink.append(float(v))
            except Exception as exc:
                print(f"   ERROR {cid}/{key} {label}: {exc}")
    mp = sum(vals_p) / len(vals_p) if vals_p else None
    ms = sum(vals_s) / len(vals_s) if vals_s else None
    results.append((cid, key, base, mp, ms, note))
    print(f"{cid}/{key}  baseline={base if base is not None else -1:.3f}  "
          f"paraphrase-now={mp if mp is not None else -1:.3f}  "
          f"anchor-span={ms if ms is not None else -1:.3f}   [{note}]")
    print(f"    span: {span[:120]}")

print()
print("=" * 92)
print("PREDICTION CHECK")
print("=" * 92)
g = [r for r in results if r[0] == "g074" and r[1] == "fact_02"]
if g and g[0][3] is not None and g[0][4] is not None:
    cid, key, base, mp, ms, _ = g[0]
    verdict = "CONFIRMED" if ms >= mp + 0.2 else "NOT CONFIRMED"
    print(f"g074-f03: paraphrase {mp:.3f} -> anchor-span {ms:.3f}  ({verdict})")
    print(f"   predicted: jump from 0.059 to high; observed delta {ms - mp:+.3f}")
else:
    print("g074-f03 not measured")
lows = [r for r in results if "CONTROL low" in r[5]]
for cid, key, base, mp, ms, _ in lows:
    if mp is not None and ms is not None:
        print(f"{cid}/{key}: control low {base:.3f} -> anchor-span {ms:.3f} "
              f"({'STAYED LOW - good' if ms < 0.4 else 'ROSE - false accept risk'})")

(R / "phrasing_test_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "class_counts_answerable": dict(cnt),
    "class_conditional": {w: {"n": len(v), "refused": [c for c, p in v if not p]}
                          for w, v in agg.items()},
    "input_side_refusals": sorted(input_side),
    "phrasing_refusals": sorted(phrasing),
    "phrasing_trial": [{"case": c, "fact": k, "baseline": b, "paraphrase": p,
                        "anchor_span": s, "note": n}
                       for c, k, b, p, s, n in results],
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'phrasing_test_2026-10-12.json'}")
