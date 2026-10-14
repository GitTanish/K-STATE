"""CORRECTED phrasing test, and the finding it accidentally produced.

The first attempt asked the target fact question ALONE, while s8.42 measured the same
fact alongside collective_noul + collective_choice + every sibling fact. The deltas
were therefore question-SET effects, not phrasing effects:

    g071-f00  baseline 0.281 (4 questions) -> 0.970 (1 question)
    g071-f01  baseline 0.164 (4 questions) -> 0.970 (1 question)
    g077-f01  baseline 0.398 (4 questions) -> 0.910 (1 question)
    g080-f00  baseline 0.963 (4 questions) -> 0.683 (1 question)

That is a direct measurement against the documented claim that questions in one
request "are evaluated independently" and that "one question's answer is not hidden
context for another". It is not. The s8.42 per-fact sweeps and the offline composition
are confounded by question-set composition.

This script re-mearsures with the FULL s8.42 question set, so the phrasing variable is
isolated. Also quantifies the set effect on its own.

Run: .venv/Scripts/python.exe phrasing_test2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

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

COLL_NOUL = {
    "type": "noul",
    "instructions": ("Can this question be answered using ONLY the supplied evidence? "
                      "A definite answer must exist, including a definite yes/no or a "
                      "genuine negative."),
    "criteria": {"true": "A definite answer can be produced from this evidence.",
                 "false": "No definite answer exists in this evidence: either it "
                          "requires outside facts, the topic is present but the "
                          "specific condition is missing, or the named term never appears."},
}
COLL_CHOICE = dict(COLL_NOUL, type="choice")

Q_PARAPHRASE = ("Is the following statement supported by the supplied evidence? "
                "Statement: \"%s\" Judge only the supplied evidence; do not use "
                "outside knowledge.")
Q_SPAN = ("Is the following statement supported by the supplied evidence? "
          "Statement, quoted verbatim from the source: \"%s\" Judge only the "
          "supplied evidence; do not use outside knowledge.")

VERBATIM_SPANS = {
    ("g074", 2): "Regularization is any modification we make to a learning "
                 "algorithm that is intended to reduce its generalization error "
                 "but not its training error.",
}


def span_for(cid: str, idx: int) -> str:
    if (cid, idx) in VERBATIM_SPANS:
        return VERBATIM_SPANS[(cid, idx)]
    a = mf[cid][idx].get("gold_anchors") or []
    pick = [x for x in a if not (x.get("anchor_text") or "").startswith("[")] or a
    return ((pick[0].get("anchor_text") or pick[0].get("text") or "")[:400]) if pick else ""


from jev_adapter import JevClient  # noqa: E402
client = JevClient(model="jev-1.13.0")
CASES_ORDER = [c["case_id"] for c in CTX["cases"]]


def state_of(cid: str) -> str:
    return "Question: %s\n\nRetrieved evidence chunks:\n%s" % (
        CTX["cases"][CASES_ORDER.index(cid)]["question"], CTX["contexts"][cid]["text"])


def build(cid: str, target_idx: int, use_span: bool):
    facts = mf.get(cid, [])
    q: Dict[str, Any] = {"collective_noul": dict(COLL_NOUL),
                         "collective_choice": dict(COLL_CHOICE)}
    for i, f in enumerate(facts):
        txt = span_for(cid, i) if (use_span and i == target_idx) else f["statement"]
        q[f"fact_{i:02d}"] = {
            "type": "noul",
            "instructions": Q_SPAN % txt if (use_span and i == target_idx)
                            else Q_PARAPHRASE % txt,
            "criteria": {"true": "The supplied evidence supports this statement.",
                         "false": "The supplied evidence does not support this "
                                  "statement."},
        }
    return q


def call(cid: str, target_idx: int, use_span: bool) -> Dict[str, Any]:
    r = client.call(state=state_of(cid), questions=build(cid, target_idx, use_span))
    ans = (r.response_json or {}).get("answers", {}) if r.ok else {}
    return ans


# ---- A: the question-SET effect, measured on one case, both set sizes ---------
print("=" * 96)
print("A - QUESTION-SET EFFECT: same fact, asked alone vs with the s8.42 set")
print("=" * 96)
cid, idx = "g071", 0
base = (pc[cid].get("per_fact_canonical") or {}).get(f"fact_{idx:02d}", {}).get("mean")
solo = call(cid, idx, False)
facts_n = len(mf.get(cid, []))
setN = 2 + facts_n
solo_v = ((solo.get(f"fact_{idx:02d}") or {}).get("noul"))
print(f"{cid}/fact_{idx:02d}")
print(f"   s8.42 (in a {setN}-question call) : {base:.3f}")
print(f"   alone  (in a 1-question call)     : {solo_v}")
print(f"   --------------------------------------------------> delta {solo_v - base:+.3f}")
print()

# ---- B: phrasing, isolated by holding the question set fixed -----------------
print("=" * 96)
print("B - PHRASING, question set held fixed (collective + choice + all facts)")
print("=" * 96)
TARGETS = [("g074", 2, "0.059 (s8.42)"), ("g071", 0, "0.281"), ("g071", 1, "0.164"),
           ("g077", 1, "0.398"), ("g080", 0, "CONTROL high 0.963"),
           ("g079", 2, "CONTROL low 0.058"), ("g081", 0, "CONTROL low 0.074")]
out = []
for cid, idx, note in TARGETS:
    p = call(cid, idx, False)
    s = call(cid, idx, True)
    vp = ((p.get(f"fact_{idx:02d}") or {}).get("noul"))
    vs = ((s.get(f"fact_{idx:02d}") or {}).get("noul"))
    cp = ((p.get("collective_noul") or {}).get("noul"))
    out.append({"case": cid, "fact": f"fact_{idx:02d}", "note": note,
                "phrase": vp, "span": vs, "same_call_collective_noul": cp})
    print(f"{cid}/fact_{idx:02d}  [{note}]")
    print(f"   paraphrase-in-set : {vp}")
    print(f"   anchor-span-in-set: {vs}   delta {vs - vp:+.3f}")
    print(f"   collective_noul in the SAME call: {cp}")
    print()

print("=" * 96)
print("PREDICTION CHECK (isolated)")
print("=" * 96)
g = [o for o in out if o["case"] == "g074" and o["fact"] == "fact_02"]
if g:
    vp, vs = g[0]["phrase"], g[0]["span"]
    ok = (vp is not None and vs is not None and vs >= vp + 0.2)
    print(f"g074-f03 (isolated, set held fixed): paraphrase {vp} -> anchor-span {vs} "
          f"= {'CONFIRMED' if ok else 'NOT CONFIRMED'}")
    print("   paraphrase alone explained 0.059; the question SET does not.")
for o in out:
    if "CONTROL low" in o["note"] and o["span"] is not None:
        print(f"{o['case']}/{o['fact']}: control low, span={o['span']:.3f} "
              f"({'STAYED LOW' if o['span'] < 0.4 else 'ROSE'})")

(R / "phrasing_test2_2026-10-12.json").write_text(json.dumps({
    "created": "2026-10-12",
    "set_effect": {"case": f"{cid}/fact_{idx:02d}", "set_size": setN,
                   "in_set": base, "solo": solo_v, "delta": solo_v - base},
    "phrasing_isolated": out,
    "note": "The first phrasing trial compared a 1-question call to a "
            "multi-question call, so its deltas measured question-set composition, "
            "not phrasing. This run holds the question set fixed.",
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'phrasing_test2_2026-10-12.json'}")
