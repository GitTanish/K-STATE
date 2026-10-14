"""Pin the two ambiguities in s8.42, and build the full per-fact 2x2 for the
offline assembly.

PIN 1  which cases carry the collective-noul tau=0.20 FNs, and which cases carry
       each form's FNs/FPs.
PIN 2  the offline assembly: for every case and every required fact, join
         (a) deterministic anchor presence in the FROZEN gate context, and
         (b) the per-fact noul from s8.42,
       then search compositions (AND/OR over the two conditions) x every tau.

Zero API calls: the presence check is deterministic, the nouls are already
recorded.

Run: .venv/Scripts/python.exe assembly_offline.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("", "fi"), ("", "fl"), ("", "ff"), ("", "ffi"), ("", "ffl")):
        s = s.replace(a, b)
    return " ".join(s.split()).lower()


def kind(t: str) -> str:
    t = (t or "").strip()
    if not t:
        return "EMPTY"
    if t.startswith("["):
        return "HEADER-MARKER"
    if len(t) < 25:
        return "VERY-SHORT"
    return "RELIABLE"


# ---------------------------------------------------------------- gate context
def gate_sides() -> Dict[str, Dict[str, Any]]:
    """Re-derive the gate context chunk ids+pages (deterministic, verified by sha)."""
    import graph as G  # noqa: E402
    from retrieval import get_doc_hash  # noqa: E402

    vs = G.vector_store
    hash_to_id = {}
    for i, d in enumerate(G.all_chunks):
        did = vs.index_to_docstore_id.get(i)
        if did is not None:
            hash_to_id[get_doc_hash(d)] = did
    q = {c["case_id"]: c["question"] for c in CTX["cases"]}
    out = {}
    warns = []
    for cid in {c["case_id"] for c in CTX["cases"]}:
        docs = G.hybrid_retriever.hybrid_search(q[cid], k=12)[:12]
        text = "\n\n".join(d.page_content for d in docs)
        sha = __import__("hashlib").sha256(text.encode()).hexdigest()
        if sha != CTX["contexts"][cid]["sha256"]:
            warns.append(cid)
        spans = []
        for d in docs:
            m = d.metadata or {}
            p1 = int(m.get("page", 0) or 0)
            p2 = int(m.get("page_end", p1) or p1)
            if p2 < p1:
                p1, p2 = p2, p1
            spans.append((p1, p2))
        out[cid] = {
            "text": norm(text),
            "ids": [hash_to_id.get(get_doc_hash(d), "") for d in docs],
            "spans": spans,
        }
    return out, warns


# ------------------------------------------------------------------ PIN 1
print("=" * 92)
print("PIN 1 - which cases carry which errors, per gate form")
print("=" * 92)

choice_fn, choice_fp, choice_tp, choice_tn = [], [], [], []
for cid, e in pc.items():
    ch = e.get("choice_canonical", {})
    if not ch.get("n"):
        continue
    pred = ch["true"] > ch["n"] / 2
    truth = e["truth"] == "ANSWERABLE"
    (choice_tp if (pred and truth) else choice_fp if pred else
     choice_fn if truth else choice_tn).append(cid)
print(f"CHOICE form   : FN {len(choice_fn)} {sorted(choice_fn)}")
print(f"              : FP {len(choice_fp)} {sorted(choice_fp)}")
print()

# collective-noul gate at tau=0.20 (mean over canonical reps)
coll_fn, coll_fp = [], []
for cid, e in pc.items():
    m = (e.get("collective_canonical") or {}).get("mean")
    if m is None:
        continue
    pred = m >= 0.20
    truth = e["truth"] == "ANSWERABLE"
    (coll_fn if (not pred and truth) else coll_fp if (pred and not truth) else None or
     (coll_fp if pred and not truth else None))
    if pred and not truth:
        coll_fp.append(cid)
    elif not pred and truth:
        coll_fn.append(cid)
print(f"COLLECTIVE noul tau=0.20 : FN {len(coll_fn)} {sorted(coll_fn)}")
print(f"                         : FP {len(coll_fp)} {sorted(coll_fp)}")
print()

ref = json.loads((R / "presence_class_refined_2026-10-12.json").read_text(encoding="utf-8"))


def cls_of(cid: str) -> str:
    g = ref.get(cid, {}).get("gate", {})
    return g.get("class_reliable_only") or ("PAGE-" + (g.get("page_class") or "?").replace("PAGE-", ""))


print("which form does each FN belong to, and its s8.41 anchor class:")
print(f"{'case':<7}{'s8.41 class':<16}{'choice FN':<12}{'coll-noul FN':<14}")
print("-" * 92)
allfn = sorted(set(choice_fn) | set(coll_fn))
for cid in allfn:
    print(f"{cid:<7}{cls_of(cid):<16}"
          f"{('FN' if cid in choice_fn else '-'):<12}"
          f"{('FN' if cid in coll_fn else '-'):<14}")
print()
print(f"choice-only FNs (refused by choice, answered by its own noul at tau=0.20): "
      f"{sorted(set(choice_fn) - set(coll_fn))}")
print(f"common FNs (both forms refuse): {sorted(set(choice_fn) & set(coll_fn))}")
print()
only_choice = sorted(set(choice_fn) - set(coll_fn))
print(f">> noul dominates choice: {len(only_choice)} cases the Choice refuses that its own")
print(f"   noul at tau=0.20 answers. Choice FN {len(choice_fn)}, noul FN {len(coll_fn)}.")
print()

# ------------------------------------------------------------- presence table
print("building deterministic presence for ALL 56 cases (free, no calls)...")
sides, warns = gate_sides()
print(f"  contexts replayed: {len(sides)}  sha mismatches: {len(warns)} {warns}")


def fact_present(cid: str, fact: Dict[str, Any]) -> Tuple[Optional[bool], str]:
    anchors = fact.get("gold_anchors") or []
    rel = [a for a in anchors if kind(a.get("anchor_text") or a.get("text") or "") == "RELIABLE"]
    use = rel if rel else anchors
    if not use:
        return None, "NO-ANCHOR"
    for a in use:
        t = norm(a.get("anchor_text") or a.get("text") or "")
        if t and t in sides[cid]["text"]:
            return True, "VERBATIM"
    # not verbatim; fall back to page co-presence (robust to boundary/format)
    for a in use:
        try:
            pg = int(a.get("page"))
        except (TypeError, ValueError):
            continue
        if any(x <= pg <= y for x, y in sides[cid]["spans"]):
            return False, "REACHED-NOT-VERBATIM"
    return False, "RANKED-OUT"


def fact_key_map(cid: str) -> Dict[str, str]:
    """Positional question key -> manifest fact_id.

    jev_gate_step2 builds fact questions as f"fact_{i:02d}" over the manifest's
    required_facts in order, so the join key is the position, NOT the manifest's
    fact_id. Mismatching these yields an empty join and a composition result
    computed from zero rows.
    """
    return {f"fact_{i:02d}": f["fact_id"] for i, f in enumerate(mf.get(cid, []))}


presence: Dict[str, Dict[str, Any]] = {}
for cid in pc:
    facts = mf.get(cid, [])
    entry = {}
    for i, f in enumerate(facts):
        pres, how = fact_present(cid, f)
        entry[f"fact_{i:02d}"] = {"manifest_fact_id": f["fact_id"], "present": pres,
                                  "how": how, "statement": f["statement"][:60]}
    presence[cid] = {"facts": entry, "n_facts": len(facts)}

# ------------------------------------------------------------- 2x2 and sweep
print()
print("=" * 92)
print("PER-FACT 2x2 (anchor-present x noul>=tau) over all 56 cases")
print("=" * 92)
TAU_GRID = [i / 20 for i in range(21)]


def per_fact_rows(tau: float) -> List[Tuple[str, str, bool, Optional[bool]]]:
    out = []
    for cid, pv in presence.items():
        e = pc[cid]
        for fid, fv in pv["facts"].items():
            stat = (e.get("per_fact_canonical") or {}).get(fid)
            if not stat or fv["present"] is None:
                continue
            out.append((cid, fid, stat["mean"] >= tau, fv["present"]))
    return out


print("cell counts (anchor-present rows x noul>=tau cols), pooled over all facts:")
print(f"{'tau':>6}{'PRESENT&hi':>13}{'PRESENT&lo':>13}{'ABSENT&hi':>12}{'ABSENT&lo':>12}")
for tau in (0.1, 0.2, 0.3, 0.5, 0.7):
    rows = per_fact_rows(tau)
    hi_p = sum(1 for _, _, h, p in rows if p and h)
    lo_p = sum(1 for _, _, h, p in rows if p and not h)
    hi_a = sum(1 for _, _, h, p in rows if not p and h)
    lo_a = sum(1 for _, _, h, p in rows if not p and not h)
    print(f"{tau:>6}{hi_p:>13}{lo_p:>13}{hi_a:>12}{lo_a:>12}")
print()
print("the two interesting disagreement cells:")
for tau in (0.2, 0.3, 0.5):
    rows = per_fact_rows(tau)
    vh = sorted({c for c, _, h, p in rows if p and not h})
    ah = sorted({c for c, _, h, p in rows if not p and h})
    print(f"  tau={tau}: verbatim-present-but-low-noul = {vh}")
    print(f"          absent-but-high-noul           = {ah}")
print()

# --------------------------------------------------- composition search
print("=" * 92)
print("COMPOSITION SEARCH (free arithmetic): A3/A4 for each rule x tau")
print("=" * 92)


def eval_rule(rule: str, tau: float, tau_c: Optional[float]) -> Dict[str, Any]:
    fa = ta = a_tot = u_tot = 0
    skip = 0
    for cid, pv in presence.items():
        e = pc[cid]
        truth = e["truth"] == "ANSWERABLE"
        facts = pv["facts"]
        coll = (e.get("collective_canonical") or {}).get("mean")
        if not facts or coll is None:
            skip += 1
            continue
        pres = all(f["present"] for f in facts.values())
        noul_ok = True
        for fid, fv in facts.items():
            st = (e.get("per_fact_canonical") or {}).get(fid)
            if not st:
                noul_ok = None
                break
            if st["mean"] < tau:
                noul_ok = False
        if noul_ok is None:
            skip += 1
            continue
        coll_ok = coll >= tau_c
        if rule == "AND_noul_presence":
            pred = noul_ok and pres
        elif rule == "OR_noul_presence":
            pred = noul_ok or pres
        elif rule == "AND_all3":
            pred = noul_ok and pres and coll_ok
        elif rule == "noul_only":
            pred = noul_ok
        elif rule == "AND_noul_coll":
            pred = noul_ok and coll_ok
        else:
            raise SystemExit(rule)
        if truth:
            a_tot += 1
            if not pred:
                fa += 1
        else:
            u_tot += 1
            if pred:
                ta += 1
    return {"A3": fa, "A3_base": a_tot, "A3_rate": round(fa / a_tot, 4) if a_tot else None,
            "A4": ta, "A4_base": u_tot, "A4_rate": round(ta / u_tot, 4) if u_tot else None,
            "skipped": skip}


for rule in ("noul_only", "AND_noul_presence", "OR_noul_presence",
             "AND_noul_coll", "AND_all3"):
    print(f"--- {rule}")
    best = None
    for tau in TAU_GRID:
        r = eval_rule(rule, tau, 0.20)
        if r["A3_base"] == 0:
            continue
        ok = (r["A3_rate"] or 0) <= 0.10 and (r["A4_rate"] or 0) <= 0.15
        if ok and best is None:
            best = (tau, r)
        if tau in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            print(f"    tau={tau:<5} A3 {r['A3']}/{r['A3_base']}={r['A3_rate']:.0%}  "
                  f"A4 {r['A4']}/{r['A4_base']}={r['A4_rate']:.0%}  "
                  f"{'PASS' if ok else ''}")
    print(f"    first passing tau: {best[0] if best else 'NONE'}")
    print()

# ------------------------------------------------- predicted save: g072/g073
print("=" * 92)
print("PREDICTED SAVE (registered before computing): conjunctive composition")
print("refuses g072/g073 because the per-fact leg refuses while collective answers 9/9")
print("=" * 92)
for cid in ("g072", "g073"):
    pv = presence[cid]
    e = pc[cid]
    coll = (e.get("collective_canonical") or {}).get("mean")
    ch = e.get("choice_canonical", {})
    lo = [ (fid, fv) for fid, fv in pv["facts"].items()
           if (e.get("per_fact_canonical") or {}).get(fid, {}).get("mean", 1) < 0.3 ]
    print(f"{cid}: collective noul={coll} choice={ch.get('true')}T/{ch.get('false')}F")
    for fid, fv in lo:
        st = e["per_fact_canonical"][fid]
        print(f"    {fid}: noul={st['mean']:.3f} present={fv['present']} ({fv['how']})")
        print(f"      statement: {mf[cid][0]['statement'][:0] or [f['statement'] for f in mf[cid] if f['fact_id']==fid][0][:110]}")
    pn = all(f["present"] for f in pv["facts"].values())
    nn = all((e.get("per_fact_canonical") or {}).get(fid, {}).get("mean", 1) >= 0.3
             for fid in pv["facts"])
    print(f"    -> AND rule predicts {'REFUSE' if not (pn and nn) else 'ANSWER'}  "
          f"(presence_all={pn}, nouls_ok={nn})")
