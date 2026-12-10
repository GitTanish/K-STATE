"""Step 2 - cohort reconciliation, canonical context-presence partition, instrument
calibration, and the cost-ratio decision table.

Offline: zero API calls. Reads only frozen artifacts:
  evaluation/datasets/fact_manifest.json          canonical, 133 anchors
  evaluation/datasets/books_v2.json               post-projection (133)
  evaluation/datasets/books_v2.json.bak_projection pre-projection (137)
  evaluation/results/gate_repro_contexts.json     frozen k=12 contexts (56 cases)
  evaluation/results/jev_gate_step2_2026-10-12.calls.jsonl  (56 cases x 10 reps)
  evaluation/results/presence_class_check_2026-10-12.json   classifier validation input
  chunks.pkl                                      chunk corpus (A1 membership)

Every rate prints its denominator. Every derived label carries its predicate suffix
(_st = over the frozen context state-string; _corpus = over the corpus label).
Two label corners are reported side by side and never pooled:
  56_historical_r3  - as the 2026-10-12 runs were executed (g059 UNANSWERABLE)
  56_canonical      - current manifest (g059 ANSWERABLE)
The anchor set varies in exactly one place (the projection), everything else is held
fixed, and the classifier is validated against a known-good input before use.

Run: .venv/Scripts/python.exe evaluation/suite/reconcile_cohorts_and_calibration.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import pickle
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
D = ROOT / "evaluation/datasets"
R = ROOT / "evaluation/results"
OUT = R / "cohort_and_instrument_diag_2026-10-16.json"

MAN = D / "fact_manifest.json"
BV2 = D / "books_v2.json"
BV2_OLD = D / "books_v2.json.bak_projection"
CTX = R / "gate_repro_contexts.json"
LOG = R / "jev_gate_step2_2026-10-12.calls.jsonl"
PCC = R / "presence_class_check_2026-10-12.json"

SEED = 20261016
N_BOOT = 10000
CLASS_RANK = {"VERBATIM_st": 0, "REACHED_st": 1, "RANKED_OUT_st": 2}
CLASS_NAME = {0: "VERBATIM_st", 1: "REACHED_st", 2: "RANKED_OUT_st"}

# ------------------------------------------------------------------ normaliser
# presence_class_check_2026-10-12.json normalisation:
#   "NFKC; fold fi/fl/ff/ffi/ffl ligatures; collapse whitespace"
_LIG = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    for k, v in _LIG.items():
        s = s.replace(k, v)
    return re.sub(r"\s+", " ", s)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def as_dict(v: Any) -> Dict[str, Any]:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            got = ast.literal_eval(v)
            return got if isinstance(got, dict) else {}
        except Exception:
            return {}
    return {}


# ------------------------------------------------------------------ load
man = json.loads(MAN.read_text(encoding="utf-8"))
bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
bv2_old = json.loads(BV2_OLD.read_text(encoding="utf-8-sig"))
ctx_doc = json.loads(CTX.read_text(encoding="utf-8-sig"))
contexts: Dict[str, Dict[str, Any]] = ctx_doc["contexts"]
log = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
pcc = json.loads(PCC.read_text(encoding="utf-8-sig"))
chunks = None  # not needed: the faithful classifier re-retrieves chunk ids itself

# ------------------------------------------------------------------ frozen sides
# build_contexts() never persisted chunk ids, so the context-presence layer cannot
# be recomputed from the frozen artifact alone. presence_class_check.py solved this
# by re-retrieving and asserting the stitched text is byte-identical to the frozen
# sha. Reproduced here: A1 = anchor.chunk_id in the re-retrieved chunk list, A2 =
# anchor.page inside a re-retrieved chunk's page span, B = normalised lowercased
# anchor_text in the stitched text. Class precedence VERBATIM > BOUNDARY-SPLIT >
# REACHED > RANKED-OUT, and the CASE class is the BEST fact class
# (presence_class_check.py:178) - a case is VERBATIM if any required fact is.
sys.path.insert(0, str(ROOT))
import graph as G  # noqa: E402
from retrieval import get_doc_hash  # noqa: E402

_vs = G.vector_store
_ds = _vs.docstore
_hash_to_id: Dict[str, str] = {}
for _i, _d in enumerate(G.all_chunks):
    _did = _vs.index_to_docstore_id.get(_i)
    if _did is not None:
        _hash_to_id[get_doc_hash(_d)] = _did

_gate_q = {c["case_id"]: c["question"] for c in ctx_doc["cases"]}
sides: Dict[str, Dict[str, Any]] = {}
for _cid in contexts:
    if _cid not in _gate_q:
        continue
    _docs = G.hybrid_retriever.hybrid_search(_gate_q[_cid], k=12)[:12]
    _ids = [_hash_to_id.get(get_doc_hash(d), "") for d in _docs]
    _text = "\n\n".join(d.page_content for d in _docs)
    _sha = hashlib.sha256(_text.encode("utf-8")).hexdigest()
    assert _sha == contexts[_cid]["sha256"], f"replay mismatch {_cid}"
    _spans = []
    for _d in _docs:
        _m = _d.metadata or {}
        _p1 = int(_m.get("page", 0) or 0)
        _p2 = int(_m.get("page_end", _p1) or _p1)
        if _p2 < _p1:
            _p1, _p2 = _p2, _p1
        _spans.append((_p1, _p2))
    sides[_cid] = {"text": _text, "chunk_ids": _ids, "page_spans": _spans}
print(f"\nfrozen-side replay: {len(sides)}/{len(contexts)} frozen contexts reproduced "
      f"byte-identical by re-retrieval (no model calls)")

man_cases = {c["case_id"]: c for c in man["cases"]}
bv2_cases = {q["id"]: q for q in bv2["questions"]}
bv2_old_cases = {q["id"]: q for q in bv2_old["questions"]}
log_case_ids = sorted({r["case_id"] for r in log})

report: Dict[str, Any] = {
    "created": "2026-10-16",
    "purpose": "Step 2 - cohorts, canonical context-presence partition, instrument "
               "calibration and cost table, on frozen 2026-10-12 artifacts",
    "inputs": {
        "fact_manifest.json": sha256_file(MAN),
        "books_v2.json": sha256_file(BV2),
        "books_v2.json.bak_projection": sha256_file(BV2_OLD),
        "gate_repro_contexts.json": sha256_file(CTX),
        "jev_gate_step2_2026-10-12.calls.jsonl": sha256_file(LOG),
        "presence_class_check_2026-10-12.json": sha256_file(PCC),
    },
    "frozen_context_experiment": True,
    "limitation": "Contexts are the frozen 2026-10-12 k=12 retrieval outputs, reused "
                  "rather than regenerated through the live graph. This is an "
                  "engineering integration measurement, not certification; independent "
                  "human context-level annotation and held-out confirmatory "
                  "certification remain unvalidated.",
}

print("=" * 78)
print("STEP 2 - COHORT RECONCILIATION AND INSTRUMENT DIAGNOSTICS")
print("=" * 78)

# ---------------------------------------------------------------- 0. assertions
n_facts = sum(len(c.get("required_facts") or []) for c in man["cases"])
n_ans_facts = man["answerable_fact_count"]
n_unans_facts = man["unanswerable_fact_count"]
assert n_facts == 124, n_facts
assert n_ans_facts + n_unans_facts == n_facts, (n_ans_facts, n_unans_facts)
adj = sum(1 for c in man["cases"] for f in c.get("required_facts") or []
          if f.get("adjudication_status") == "adjudicated")
assert adj == 124, adj
anchors_new = sum(len(g.get("anchors") or []) for q in bv2["questions"]
                  for g in (q.get("fact_anchors") or []))
anchors_old = sum(len(g.get("anchors") or []) for q in bv2_old["questions"]
                  for g in (q.get("fact_anchors") or []))
assert anchors_new == 133, anchors_new
assert anchors_old == 137, anchors_old
uncovered = [(q["id"], f"{q['id']}-f{i:02d}")
             for q in bv2["questions"]
             for i, _ in enumerate(q.get("required_facts") or [], 1)
             if not any(g["fact_id"] == f"{q['id']}-f{i:02d}" and g.get("anchors")
                        for g in (q.get("fact_anchors") or []))]
assert not uncovered, uncovered
n_mismatch = sum(1 for cid, c in contexts.items()
                 if c["sha256"] != hashlib.sha256(c["text"].encode("utf-8")).hexdigest())
assert n_mismatch == 0, n_mismatch
print()
print(f"assertions: 50 cases / {n_facts} facts ({n_ans_facts} answerable + "
      f"{n_unans_facts} unanswerable) / {adj} adjudicated / "
      f"{len(contexts)} frozen contexts (sha256 self-check {len(contexts)}/{len(contexts)})")
print(f"anchor sets: {anchors_old} pre-projection, {anchors_new} canonical adjudicated, "
      f"every fact covered {len(uncovered) == 0}")

# ---------------------------------------------------------------- 1. cohorts
ans_r3 = [c["case_id"] for c in man["cases"]
          if c["case_id"].startswith("g") and c["answerability"] == "answerable"
          and c["case_id"] != "g059"]
unans_r3 = [c["case_id"] for c in man["cases"]
            if c["case_id"].startswith("g") and c["answerability"] == "unanswerable"]
authored = sorted(cid for cid in contexts if cid.startswith("n"))
g059 = ["g059"]
assert len(ans_r3) == 43, len(ans_r3)
assert sorted(unans_r3) == ["g077", "g078", "g079", "g080", "g081", "g082"], unans_r3
assert len(authored) == 6, authored
assert not any(c["case_id"].startswith("n") for c in man["cases"]), \
    "authored n-cases are not manifest cases; they come from gate_repro contexts"

ans_canon = sorted(ans_r3 + g059)
unans_canon = sorted(unans_r3)
set_56_historical = set(ans_r3) | set(unans_r3) | {*g059} | set(authored)
set_56_canonical = set(ans_canon) | set(unans_canon) | set(authored)
assert set_56_historical == set_56_canonical
assert len(set_56_canonical) == 56
neg_hist = sorted(set(unans_r3) | {*g059} | set(authored))
neg_canon = sorted(set(unans_canon) | set(authored))
assert len(neg_hist) == 13 and len(neg_canon) == 12

report["cohorts"] = {
    "43_ans_r3": sorted(ans_r3),
    "7_unans_r3": sorted(unans_r3 + g059),
    "6_authored": sorted(authored),
    "44_ans_canon": ans_canon,
    "6_unans_canon": unans_canon,
    "12_neg_canon": neg_canon,
    "56_historical_r3": sorted(set_56_historical),
    "56_canonical": sorted(set_56_canonical),
    "g059_corner_change": "UNANSWERABLE (historical_r3) -> ANSWERABLE (canonical)",
}
print()
print("--- 1. cohort reconciliation " + "-" * 50)
print(f"  43_ans_r3        : n=43")
print(f"  7_unans_r3       : n=7   (g077-g082 + g059)")
print(f"  6_authored       : n=6   ({', '.join(sorted(authored))})")
print(f"  56_historical_r3 : n={len(set_56_historical)}  negatives n={len(neg_hist)}")
print(f"  56_canonical     : n={len(set_56_canonical)}  positives n={len(ans_canon)}  "
      f"negatives n={len(neg_canon)}  (12_neg_canon)")
print(f"  same 56 case IDs in both cohorts: {set_56_historical == set_56_canonical}")
print(f"  the only corner change: g059 UNANSWERABLE -> ANSWERABLE")

# ------------------------------------------------- 2. anchor transition / facts
removed: List[Dict[str, Any]] = []
added: List[Dict[str, Any]] = []
relabelled: List[Dict[str, Any]] = []
for cid in sorted(bv2_cases):
    old = {g["fact_id"]: g.get("anchors") or []
           for g in (bv2_old_cases[cid].get("fact_anchors") or [])}
    new = {g["fact_id"]: g.get("anchors") or []
           for g in (bv2_cases[cid].get("fact_anchors") or [])}
    for fid in sorted(set(old) | set(new)):
        # identity is the chunk; page/source are metadata on it. Keeping the two apart
        # is what stops a metadata relabel reading as an anchor add + remove.
        o = {a.get("chunk_position"): a for a in old.get(fid, [])}
        n = {a.get("chunk_position"): a for a in new.get(fid, [])}
        for pos in sorted(set(o) - set(n), key=lambda x: (x is None, x)):
            a = o[pos]
            removed.append({"case_id": cid, "fact_id": fid, "page": a.get("page"),
                            "source": a.get("source"), "chunk_position": pos})
        for pos in sorted(set(n) - set(o), key=lambda x: (x is None, x)):
            a = n[pos]
            added.append({"case_id": cid, "fact_id": fid, "page": a.get("page"),
                          "source": a.get("source"), "chunk_position": pos})
        for pos in sorted(set(o) & set(n), key=lambda x: (x is None, x)):
            if (o[pos].get("page"), o[pos].get("source")) != (n[pos].get("page"), n[pos].get("source")):
                relabelled.append({"case_id": cid, "fact_id": fid,
                                   "chunk_position": pos,
                                   "old": [o[pos].get("source"), o[pos].get("page")],
                                   "new": [n[pos].get("source"), n[pos].get("page")]})

report["anchor_transition"] = {
    "anchors_137_before": anchors_old,
    "anchors_133_after": anchors_new,
    "delta": anchors_new - anchors_old,
    "removed": removed,
    "added": added,
    "relabelled_metadata_only": relabelled,
    "total_facts": n_facts,
    "answerable_facts": n_ans_facts,
    "unanswerable_facts": n_unans_facts,
}
print()
print("--- 2. anchor-count transition and fact counts " + "-" * 31)
print(f"  anchors: {anchors_old} shipped -> {anchors_new} canonical adjudicated "
      f"(delta {anchors_new - anchors_old} = {len(added)} added - {len(removed)} removed)")
print(f"  removed anchors (n={len(removed)}), denominator {anchors_old}:")
for a in removed:
    print(f"     - {a['case_id']}/{a['fact_id']} {a['source']} p{a['page']} "
          f"chunk#{a['chunk_position']}")
print(f"  added anchors (n={len(added)}):")
for a in added:
    print(f"     + {a['case_id']}/{a['fact_id']} {a['source']} p{a['page']} "
          f"chunk#{a['chunk_position']}")
print(f"  metadata-only relabels (n={len(relabelled)}, same chunk, page/source "
      f"corrected to the manifest convention):")
for a in relabelled:
    print(f"     ~ {a['case_id']}/{a['fact_id']} chunk#{a['chunk_position']} "
          f"{a['old'][0]} p{a['old'][1]} -> {a['new'][0]} p{a['new'][1]}")
print(f"  facts: {n_facts} total = {n_ans_facts} answerable + {n_unans_facts} unanswerable")

# ------------------------------------------- 3. presence partition + migration
CLASS_ORDER = ["VERBATIM", "BOUNDARY-SPLIT", "REACHED", "RANKED-OUT"]
SUFFIX = {"VERBATIM": "VERBATIM_st", "BOUNDARY-SPLIT": "REACHED_st",
          "REACHED": "REACHED_st", "RANKED-OUT": "RANKED_OUT_st"}


def classify_anchor(anchor: Dict[str, Any], side: Dict[str, Any]) -> str:
    a_txt = anchor.get("anchor_text") or anchor.get("text") or ""
    a_chunk = anchor.get("chunk_id")
    try:
        a_page: Optional[int] = int(anchor.get("page"))
    except (TypeError, ValueError):
        a_page = None
    ntxt = norm(a_txt).lower()
    sctx = norm(side["text"]).lower()
    b = bool(ntxt) and ntxt in sctx
    a1 = bool(a_chunk) and a_chunk in side["chunk_ids"]
    a2 = a_page is not None and any(lo <= a_page <= hi for lo, hi in side["page_spans"])
    if b:
        return "VERBATIM"
    if a1:
        return "BOUNDARY-SPLIT"
    if a2:
        return "REACHED"
    return "RANKED-OUT"


def fact_class_of(fact: Dict[str, Any], cid: str) -> str:
    anchors = fact.get("anchors") or []
    if not anchors or cid not in sides:
        return "RANKED-OUT"
    return min((classify_anchor(a, sides[cid]) for a in anchors),
               key=lambda c: CLASS_ORDER.index(c))


def case_partition(cases: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    classes: Dict[str, str] = {}
    facts_out: Dict[str, List[str]] = {}
    for cid, q in cases.items():
        if q.get("answerability") != "answerable" or cid not in sides:
            continue
        fact_classes = [fact_class_of(g, cid) for g in q.get("fact_anchors") or []]
        facts_out[cid] = [SUFFIX[c] for c in fact_classes]
        if fact_classes:
            classes[cid] = SUFFIX[min(fact_classes, key=lambda c: CLASS_ORDER.index(c))]
        else:
            classes[cid] = "RANKED_OUT_st"
    return classes, facts_out


old_classes, old_facts = case_partition(bv2_old_cases)
new_classes, new_facts = case_partition(bv2_cases)

# classifier validation against the known-good 2026-10-12 classification. Their
# detail rows are per ANCHOR (fact_id repeats across a fact's anchors), so the
# comparison has to be at anchor level - the layer the classifier operates on.
# Matching key is (case, fact, chunk_id[:10]); the anchor source is confirmed by
# the row's own chunk_short + anchor_head, so a match here also proves which file
# they read.
def _by_anchor(anchor_cases: Dict[str, Any]) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for cid, q in anchor_cases.items():
        for g in q.get("fact_anchors") or []:
            for a in g.get("anchors") or []:
                out[(cid, g["fact_id"], (a.get("chunk_id") or "")[:10])] = a
    return out


def _validate(anchor_cases: Dict[str, Any]):
    idx = _by_anchor(anchor_cases)
    agree = n = 0
    mism: List[Tuple[Any, ...]] = []
    for r in pcc["detail"]:
        if r["side"] != "gate":
            continue
        key = (r["case_id"], r["fact_id"], r["chunk_short"])
        a = idx.get(key)
        if a is None or r["case_id"] not in sides:
            continue
        mine = classify_anchor(a, sides[r["case_id"]])
        n += 1
        agree += int(mine == r["class"])
        if mine != r["class"]:
            mism.append((key, r["class"], mine, r["anchor_head"][:40]))
    return agree, n, mism


_val_new = _validate(bv2_cases)
_val_old = _validate(bv2_old_cases)
if _val_old[1] and _val_old[0] == _val_old[1]:
    val_agree, val_n, val_mismatch = _val_old
    val_source = "books_v2.json.bak_projection (137)"
elif _val_new[1] and _val_new[0] == _val_new[1]:
    val_agree, val_n, val_mismatch = _val_new
    val_source = "books_v2.json (canonical 133)"
else:
    val_agree, val_n, val_mismatch = _val_new
    val_source = "NEITHER SOURCE ROUND-TRIPS"
print(f"\nclassifier round-trip (per anchor): canonical {_val_new[0]}/{_val_new[1]}, "
      f"pre-projection {_val_old[0]}/{_val_old[1]}; using {val_source}")
if _val_new[0] != _val_new[1]:
    print(f"  canonical mismatches: {[(k[0], k[1], t, m) for k, t, m, _ in _val_new[2]][:8]}")
if _val_old[0] != _val_old[1]:
    print(f"  pre-projection mismatches: "
          f"{[(k[0], k[1], t, m) for k, t, m, _ in _val_old[2]][:8]}")
assert val_n and val_agree == val_n, f"classifier validation {val_agree}/{val_n}"

counts_old = {k: sum(1 for v in old_classes.values() if v == k)
              for k in ("VERBATIM_st", "REACHED_st", "RANKED_OUT_st")}
counts_new = {k: sum(1 for v in new_classes.values() if v == k)
              for k in ("VERBATIM_st", "REACHED_st", "RANKED_OUT_st")}
migration = {cid: [old_classes.get(cid), new_classes.get(cid)]
             for cid in sorted(set(old_classes) | set(new_classes))
             if old_classes.get(cid) != new_classes.get(cid)}

report["presence_partition"] = {
    "classifier": "presence_class_check.py's classifier, reproduced exactly: A1 "
                  "anchor chunk_id in the re-retrieved chunk list, A2 anchor page in "
                  "a retrieved chunk's page span, B normalised lowercased anchor_text "
                  "in the stitched text. Class precedence VERBATIM > BOUNDARY-SPLIT > "
                  "REACHED > RANKED-OUT; case class = best fact class. Labels carry "
                  "the _st predicate (over the frozen context state-string); "
                  "BOUNDARY-SPLIT folds into REACHED_st.",
    "classifier_validation": {
        "source": "presence_class_check_2026-10-12.json detail rows, gate side "
                  "(per-anchor rows; matched on case_id + fact_id + chunk_id[:10])",
        "anchor_source_round_tripped": val_source,
        "n_rows": val_n,
        "exact_agreement": val_agree,
        "result": "round-trip exact" if val_agree == val_n else "MISMATCH",
        "mismatches": [{"case_id": c, "fact_id": f, "theirs": t, "mine": m}
                       for c, f, t, m in val_mismatch],
    },
    "old_137_over_44": {"n_cases": len(old_classes), "counts": counts_old},
    "new_133_over_44": {"n_cases": len(new_classes), "counts": counts_new},
    "migration": migration,
    "per_case": {cid: {"old_137": old_classes.get(cid), "new_133": new_classes.get(cid)}
                 for cid in sorted(set(old_classes) | set(new_classes))},
}
print()
print("--- 3. canonical context-presence partition (frozen k=12 contexts) " + "-" * 12)
print(f"  classifier round-trip vs presence_class_check_2026-10-12.json gate rows: "
      f"{val_agree}/{val_n} exact")
print(f"  OLD anchors {anchors_old} over {len(old_classes)} cases: "
      f"{counts_old['VERBATIM_st']} VERBATIM_st / {counts_old['REACHED_st']} REACHED_st / "
      f"{counts_old['RANKED_OUT_st']} RANKED_OUT_st")
print(f"  NEW anchors {anchors_new} over {len(new_classes)} cases: "
      f"{counts_new['VERBATIM_st']} VERBATIM_st / {counts_new['REACHED_st']} REACHED_st / "
      f"{counts_new['RANKED_OUT_st']} RANKED_OUT_st")
print(f"  migration (old_class_137 -> new_class_133), n={len(migration)}:")
if not migration:
    print("     none - the projection and the page-base correction are "
          "classification-neutral on this corpus")
for cid, (o, n) in migration.items():
    print(f"     {cid}: {o} -> {n}")
if "g059" in contexts:
    print(f"  g059: its RANKED_OUT_st in the 137 set is an ARTEFACT OF ABSENCE - the "
          f"case carried zero anchors in that file, so no anchor could be classified. "
          f"new_133={new_classes.get('g059')} with 2 restored anchors.")

# ------------------------------------------------------- 4. bootstrap CIs A2-A4
reps: Dict[str, List[Dict[str, Any]]] = {}
for r in log:
    reps.setdefault(r["case_id"], []).append(r)
n_reps = sorted({len(v) for v in reps.values()})
assert n_reps == [10], n_reps
log_truth = {cid: v[0]["truth"] for cid, v in reps.items()}
log_ids = sorted(reps)
hist_ids = [c for c in log_ids if c in set_56_historical]
canon_ids = [c for c in log_ids if c in set_56_canonical]
missing = [c for c in set_56_canonical if c not in reps]
extra = [c for c in reps if c not in set_56_canonical]


def stat_value(rec: Dict[str, Any], stat: str) -> Optional[float]:
    d = as_dict(rec["nouls"])
    if stat == "collective_noul":
        c = d.get("collective_noul")
        return float(c) if isinstance(c, (int, float)) else None
    fs = [v for k, v in d.items()
          if k != "collective_noul" and isinstance(v, (int, float))]
    return min(fs) if fs else None


def verdict(rec: Dict[str, Any], tau: float, stat: str) -> str:
    m = stat_value(rec, stat)
    if m is None:
        # Structurally unevaluable, not an abstention. min_of_facts is undefined for
        # g059 (zero required facts when the log was recorded) and the six authored
        # negatives (none by construction); collective_noul is defined for all 56/56.
        # Scoring absence as UNANSWERABLE would charge the reader for a gate it never
        # had the chance to answer - AGENTS.md: classify a verdict, never a default.
        return "UNEVALUABLE"
    return "ANSWERABLE" if m >= tau else "UNANSWERABLE"


def cohort_rates(ids: List[str], labels: Dict[str, str], tau: float, stat: str):
    tp = fn_ = tn = fp = unusable = 0
    unevaluable: List[str] = []
    for cid in ids:
        vs = [verdict(r, tau, stat) for r in reps[cid]]
        usable = [v for v in vs if v != "UNEVALUABLE"]
        if not usable:
            unusable += 1
            unevaluable.append(cid)
            continue
        v = "ANSWERABLE" if usable.count("ANSWERABLE") > len(usable) / 2 else "UNANSWERABLE"
        truth = labels[cid]
        if truth == "ANSWERABLE":
            if v == "ANSWERABLE":
                tp += 1
            else:
                fn_ += 1
        else:
            if v == "ANSWERABLE":
                fp += 1
            else:
                tn += 1
    n_ans = tp + fn_
    n_neg = tn + fp
    return {
        "false_abstain": fn_, "false_abstain_base": n_ans,
        "A3_false_abstain_rate": round(fn_ / n_ans, 4) if n_ans else None,
        "false_accept": fp, "false_accept_base": n_neg,
        "A4_false_accept_rate": round(fp / n_neg, 4) if n_neg else None,
        "true_answer": tp, "true_abstain": tn,
        "structurally_unevaluable": unusable,
        "structurally_unevaluable_cases": unevaluable,
    }


def stability(ids: List[str], tau: float, stat: str) -> Tuple[int, int]:
    stable = n = 0
    for cid in ids:
        vs = {verdict(r, tau, stat) for r in reps[cid]}
        if vs == {"UNEVALUABLE"}:
            continue  # no verdict exists, so it cannot be an agreement or a flip
        n += 1
        stable += int(len(vs) == 1)
    return stable, n


labels_hist = {cid: ("ANSWERABLE" if log_truth[cid].upper().startswith("A")
                     else "UNANSWERABLE") for cid in log_ids}
labels_canon = dict(labels_hist)
if "g059" in labels_canon:
    labels_canon["g059"] = "ANSWERABLE"

TAUS = [round(0.05 * i, 2) for i in range(1, 20)]
rng = random.Random(SEED)
STATS = ("collective_noul", "per_fact_min")


def boot(ids: List[str], labels: Dict[str, str], tau: float, stat: str):
    a3s, a4s, a2s = [], [], []
    n = len(ids)
    for _ in range(N_BOOT):
        sample = [ids[rng.randrange(n)] for _ in range(n)]
        r = cohort_rates(sample, labels, tau, stat)
        if r["A3_false_abstain_rate"] is not None:
            a3s.append(r["A3_false_abstain_rate"])
        if r["A4_false_accept_rate"] is not None:
            a4s.append(r["A4_false_accept_rate"])
        s, d = stability(sample, tau, stat)
        a2s.append(s / d)

    def ci(xs):
        xs = sorted(xs)
        return (round(xs[int(0.025 * len(xs))], 4),
                round(xs[int(0.975 * len(xs)) - 1], 4))
    return {"A2_ci95": ci(a2s), "A3_ci95": ci(a3s), "A4_ci95": ci(a4s)}


# Two gate designs, both swept on the same log so the comparison varies one variable.
# collective_noul is the screen Step 3 wires (defined on all 56/56 cases).
# per_fact_min is the RETIRED arm (EVALUATION.md 8.42-8.43, 8.54) - kept in the report
# because its failure is the reason the collective screen was chosen, and because a
# retired arm silently dropped from the table is how a result gets re-litigated.
sweep: Dict[str, Dict[float, Dict[str, Any]]] = {s: {} for s in STATS}
for stat in STATS:
    for tau in TAUS:
        r_hist = cohort_rates(hist_ids, labels_hist, tau, stat)
        r_canon = cohort_rates(canon_ids, labels_canon, tau, stat)
        s_hist = stability(hist_ids, tau, stat)
        s_canon = stability(canon_ids, tau, stat)
        sweep[stat][tau] = {
            "historical_r3": {**r_hist,
                              "A2_stable": s_hist[0], "A2_base": s_hist[1],
                              "A2_stability_agreement": round(s_hist[0] / s_hist[1], 4)},
            "canonical": {**r_canon,
                          "A2_stable": s_canon[0], "A2_base": s_canon[1],
                          "A2_stability_agreement": round(s_canon[0] / s_canon[1], 4)},
        }

# pre-registered thresholds: A3 <= 10%, A4 <= 15%
passing = {
    stat: [t for t in TAUS
           if (sweep[stat][t]["canonical"]["A3_false_abstain_rate"] or 1) <= 0.10
           and (sweep[stat][t]["canonical"]["A4_false_accept_rate"] or 1) <= 0.15]
    for stat in STATS}
primary_stat = "collective_noul"
primary_tau = 0.20
boot_primary = {
    "tau": primary_tau, "primary_statistic": primary_stat,
    **{f"{stat}::{corner}": boot(ids, labels, primary_tau, stat)
       for stat in STATS
       for corner, ids, labels in (("historical_r3", hist_ids, labels_hist),
                                   ("canonical", canon_ids, labels_canon))},
}

report["bootstrap"] = {
    "seed": SEED, "n_resamples": N_BOOT, "aggregation": "majority of 10 reps per case",
    "thresholds_preregistered": {"A3_max": 0.10, "A4_max": 0.15},
    "primary_statistic": primary_stat,
    "statistics": {
        "collective_noul": "the one-field collective screen Step 3 wires; defined on "
                           "all 56/56 cases, so no case is structurally unevaluable",
        "per_fact_min": "RETIRED as a refusal gate (8.42-8.43, 8.54). Its negative "
                        "base collapses to 6/12 because the authored negatives have no "
                        "required facts, and its required-fact statements read high on "
                        "g077-g082 ('batch normalization IS covered') producing Cell 2 "
                        "false accepts. Reported for the record, never for a verdict.",
    },
    "structurally_unevaluable": {
        "per_fact_min": sweep["per_fact_min"][primary_tau]["canonical"][
            "structurally_unevaluable_cases"],
        "collective_noul": sweep["collective_noul"][primary_tau]["canonical"][
            "structurally_unevaluable_cases"],
        "reason": "no per-fact noul entries in the step-2 log: the run built no fact "
                  "questions for them (g059 carried zero required facts when the log "
                  "was recorded; the authored negatives n001-n006 have none by "
                  "construction). Excluded from the per_fact_min bases, never scored "
                  "as abstentions; collective_noul has no such cases.",
    },
    "taus_with_no_passing_point": {s: ("none" if passing[s] else "ALL") for s in STATS},
    "passing_taus": {s: passing[s] for s in STATS},
    "sweep": {s: {str(k): v for k, v in sweep[s].items()} for s in STATS},
    "primary_tau_0.20_ci95": boot_primary,
}
print()
print("--- 4. bootstrap CIs on A2/A3/A4 " + "-" * 43)
print(f"  log: {len(log)} calls = {len(log_ids)} cases x {n_reps[0]} reps; "
      f"missing vs 56_canonical: {missing}; extra: {extra}")
print(f"  PRIMARY statistic: {primary_stat} (the Stage 3 screen; defined 56/56)")
for stat in STATS:
    c = sweep[stat][primary_tau]["canonical"]
    eu = c["structurally_unevaluable_cases"]
    print(f"    {stat}: structurally unevaluable n={c['structurally_unevaluable']} "
          f"{eu if eu else ''}")
print(f"  denominators at tau={primary_tau} (canonical corner), numerator/denominator:")
for stat in STATS:
    c = sweep[stat][primary_tau]["canonical"]
    print(f"    {stat}: A2 {c['A2_stable']}/{c['A2_base']} = {c['A2_stability_agreement']:.4f} | "
          f"A3 {c['false_abstain']}/{c['false_abstain_base']} | "
          f"A4 {c['false_accept']}/{c['false_accept_base']}")
print(f"  pre-registered A3<=10% and A4<=15%: passing taus = "
      f"{ {s: (passing[s] if passing[s] else 'NONE') for s in STATS} }")
for stat in STATS:
    label = " (RETIRED arm, for the record)" if stat != primary_stat else " (PRIMARY)"
    print(f"  tau sweep, {stat}{label}, canonical corner "
          f"[A2 stable/base = rate | A3 n/base | A4 n/base]:")
    for t in TAUS:
        c = sweep[stat][t]["canonical"]
        print(f"    tau={t:0.2f}  A2 {c['A2_stable']}/{c['A2_base']}={c['A2_stability_agreement']:.4f}  "
              f"A3 {c['false_abstain']}/{c['false_abstain_base']}="
              f"{pct(c['A3_false_abstain_rate']) if c['A3_false_abstain_rate'] is not None else 'n/a'}  "
              f"A4 {c['false_accept']}/{c['false_accept_base']}="
              f"{pct(c['A4_false_accept_rate']) if c['A4_false_accept_rate'] is not None else 'n/a'}")
print(f"  primary tau=0.20, 95% CI (10,000 case-level resamples):")
for stat in STATS:
    for corner in ("historical_r3", "canonical"):
        b = boot_primary[f"{stat}::{corner}"]
        c = sweep[stat][primary_tau][corner]
        print(f"    {stat:>16} {corner:>13}: "
              f"A2 {c['A2_stable']}/{c['A2_base']} CI {b['A2_ci95']} | "
              f"A3 {c['false_abstain']}/{c['false_abstain_base']} CI {b['A3_ci95']} | "
              f"A4 {c['false_accept']}/{c['false_accept_base']} CI {b['A4_ci95']}")

# ------------------------------------------------------------------ 5. ECE
all_fact_classes: Dict[str, List[str]] = {
    cid: [SUFFIX[fact_class_of(g, cid)] for g in (q.get("fact_anchors") or [])]
    for cid, q in bv2_cases.items() if cid in sides}

case_stat = {}
for cid in log_ids:
    mins, colls = [], []
    for r in reps[cid]:
        m = stat_value(r, "per_fact_min")
        if m is not None:
            mins.append(m)
        c = stat_value(r, "collective_noul")
        if c is not None:
            colls.append(c)
    case_stat[cid] = {
        "per_fact_min": sum(mins) / len(mins) if mins else None,
        "collective_noul": sum(colls) / len(colls) if colls else None,
    }

ctx_all_verbatim = {cid: all(fc == "VERBATIM_st" for fc in all_fact_classes.get(cid, []))
                    for cid in log_ids if cid in all_fact_classes}


def ece(cids: List[str], stat: str, target: Dict[str, bool]) -> Dict[str, Any]:
    bins = [[0, 0, 0.0] for _ in range(5)]  # n, positives, sum_conf
    for cid in cids:
        s = case_stat[cid][stat]
        if s is None:
            continue
        b = min(int(s * 5), 4)
        bins[b][0] += 1
        bins[b][1] += int(target[cid])
        bins[b][2] += s
    e = 0.0
    n = sum(b[0] for b in bins)
    detail = []
    for i, (bn, pos, sc) in enumerate(bins):
        if not bn:
            detail.append({"bin": f"[{i/5:.1f},{(i+1)/5:.1f})", "n": 0})
            continue
        conf = sc / bn
        acc = pos / bn
        e += (bn / n) * abs(acc - conf)
        detail.append({"bin": f"[{i/5:.1f},{(i+1)/5:.1f})", "n": bn, "mean_conf": round(conf, 4),
                       "positive_rate": round(acc, 4), "gap": round(acc - conf, 4)})
    return {"n": n, "ece": round(e, 4), "bins": detail}


target_corpus = {cid: labels_canon[cid] == "ANSWERABLE" for cid in log_ids}
target_ctx = {cid: ctx_all_verbatim.get(cid, False) for cid in log_ids}
missing_min = [cid for cid in log_ids if case_stat[cid]["per_fact_min"] is None]
# AGENTS.md rules 1-3: per_fact_min is undefined where the state carries no per-fact
# entries (the authored negatives have no facts at all). Print the exclusion list and
# never quote an ECE built on it against the full 56-case population.
print()
print("--- 5. 5-bin ECE, polarity aligned " + "-" * 44)
print(f"  denominator caveat: per_fact_min is defined for "
      f"{len(log_ids) - len(missing_min)}/{len(log_ids)} cases; excluded "
      f"(n={len(missing_min)}): {missing_min}")
excl_pos = sum(1 for cid in missing_min if target_corpus[cid])
excl_neg = len(missing_min) - excl_pos
print(f"    those {len(missing_min)} split {excl_pos} corpus-positive / {excl_neg} "
      f"corpus-negative; the per_fact_min ECEs are over a SHRUNKEN population and are "
      f"labelled as such")
print(f"    collective_noul ECEs are over all {len(log_ids)}/{len(log_ids)} cases")
ece_tables = {
    "per_fact_min__vs_corpus_canonical": ece(log_ids, "per_fact_min", target_corpus),
    "collective_noul__vs_corpus_canonical": ece(log_ids, "collective_noul", target_corpus),
    "per_fact_min__vs_context_st": ece(log_ids, "per_fact_min", target_ctx),
    "collective_noul__vs_context_st": ece(log_ids, "collective_noul", target_ctx),
}
n_ctx_neg = sum(1 for cid in log_ids if not target_ctx[cid])
report["ece"] = {
    "polarity_note": "Low noul on REACHED_st / RANKED_OUT_st cases is a true negative of "
                     "the frozen context, not a miscalibrated corpus label; the two ECEs "
                     "are reported side by side for exactly that reason.",
    "targets": {
        "corpus_canonical": f"{sum(target_corpus.values())} positive / "
                            f"{len(log_ids) - sum(target_corpus.values())} negative",
        "context_st_all_verbatim": f"{sum(target_ctx.values())} positive / "
                                   f"{n_ctx_neg} negative",
    },
    "per_fact_min_denominator": {
        "defined_for": len(log_ids) - len(missing_min),
        "population": len(log_ids),
        "excluded": missing_min,
        "excluded_corners": {"corpus_positive": excl_pos, "corpus_negative": excl_neg},
        "note": "the authored negatives have no required facts, so the min-over-facts "
                "statistic does not exist for them; their ECE is not computable and is "
                "not reported",
    },
    "tables": ece_tables,
}
print()
for name, t in ece_tables.items():
    print(f"  {name}: ECE={t['ece']} over n={t['n']}")
print("  bin detail (per_fact_min vs both targets):")
for b1, b2 in zip(ece_tables["per_fact_min__vs_corpus_canonical"]["bins"],
                  ece_tables["per_fact_min__vs_context_st"]["bins"]):
    print(f"    {b1['bin']} n={b1['n']:>2}  conf={b1.get('mean_conf')}  "
          f"acc_corpus={b1.get('positive_rate')}  acc_context={b2.get('positive_rate')}")

# ------------------------------------------------------------- 6. cost table
# One arm per gate design, both priced on the canonical corner. collective_noul is
# the Stage 3 screen; per_fact_min is the retired arm and is priced beside it so the
# reason the screen was chosen is in the table rather than in a footnote.
RATIOS = [1, 2, 5, 10, 20]
_corpus_pos = sum(target_corpus.values())
_corpus_neg = len(log_ids) - _corpus_pos
corpus_P_pos = _corpus_pos / len(log_ids)
corpus_P_neg = _corpus_neg / len(log_ids)
cost_arms: Dict[str, Any] = {}
for stat in STATS:
    _c = sweep[stat][primary_tau]["canonical"]
    _n_ans = _c["true_answer"] + _c["false_abstain"]
    _n_neg = _c["true_abstain"] + _c["false_accept"]
    # Priors over the population the arm can actually evaluate. For collective_noul
    # that is the full 56; for per_fact_min it is 49 (the authored negatives have no
    # facts) - quoting a 12/56 prior against a 6-case rate is the mixup rule 3 bans.
    p_pos = _n_ans / (_n_ans + _n_neg)
    p_neg = _n_neg / (_n_ans + _n_neg)
    rows = []
    for r in RATIOS:
        best = None
        for t in TAUS:
            c = sweep[stat][t]["canonical"]
            a3 = c["A3_false_abstain_rate"] or 0.0
            a4 = c["A4_false_accept_rate"] or 0.0
            cost = r * a4 * p_neg + a3 * p_pos
            if best is None or cost < best["cost"]:
                best = {"tau": t, "cost": round(cost, 4), "A3": a3, "A4": a4,
                        "A3_n": c["false_abstain"], "A3_base": c["false_abstain_base"],
                        "A4_n": c["false_accept"], "A4_base": c["false_accept_base"]}
        rows.append({
            "C_FA:C_FN": f"{r}:1",
            "no_gate": {"cost": round(r * 1.0 * p_neg, 4), "A3": 0.0, "A4": 1.0,
                        "note": "accept-all over the negatives this arm can evaluate"},
            "fixed_tau_gate": best,
            "composed_gate": {"status": "PENDING - requires Step 3 wiring and Step 5 "
                                        "paired run"},
        })
    cost_arms[stat] = {
        "evaluable_population": f"{_n_ans + _n_neg} cases = {_n_ans} answerable + "
                                f"{_n_neg} negatives",
        "P_pos": round(p_pos, 4), "P_neg": round(p_neg, 4),
        "rows": rows,
    }
report["cost_table"] = {
    "formula": "expected cost per case = C_FA * A4 * P(neg) + C_FN * A3 * P(pos); "
               "A3/A4 from the canonical corner at the cost-minimising tau",
    "primary_statistic": primary_stat,
    "corpus_priors": {"P_pos": round(corpus_P_pos, 4), "P_neg": round(corpus_P_neg, 4),
                      "note": "44/56 and 12/56, the full canonical cohort"},
    "arms": cost_arms,
}
print()
print("--- 6. cost table, decision curve " + "-" * 44)
print(f"  corpus priors: P(pos)={corpus_P_pos:.4f} P(neg)={corpus_P_neg:.4f} over "
      f"{len(log_ids)} cases ({_corpus_pos} ans + {_corpus_neg} neg)")
print(f"  cost = C_FA*A4*P(neg) + C_FN*A3*P(pos); priors per arm = the population that "
      f"arm can evaluate")
for stat in STATS:
    a = cost_arms[stat]
    label = " (RETIRED arm, for the record)" if stat != primary_stat else " (PRIMARY)"
    print(f"  {stat}{label}: {a['evaluable_population']}, "
          f"P(pos)={a['P_pos']} P(neg)={a['P_neg']}")
    print(f"    {'ratio':>6} {'no-gate':>9} {'fixed-tau(argmin)':>19} {'A3 (n/base)':>13} "
          f"{'A4 (n/base)':>13} {'composed':>9}")
    for row in a["rows"]:
        g = row["fixed_tau_gate"]
        print(f"    {row['C_FA:C_FN']:>6} {row['no_gate']['cost']:>9} "
              f"{('tau=' + str(g['tau']) + ' cost=' + str(g['cost'])):>19} "
              f"{pct(g['A3']):>7} {str(g['A3_n']) + '/' + str(g['A3_base']):>5} "
              f"{pct(g['A4']):>7} {str(g['A4_n']) + '/' + str(g['A4_base']):>5} "
              f"{'pending':>9}")

OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print()
print(f"wrote {OUT}")
print("=" * 78)
