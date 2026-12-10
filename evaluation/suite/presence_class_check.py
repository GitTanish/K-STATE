"""Step 1: deterministic evidence-presence classification on the exact frozen contexts.

Layer A1  chunk membership   - anchor.chunk_id in the context's chunk list
Layer A2  page co-presence   - anchor page inside a retrieved chunk's page span
Layer B   stitched verbatim  - normalised anchor_text inside the context stitched in
                               document order (never per-chunk, per s8.16)
Layer C   paraphrase         - NOT adjudicated by an LLM. A reader judging a reader's
                               failure would score the checker's ceiling, which is
                               the thing being measured. Reported only as the
                               annotation PARAPHRASE-UNDETERMINED.

Classes per (case, fact):
  VERBATIM         B matched          -> the evidence was there in words
  BOUNDARY-SPLIT   chunk present, B failed -> chunk retrieved, text not contiguous
  REACHED          page present, chunk absent -> page retrieved, this chunk was not
  RANKED-OUT       neither            -> evidence never reached the window

Controls (fail-open): anchors that matched verbatim in s8.39 must still classify
VERBATIM, and a cross-case anchor must classify RANKED-OUT. A control failure
invalidates the threshold, not the case.

Deterministic and free: no model calls.

Run: .venv/Scripts/python.exe presence_class_check.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = ROOT / "evaluation" / "results"
ARM = "corrective_prioritized_norefine_enumerate"
OUT = R / "presence_class_check_2026-10-12.json"

RES = json.loads((R / "gate_repro_run1_2026-10-12.json").read_text(encoding="utf-8"))
GATE = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
BENCH = json.loads((R / "gen_norefine_enumerate_k20_2026-09-26.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "evaluation/datasets/fact_manifest.json").read_text(encoding="utf-8"))
mf = {c["case_id"]: c["required_facts"] for c in MAN["cases"]}

CASES = [p["case_id"] for p in RES["per_case"]
         if p["single_verdict"] == "UNANSWERABLE" and p["truth"] == "ANSWERABLE"]

NORM_SPEC = "NFKC; fold fi/fl/ff/ffi/ffl ligatures; collapse whitespace"


from source_search import _norm as norm  # the project's proven normaliser; defining a
# local copy of the ligature table silently produced empty-string replaces, which
# made the match a function of string LENGTH rather than content. See s8.46.


# --------------------------------------------------------------- context sides

def build_sides() -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Return {case: {gate: {...}, bench: {...}}} plus any determinism failures."""
    import graph as G  # noqa: E402
    from retrieval import get_doc_hash  # noqa: E402

    vs = G.vector_store
    ds = vs.docstore
    # project's own mapping: hash(doc) -> docstore id, built over all_chunks
    hash_to_id = {}
    for i, d in enumerate(G.all_chunks):
        did = vs.index_to_docstore_id.get(i)
        if did is not None:
            hash_to_id[get_doc_hash(d)] = did

    doc_by_id: Dict[str, Any] = {}
    for did in vs.index_to_docstore_id.values():
        try:
            doc_by_id[did] = ds.search(did)
        except Exception:
            pass

    gate_q = {c["case_id"]: c["question"] for c in GATE["cases"]}
    bench_text, bench_ids = {}, {}
    for c in BENCH["cases"]:
        a = c.get("answers", {}).get(ARM)
        if a and a.get("context") and a.get("candidate_ids"):
            bench_text[c["case_id"]] = a["context"]
            bench_ids[c["case_id"]] = list(a["candidate_ids"])

    sides: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    for cid in CASES:
        # gate side: re-retrieve with the RAW question, k=12, and prove determinism
        docs = G.hybrid_retriever.hybrid_search(gate_q[cid], k=12)[:12]
        g_ids = [hash_to_id.get(get_doc_hash(d), "") for d in docs]
        text_g = "\n\n".join(d.page_content for d in docs)
        frozen_sha = GATE["contexts"][cid]["sha256"]
        sha = hashlib.sha256(text_g.encode("utf-8")).hexdigest()
        det = (sha == frozen_sha)
        if not det:
            warnings.append(f"gate sha mismatch {cid}: {sha[:12]} != {frozen_sha[:12]}")

        b_ids = bench_ids.get(cid, [])
        b_docs = [doc_by_id.get(d) for d in b_ids]
        b_docs = [d for d in b_docs if d is not None]

        sides[cid] = {
            "gate": _side(text_g if det else GATE["contexts"][cid]["text"],
                          g_ids, docs, "hybrid_search(question, k=12) - raw question"),
            "bench": _side(bench_text.get(cid, ""), b_ids, b_docs,
                           "corrective_prioritized, k=20, per-fact queries incl. gold "
                           "fact statement"),
        }
    return sides, warnings


def _side(text: str, ids: List[str], docs: List[Any], how: str) -> Dict[str, Any]:
    pages: List[Tuple[int, int]] = []
    for d in docs:
        m = d.metadata or {}
        p1 = int(m.get("page", 0) or 0)
        p2 = int(m.get("page_end", p1) or p1)
        if p2 < p1:
            p1, p2 = p2, p1
        pages.append((p1, p2))
    return {
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "chunk_ids": ids,
        "page_spans": pages,
        "how_built": how,
        "n_chunks": len(ids),
    }


def page_hit(spans: List[Tuple[int, int]], page: Optional[int]) -> bool:
    if page is None:
        return False
    return any(a <= page <= b for a, b in spans)


def classify(anchor: Dict[str, Any], side: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    a_txt = anchor.get("anchor_text") or anchor.get("text") or ""
    a_chunk = anchor.get("chunk_id")
    try:
        a_page = int(anchor.get("page"))
    except (TypeError, ValueError):
        a_page = None
    ntxt = norm(a_txt).lower()
    sctx = norm(side["text"]).lower()
    b = bool(ntxt) and ntxt in sctx
    a1 = bool(a_chunk) and a_chunk in side["chunk_ids"]
    a2 = page_hit(side["page_spans"], a_page)
    if b:
        cls = "VERBATIM"
    elif a1:
        cls = "BOUNDARY-SPLIT"
    elif a2:
        cls = "REACHED"
    else:
        cls = "RANKED-OUT"
    return cls, {
        "fact_id": anchor.get("fact_id"), "page": a_page,
        "chunk_short": (a_chunk or "")[:10],
        "anchor_head": a_txt[:70],
        "A1_chunk_membership": a1, "A2_page_copresence": a2,
        "B_stitched_verbatim": b, "class": cls,
        "paraphrase_undetermined": (not b) and (a1 or a2),
    }


def case_class(fact_classes: List[str]) -> str:
    order = ["VERBATIM", "BOUNDARY-SPLIT", "REACHED", "RANKED-OUT"]
    if not fact_classes:
        return "NO-FACTS"
    return min(fact_classes, key=lambda c: order.index(c)) if fact_classes[0] in order else fact_classes[0]


def main() -> None:
    import graph  # noqa: E402,F401

    print("building context sides (deterministic, no model calls)...")
    sides, warns = build_sides()
    print(f"  {len(sides)} cases; determinism warnings: {len(warns)}")
    for w in warns:
        print("   !", w)

    rows: List[Dict[str, Any]] = []
    for cid in CASES:
        for fact in mf.get(cid, []):
            for anchor in (fact.get("gold_anchors") or []):
                a = dict(anchor)
                a["fact_id"] = fact["fact_id"]
                for side_name in ("gate", "bench"):
                    cls, det = classify(a, sides[cid][side_name])
                    rows.append({"case_id": cid, "side": side_name,
                                 "fact_id": fact["fact_id"], **det})
    print(f"  {len(rows)} (case, fact, anchor, side) classifications")

    # ------------------------------------------------- per-case aggregation
    per_case = {}
    for cid in CASES:
        rec = {}
        for side_name in ("gate", "bench"):
            fc = [r["class"] for r in rows
                  if r["case_id"] == cid and r["side"] == side_name]
            rec[side_name] = {
                "case_class": case_class(fc),
                "fact_classes": fc,
                "paraphrase_undet": sum(1 for r in rows if r["case_id"] == cid
                                        and r["side"] == side_name
                                        and r["paraphrase_undetermined"]),
            }
        per_case[cid] = rec

    # ------------------------------------------------------------- controls
    # C1 (fail-open positive): cases whose gate context s8.39 found ALL-PRESENT by
    #    verbatim matching must still classify VERBATIM here. This check uses a
    #    different code path (chunk id + page + stitched text), so agreement is
    #    evidence the layers are consistent. Disagreement means the threshold or
    #    the mapping is wrong, not that the case changed.
    PREV_GATE_ALL_PRESENT = ["g012", "g055", "g069", "g074", "g075"]
    c1_fail = [c for c in PREV_GATE_ALL_PRESENT
               if per_case[c]["gate"]["case_class"] != "VERBATIM"]
    ctrl = {
        "C1_positive_present": {
            "required": PREV_GATE_ALL_PRESENT,
            "failures": c1_fail,
            "pass": not c1_fail,
        },
        "determinism_all_match": {"failures": warns, "pass": not warns},
    }

    # C2 (negative): an anchor from case X, checked against a different case's
    #    context that does not contain its page, must not read VERBATIM.
    other = None
    for cid in CASES:
        own_pages = {p for sp in sides[cid]["gate"]["page_spans"]
                     for p in range(sp[0], sp[1] + 1)}
        for ocid in CASES:
            if ocid == cid:
                continue
            for fact in mf.get(ocid, []):
                for anchor in (fact.get("gold_anchors") or []):
                    try:
                        pg = int(anchor.get("page"))
                    except (TypeError, ValueError):
                        continue
                    if pg not in own_pages:
                        other = (ocid, fact["fact_id"], anchor, cid)
                        break
                if other:
                    break
            if other:
                break
        if other:
            break
    if other:
        ocid, fid, anc, target = other
        a = dict(anc)
        a["fact_id"] = fid
        cls_t, _ = classify(a, sides[target]["gate"])
        cls_o, _ = classify(a, sides[ocid]["gate"])
        ctrl["C2_negative_absent"] = {
            "probe": f"{ocid}/{fid} page={anc.get('page')}",
            "against": f"{target} gate context (no such page)",
            "class": cls_t,
            "class_in_its_own_context": cls_o,
            "pass": cls_t in ("RANKED-OUT", "REACHED") and cls_o != cls_t,
        }
    # C3: no verbatim anchor may be reported absent when its own chunk is present
    ctrl["all_pass"] = all(v.get("pass", True) for v in ctrl.values())

    # ---------------------------------------------------------------- tables
    def tally(side: str):
        t: Dict[str, int] = {}
        for r in rows:
            if r["side"] == side:
                t[r["class"]] = t.get(r["class"], 0) + 1
        return t

    print()
    print("=" * 96)
    print("2 x N CLASS TABLE  (rows = class, columns = which context the gate/generator saw)")
    print("=" * 96)
    print(f"{'case':<7}{'truth':<14}{'GATE k=12 raw-question':<26}{'BENCH k=20 oracle-query':<28}")
    print("-" * 96)
    for cid in sorted(CASES):
        p = [p for p in RES["per_case"] if p["case_id"] == cid][0]
        g, b = per_case[cid]["gate"], per_case[cid]["bench"]
        print(f"{cid:<7}{p['truth']:<14}{g['case_class']:<26}{b['case_class']:<28}")
    print()
    print("class totals (case-level):")
    print(f"  {'class':<18}{'gate':>6}{'bench':>7}")
    for k in ("VERBATIM", "BOUNDARY-SPLIT", "REACHED", "RANKED-OUT"):
        g = sum(1 for c in CASES if per_case[c]["gate"]["case_class"] == k)
        b = sum(1 for c in CASES if per_case[c]["bench"]["case_class"] == k)
        print(f"  {k:<18}{g:>6}{b:>7}")
    print()

    moved = [c for c in CASES
             if per_case[c]["gate"]["case_class"] != per_case[c]["bench"]["case_class"]]
    print(f"cases where the class CHANGES between the two contexts: {len(moved)} -> {moved}")
    print(f"PARAPHRASE-UNDETERMINED anchors (reached but not verbatim): "
          f"{sum(r['paraphrase_undetermined'] for r in rows)}")
    print()

    payload = {
        "created": "2026-10-12",
        "purpose": "Step 1 of the s8.40 plan: deterministic evidence-presence "
                   "classification on the exact frozen contexts, separating retrieval "
                   "alignment from chunk geometry from reader failure.",
        "layers": {
            "A1_chunk_membership": "anchor chunk_id in the context's chunk list",
            "A2_page_copresence": "anchor page inside a retrieved chunk page span",
            "B_stitched_verbatim": "normalised anchor_text in the doc-order stitched text",
            "C_paraphrase": "NOT model-adjudicated; reported as annotation only",
        },
        "normalisation": NORM_SPEC,
        "class_order": ["VERBATIM", "BOUNDARY-SPLIT", "REACHED", "RANKED-OUT"],
        "retrieval_construction": {
            "gate": sides[CASES[0]]["gate"]["how_built"],
            "bench": sides[CASES[0]]["bench"]["how_built"],
            "note": "fact_recall_decomposed.fact_query = f\"{question} {fact.statement}\". "
                    "The benchmark arm's per-fact retrieval embedded the GOLD FACT "
                    "STATEMENT in the query, so its context is label-flattered; the "
                    "gate retrieved on the raw question only.",
        },
        "controls": ctrl,
        "determinism_warnings": warns,
        "per_case": per_case,
        "detail": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    artifact_sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    payload["artifact_sha256"] = artifact_sha
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"artifact sha256: {artifact_sha[:16]}  (controls all_pass={ctrl['all_pass']})")


if __name__ == "__main__":
    main()

