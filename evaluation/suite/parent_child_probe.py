"""Parent-child (small-to-big) retrieval: does section expansion co-locate multi-anchor facts?

WHY THIS ARM. The chunk-geometry sweep held multi-anchor co-occurrence at exactly
0.1429 across EVERY arm - baseline, 800/150, 1000/200, carry200. A metric that flat
across all settings of the knob you are turning is evidence the knob is wrong. Our
dominant loss is that multi-anchor facts fail at 86%, and a multi-anchor fact needs
TWO passages co-present in the final context. Widening a window or resizing chunks
only co-locates them by luck.

Parent-child attacks co-location structurally: retrieve on small units, return the
larger parent they belong to. Thread Transfer's benchmark reports small-only 78%
precision / 62% answer accuracy, large-only 61% / 71%, parent 76% / 79% - i.e.
parent-child keeps small-chunk precision AND recovers large-chunk answer quality,
which is the trade a size sweep can only choose between, not escape.

This is also the principled version of Arm 2 neighbour stitching, which failed at
fleet scale (-5 facts, commit f28de47). Stitching pasted +/-1 neighbours regardless
of which section they belonged to and multiplied context ~3x. Parent expansion is
section-aware, so it spends its budget only where the book actually has structure.

NO RE-BAKE. The production index is already 6,721 children of ~780 chars. Parent =
the markdown SECTION a child came from, recoverable from the existing chunk header
`[book | section: TITLE | pp.A-B]` (1,194 sections, ~5.6 chunks each). So this arm
reuses the shipped FAISS + BM25 indexes and only changes what happens AFTER
ranking: expand each retrieved child to its parent section, dedupe, cap. That makes
it ~free versus the 1,300-1,700s per re-bake the geometry sweep was paying.

PRE-REGISTERED, BEFORE RUNNING. Same discipline as the geometry sweep.

  PRIMARY: multi_anchor_cooccurrence_after_expansion, measured against the
  un-expanded baseline at the same child budget. A fact counts only if EVERY one of
  its anchors has a supporting chunk whose PARENT is in the final context.

  The arm WINS if ALL hold:
    1. multi_anchor_cooccurrence >= 0.1429 + 0.08  (same +0.08 bar the geometry
       sweep used, so the two sweeps are comparable and neither bar was picked to
       suit this arm)
    2. expansion is BUDGETED: the expanded context fits inside the production
       limits (max_refined_chars=16,000) at every question, OR the cap is reported
       explicitly. Unbounded expansion is not a win, it is a different system.
    3. anchor_resolution >= 0.90 (arm validity; geometry arms that fell below this
       were INVALID, not losing)
    4. no collapse in child-level recall: anchor_recall over the CHILDREN must not
       drop below the un-expanded baseline. Expansion cannot be allowed to lose an
       anchor that was already present.

  TIE / REGRESSION / INVALID as before. If no configuration WINS, record the
  negative and do NOT escalate further on chunk geometry - the geometry sweep
  already closed that line, and this arm is its one principled successor.

COST: Rs 0. Local index, local strings, no API, no re-bake.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

RESULTS = ROOT / "evaluation" / "results"

WIN_DELTA = 0.08
MIN_ANCHOR_RESOLUTION = 0.90
BASELINE_MULTI = 0.1429   # measured by chunk_geometry_sweep at 1000/150, width 12


def parent_key(page_content: str) -> str:
    """Section identity from the existing chunk header.

    Chunks are stamped `[book | section: TITLE | pp.A-B]\\n<body>` in
    retrieval._chunk_markdown_pages, so the parent is free to recover. Uses
    book + section TITLE and deliberately ignores the page range: pp.A-B is a
    section-wide property, so including it would be a no-op for grouping, but
    excluding it keeps the key robust if page metadata is later fixed.
    """
    head = page_content.split("\n", 1)[0]
    m = re.match(r"\[([^\|]+)\|\s*section:\s*(.*?)\s*\|", head)
    if m:
        return "%s::%s" % (m.group(1).strip(), m.group(2).strip())
    return head.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="parent_child_probe_2026-10-04.json")
    ap.add_argument("--child-k", type=int, default=12, help="graded child window")
    ap.add_argument("--max-parents", type=int, default=0,
                    help="cap on expanded parents; 0 = unlimited (reported, not hidden)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config as cfg
    from chunk_geometry_sweep import remine_anchors
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    chunks = hybrid_retriever.chunks
    manifest = json.loads(
        (ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig")
    )
    questions = {c["case_id"]: c["question"] for c in manifest["cases"]}

    print("=" * 78)
    print("PARENT-CHILD (small-to-big) probe - reuses the production index, no re-bake")
    print("=" * 78)

    parents: list[str] = [parent_key(c.page_content) for c in chunks]
    uniq = {}
    for i, p in enumerate(parents):
        uniq.setdefault(p, []).append(i)
    parent_chars = {p: sum(len(chunks[i].page_content) for i in idxs)
                    for p, idxs in uniq.items()}
    sizes = sorted(parent_chars.values())
    print("  children (indexed units) : %d" % len(chunks))
    print("  parents (sections)       : %d" % len(uniq))
    print("  parent chars min/med/max : %d / %d / %d"
          % (sizes[0], statistics.median(sizes), sizes[-1]))

    anchors, diag = remine_anchors(manifest, chunks)
    resolution = diag["n_resolved"] / max(1, diag["n_anchor_spans"])
    print("  anchors re-mined         : %d/%d (%.1f%%)  multi-anchor facts=%d"
          % (diag["n_resolved"], diag["n_anchor_spans"], 100 * resolution,
             diag["n_multi_fact"]))
    valid = resolution >= MIN_ANCHOR_RESOLUTION
    if not valid:
        print("  ARM INVALID (rule 3): anchor resolution %.1f%% < %.0f%%"
              % (100 * resolution, 100 * MIN_ANCHOR_RESOLUTION))

    by_case: dict[str, list] = {}
    for fid, info in anchors.items():
        by_case.setdefault(info["case_id"], []).append((fid, info))

    rows = []
    multi_child = multi_parent = 0
    multi_tot = 0
    anchor_child = anchor_parent = anchor_tot = 0
    child_chars_l, parent_chars_l = [], []
    amp_l = []
    over_budget = 0

    for cid, q in questions.items():
        facts = by_case.get(cid)
        if not facts:
            continue
        docs = hybrid_retriever.hybrid_search(q, k=60)[: args.child_k]
        pos_of = {}
        sel = []
        for d in docs:
            p = get_doc_hash(d)
            # map the returned Document back to its chunks.pkl position
            for i, c in enumerate(chunks):
                if get_doc_hash(c) == p:
                    pos_of[p] = i
                    sel.append(i)
                    break

        child_idx = set(sel)
        child_chars = sum(len(chunks[i].page_content) for i in child_idx)

        # expansion: unique parents of the selected children, in rank order
        p_order, seen = [], set()
        for i in sel:
            p = parents[i]
            if p not in seen:
                seen.add(p)
                p_order.append(p)
        if args.max_parents:
            p_order = p_order[: args.max_parents]
        parent_ctx = set()
        for p in p_order:
            parent_ctx.update(uniq[p])
        pchars = sum(len(chunks[i].page_content) for i in parent_ctx)
        if pchars > cfg.config.max_refined_chars:
            over_budget += 1

        child_chars_l.append(child_chars)
        parent_chars_l.append(pchars)
        amp_l.append(pchars / max(1, child_chars))

        for fid, info in facts:
            for s in info["sets"]:
                anchor_tot += 1
                if s & child_idx:
                    anchor_child += 1
                if s & parent_ctx:
                    anchor_parent += 1
            if info["multi"]:
                multi_tot += 1
                a = all(s & child_idx for s in info["sets"])
                b = all(s & parent_ctx for s in info["sets"])
                multi_child += a
                multi_parent += b
            rows.append({"case_id": cid, "fact_id": fid, "multi": info["multi"],
                         "all_anchors_in_children": all(s & child_idx for s in info["sets"]),
                         "all_anchors_in_expanded": all(s & parent_ctx for s in info["sets"])})

    n = len(parent_chars_l)
    amp = statistics.mean(amp_l) if amp_l else 0
    res = {
        "child_k": args.child_k,
        "max_parents": args.max_parents or "unlimited",
        "anchor_resolution": resolution,
        "arm_valid": valid,
        "multi_anchor_cooccurrence_children": (multi_child / multi_tot) if multi_tot else None,
        "multi_anchor_cooccurrence_expanded": (multi_parent / multi_tot) if multi_tot else None,
        "multi_tot": multi_tot,
        "anchor_recall_children": (anchor_child / anchor_tot) if anchor_tot else None,
        "anchor_recall_expanded": (anchor_parent / anchor_tot) if anchor_tot else None,
        "anchor_tot": anchor_tot,
        "mean_child_chars": statistics.mean(child_chars_l) if child_chars_l else 0,
        "mean_expanded_chars": statistics.mean(parent_chars_l) if parent_chars_l else 0,
        "expansion_amplification": amp,
        "questions_over_max_refined_chars": over_budget,
        "questions": n,
        "baseline_multi_for_comparison": BASELINE_MULTI,
        "rows": rows,
    }

    d = res["multi_anchor_cooccurrence_expanded"] - res["multi_anchor_cooccurrence_children"]
    print()
    print("  %-34s %8s %8s" % ("metric", "children", "expanded"))
    print("  %-34s %8.4f %8.4f" % ("multi-anchor co-occurrence",
                                   res["multi_anchor_cooccurrence_children"] or 0,
                                   res["multi_anchor_cooccurrence_expanded"] or 0))
    print("  %-34s %8.4f %8.4f" % ("anchor recall",
                                   res["anchor_recall_children"] or 0,
                                   res["anchor_recall_expanded"] or 0))
    print()
    print("  mean child chars            : %.0f" % res["mean_child_chars"])
    print("  mean expanded chars         : %.0f (max_refined_chars=%d)"
          % (res["mean_expanded_chars"], cfg.config.max_refined_chars))
    print("  expansion amplification     : %.2fx  <- the cost the literature says to measure"
          % amp)
    print("  questions over budget       : %d of %d" % (over_budget, n))
    print("  delta multi-anchor          : %+.4f (bar is %+.2f)" % (d, WIN_DELTA))

    print()
    if not valid:
        verdict = "INVALID (rule 3: anchor resolution)"
    elif d < WIN_DELTA:
        verdict = "TIE"
    elif over_budget:
        verdict = "TIE (rule 2: expansion exceeded max_refined_chars at %d/%d questions)" % (
            over_budget, n)
    elif res["anchor_recall_children"] is not None and \
            res["anchor_recall_expanded"] < res["anchor_recall_children"] - 1e-9:
        verdict = "REGRESSION (rule 4: expansion lost a child-present anchor)"
    else:
        verdict = "WIN"
    res["verdict"] = verdict
    print("  VERDICT: %s" % verdict)
    if verdict.startswith("WIN"):
        print("  -> candidate. Next step is a budgeted variant, not shipping this as-is.")
    else:
        print("  -> recorded as a negative. Per the pre-registered rule, chunk geometry")
        print("     is now closed: the size/overlap sweep found nothing, and its one")
        print("     principled successor found nothing either.")

    (RESULTS / args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())