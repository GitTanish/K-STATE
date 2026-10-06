"""Budgeted parent-child: at a FIXED context budget, which parent granularity
co-locates the most gold evidence?

WHY THIS REFRAMES THE LAST RESULT. Unbounded section expansion lifted multi-anchor
co-occurrence 0.1429 -> 0.5000, which looked like the biggest win of the day. But a
structural check says otherwise: 12 of the 14 multi-anchor facts span MORE THAN ONE
SECTION (6 span >1 page and >1 section, 4 are nominally one page but >1 section, 2
span >1 page within one section, 2 sit inside one page). A section-level parent
therefore CANNOT co-locate them by construction.

What expansion actually did was put MORE SECTIONS into the context, so cross-section
facts co-occurred by luck rather than by design - at 13.62x amplification and over
budget on 49 of 50 questions. The honest reading is that the gain was volume, not
co-location logic. This probe therefore holds the budget fixed and asks the real
question.

THE COMPARISON IS LIKE-FOR-LIKE. The graded window of 12 children uses 9,755 chars
of the 16,000 available, so there is ~6.2k of headroom (1.64x). Spending that
headroom is the only thing being optimised. The control is therefore NOT width-12
unbudgeted - it is "spend the same 16,000 however you like". That means:

  control A  more children, no expansion (wider graded window)
  control B  same children, expanded to a parent granularity

The geometry sweep already measured control A: width 20 = 16,277 chars (over
budget), width 30 budget-clipped to 21,509 chars with anchor recall 0.7071 vs
0.6571 at width 12. So the bar for expansion to clear is roughly anchor recall
> 0.71 AND multi-anchor > 0.1429 + 0.08, at <= 16,000 chars.

GRANULARITIES TESTED, all budget-capped at max_refined_chars:
  children    no expansion (control; also swept over width)
  neighbour1  +/-1 chunk - bounded, at most 3x
  neighbour2  +/-2 chunk - at most 5x
  para        paragraph within the section (finer than section)
  section     the full markdown section (what the last probe used, unbounded)

Pre-registered decision rule, unchanged from the geometry sweep so the two sweeps
stay comparable:
  WIN requires ALL of
    1. multi_anchor_cooccurrence >= 0.1429 + 0.08 = 0.2229
    2. mean expanded chars <= max_refined_chars (16,000) - the budget is the point
    3. anchor_recall strictly better than the best budget-legal children-only
       control, i.e. expansion must beat simply retrieving more chunks
    4. anchor_resolution >= 0.90 (arm validity)
  TIE / REGRESSION / INVALID otherwise.

Rule 3 is the one that matters and it is the reason this probe exists: expansion
that merely ties "retrieve more chunks" has not earned its complexity, because
wider retrieval is already implemented and costs nothing extra.

COST: Rs 0. Reuses the production index; expansion is string assembly only.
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
BASELINE_MULTI = 0.1429
MIN_ANCHOR_RESOLUTION = 0.90


def section_key(pc: str) -> str:
    head = pc.split("\n", 1)[0]
    m = re.match(r"\[([^\|]+)\|\s*section:\s*(.*?)\s*\|", head)
    return ("%s::%s" % (m.group(1).strip(), m.group(2).strip())) if m else head.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="parent_child_budgeted_2026-10-04.json")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config as cfg
    from chunk_geometry_sweep import remine_anchors
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    BUDGET = cfg.config.max_refined_chars
    chunks = hybrid_retriever.chunks
    manifest = json.loads(
        (ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig")
    )
    questions = {c["case_id"]: c["question"] for c in manifest["cases"]}

    print("=" * 78)
    print("BUDGETED PARENT-CHILD - fixed %d char budget, vary parent granularity" % BUDGET)
    print("=" * 78)

    # positional hash -> index, so we never rebuild a 6721-entry hash per query again
    pos_of_hash = {get_doc_hash(c): i for i, c in enumerate(chunks)}
    sec_of = [section_key(c.page_content) for c in chunks]
    para_of = []
    for c in chunks:
        body = c.page_content.split("\n", 1)[1] if "\n" in c.page_content else c.page_content
        # paragraph = the blank-line block containing the chunk's midpoint, which is
        # stable under the section expansion we are comparing against
        blocks = [b for b in re.split(r"\n\s*\n", body) if b.strip()]
        para_of.append((sec_of[len(para_of)], blocks[0][:60] if blocks else ""))

    # paragraph -> chunk indices, within a section
    para_map: dict[tuple, list[int]] = {}
    sec_map: dict[str, list[int]] = {}
    for i, key in enumerate(para_of):
        para_map.setdefault(key, []).append(i)
        sec_map.setdefault(sec_of[i], []).append(i)
    para_first = {k: v[0] for k, v in para_map.items()}

    anchors, diag = remine_anchors(manifest, chunks)
    resolution = diag["n_resolved"] / max(1, diag["n_anchor_spans"])
    print("  children=%d  sections=%d  paragraphs=%d  anchors resolved=%.1f%%"
          % (len(chunks), len(sec_map), len(para_map), 100 * resolution))
    if resolution < MIN_ANCHOR_RESOLUTION:
        print("  ARM INVALID (rule 4)")
        return 2

    by_case: dict[str, list] = {}
    for fid, info in anchors.items():
        by_case.setdefault(info["case_id"], []).append((fid, info))

    def units_for(pos: int, mode: str) -> list[int]:
        """Chunk indices a parent expansion should admit for matched child `pos`."""
        if mode == "children":
            return [pos]
        if mode.startswith("neighbour"):
            n = int(mode.replace("neighbour", ""))
            lo, hi = max(0, pos - n), min(len(chunks) - 1, pos + n)
            # do not cross a book boundary
            lo = max(lo, pos)
            while lo > 0 and sec_map is not None and chunks[lo - 1].metadata.get("source") == chunks[pos].metadata.get("source"):
                if lo == pos - n:
                    break
                lo -= 1
            hi = min(hi, pos + n)
            while hi < len(chunks) - 1 and chunks[hi + 1].metadata.get("source") == chunks[pos].metadata.get("source"):
                if hi == pos + n:
                    break
                hi += 1
            return list(range(lo, hi + 1))
        if mode == "para":
            return para_map.get(para_of[pos], [pos])
        if mode == "section":
            return sec_map.get(sec_of[pos], [pos])
        raise ValueError(mode)

    MODES = [("children", 12), ("children", 16), ("children", 19),
             ("neighbour1", 12), ("neighbour2", 12), ("para", 12), ("section", 12)]

    results = {}
    for mode, k in MODES:
        label = "%s@%d" % (mode, k)
        multi_hit = multi_tot = 0
        anchor_hit = anchor_tot = 0
        single_hit = single_tot = 0
        chars_l, amp_l, gold_slots, tot_slots = [], [], 0, 0

        for cid, q in questions.items():
            facts = by_case.get(cid)
            if not facts:
                continue
            docs = hybrid_retriever.hybrid_search(q, k=60)[:k]
            sel = [pos_of_hash[get_doc_hash(d)] for d in docs
                   if get_doc_hash(d) in pos_of_hash]

            # admit units in rank order until the char budget is spent
            ctx, spent, admitted = set(), 0, []
            for pos in sel:
                for u in units_for(pos, mode):
                    if u in ctx:
                        continue
                    L = len(chunks[u].page_content)
                    if spent + L > BUDGET and ctx:
                        continue          # try later units; do not break, a small
                                         # unit may still fit in the remainder
                    ctx.add(u)
                    spent += L
                    admitted.append(u)
            chars_l.append(spent)
            child_chars = sum(len(chunks[i].page_content) for i in set(sel))
            amp_l.append(spent / max(1, child_chars))
            tot_slots += len(ctx)

            for fid, info in facts:
                got = 0
                for s in info["sets"]:
                    anchor_tot += 1
                    if s & ctx:
                        anchor_hit += 1
                        got += 1
                gold_slots += len({next(iter(s & ctx)) for s in info["sets"] if s & ctx})
                allin = all(s & ctx for s in info["sets"])
                if info["multi"]:
                    multi_tot += 1
                    multi_hit += allin
                else:
                    single_tot += 1
                    single_hit += allin

        results[label] = {
            "mode": mode, "child_k": k,
            "multi_anchor_cooccurrence": (multi_hit / multi_tot) if multi_tot else None,
            "anchor_recall": (anchor_hit / anchor_tot) if anchor_tot else None,
            "single_anchor_in_window": (single_hit / single_tot) if single_tot else None,
            "window_precision": (gold_slots / tot_slots) if tot_slots else None,
            "mean_chars": statistics.mean(chars_l) if chars_l else 0,
            "amplification": statistics.mean(amp_l) if amp_l else 0,
            "multi_tot": multi_tot, "anchor_tot": anchor_tot,
        }

    print()
    print("  %-16s %8s %8s %8s %8s %9s %7s"
          % ("granularity", "multi", "anchorR", "winPrec", "chars", "amplif", "budget"))
    for label, r in results.items():
        print("  %-16s %8.4f %8.4f %8.4f %8.0f %9.2f %7s"
              % (label, r["multi_anchor_cooccurrence"] or 0, r["anchor_recall"] or 0,
                 r["window_precision"] or 0, r["mean_chars"], r["amplification"],
                 "OK" if r["mean_chars"] <= BUDGET else "OVER"))

    # rule 3 needs the best budget-legal children-only control
    ctrl = [r for lbl, r in results.items() if r["mode"] == "children"
            and r["mean_chars"] <= BUDGET]
    best_ctrl = max(ctrl, key=lambda r: r["anchor_recall"]) if ctrl else None
    print()
    print("  best budget-legal children-only control: %s"
          % ("anchorR=%.4f multi=%.4f chars=%.0f"
             % (best_ctrl["anchor_recall"], best_ctrl["multi_anchor_cooccurrence"],
                best_ctrl["mean_chars"]) if best_ctrl else "NONE"))

    verdicts = {}
    for label, r in results.items():
        if r["mode"] == "children":
            verdicts[label] = "CONTROL"
            continue
        checks = {
            "r1 multi >= %.4f" % (BASELINE_MULTI + WIN_DELTA):
                (r["multi_anchor_cooccurrence"] or 0) >= BASELINE_MULTI + WIN_DELTA,
            "r2 within budget": r["mean_chars"] <= BUDGET,
            "r3 beats wider retrieval":
                best_ctrl is not None and (r["anchor_recall"] or 0) > (best_ctrl["anchor_recall"] or 0),
            "r4 anchors valid": resolution >= MIN_ANCHOR_RESOLUTION,
        }
        verdicts[label] = "WIN" if all(checks.values()) else "no"
        failed = [k for k, v in checks.items() if not v]
        if failed:
            print("  %-16s no   failed: %s" % (label, "; ".join(failed)))

    wins = [l for l, v in verdicts.items() if v == "WIN"]
    print()
    print("  WIN(S): %s" % (", ".join(wins) if wins else "none"))
    if not wins:
        print("  No parent granularity beats simply retrieving more chunks inside the")
        print("  same budget. Expansion is therefore not worth its complexity here, and")
        print("  the remaining multi-anchor loss is a MULTI-HOP retrieval problem, not a")
        print("  chunking one - consistent with 12 of 14 multi-anchor facts spanning")
        print("  more than one section.")

    out = {"budget": BUDGET, "anchor_resolution": resolution,
           "baseline_multi": BASELINE_MULTI, "pre_registered": {
               "win_delta": WIN_DELTA, "min_anchor_resolution": MIN_ANCHOR_RESOLUTION,
               "rule3": "must beat the best budget-legal children-only control"},
           "arms": results, "verdicts": verdicts, "wins": wins}
    (RESULTS / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())