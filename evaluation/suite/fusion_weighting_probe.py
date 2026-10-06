"""Fusion WEIGHTING, not fusion rank: does dense:BM25 4:1 beat unweighted 1:1?

WHY THIS IS NOT A RE-RUN OF §8.14. §8.14 varied `rrf_k`, the rank-smoothing
constant, and found 0 of 4 lost anchors had a dense rank inside the window - so rank
scaling had nothing to work on. WEIGHTING is a different lever and it was never
tested: `_rrf_fusion` grants each leg exactly `1/(k + rank + 1)` regardless of
whether that leg is informative. Both prior sources weight dense far above sparse:

  - arXiv 2504.19754 uses a **4:1** dense:BM25 ratio and cites Anthropic's cookbook
    for it.
  - Anthropic's Contextual Retrieval guidance uses the same ratio.

We ship unweighted 1:1. Given that §8.14 showed the sparse leg contributes a large
share of the fused credit on this corpus (median sparse rank of a lost anchor 22.3
against mean dense rank 28.7 - the lexical leg is pulling its weight), down-weighting
it is the specific untested change with a published prior behind it.

NO RE-BAKE. Both legs are read from the shipped index through the production
accessors, so this costs a few seconds of CPU and Rs 0. Weighting is applied at
fusion time only; the stored dense vectors and BM25 postings are untouched.

PRE-REGISTERED, BEFORE RUNNING.

  Weight is applied as  w * dense_credit + (1-w) * sparse_credit, where the credits
  are the SAME `1/(60+rank+1)` terms `_rrf_fusion` uses, so w=0.5 reproduces
  production exactly and serves as the control.
  Anthropic's 4:1 corresponds to w=0.80. The grid is {0.50, 0.60, 0.70, 0.75, 0.80,
  0.90} plus w=1.00 (dense only) and w=0.00 (sparse only) as bookends - the
  bookends also prove the harness can detect a difference at all, since w=0.00 must
  be much worse than w=0.50 or the metric is not measuring anything.

  A weight WINS if ALL hold, at width 12 and at width 20:
    1. multi_anchor_cooccurrence >= baseline + 0.08  (same bar as §8.16/§8.17, so
       the three sweeps stay comparable and no bar was picked to suit this arm)
    2. anchor_recall strictly better than the w=0.50 control
    3. window_precision does not fall more than 0.02 below control
  TIE / REGRESSION otherwise. If no weight wins, fusion is closed in BOTH dimensions
  - rank scaling (§8.14) and weighting (here) - and the embedder is the only lever
  left, which is a genuinely stronger conclusion than either test gives alone.

  Reported as a lead-not-finding caveat regardless of outcome: n=14 multi-anchor
  facts, and §8.19 bootstrapped a comparable +0.21 delta to a 95% CI of
  [-0.071, +0.500]. Any "win" here needs the same bootstrap before it means
  anything, so this script computes it.
"""
from __future__ import annotations

import json
import os
import random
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
RRF_K = 60
# The first run of this grid was [0.00, 0.50, 0.60, ...] and found w=0.50 optimal --
# but with a GAP between 0.00 and 0.50, that is indistinguishable from "0.50 is the
# left edge of the sampled region". A claimed optimum has to be bracketed on both
# sides or it is not an optimum. Hence the 0.30-0.45 fill.
WEIGHTS = [0.00, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.75, 0.80, 0.90, 1.00]
WIDTHS = [12, 20]
WIN_DELTA = 0.08
MAX_PRECISION_REGRESSION = 0.02
N_BOOT = 20000
CONTROL_W = 0.50


def fused_ranking(dense_results, sparse_results, w: float, k: int):
    """Mirror of retrieval._rrf_fusion, with an explicit leg weight.

    Two invariants must hold or the harness is measuring itself:
      * only sparse entries with score > 0 earn credit (production enforces this in
        both `_sparse_ranked` and `_rrf_fusion`; losing it is the padding bug fixed
        in 14dd6db)
      * the dense leg is enumerated in the order `similarity_search_with_score`
        returned, which is already rank order
    Returned as an ordered list of (chunks.pkl position, fused score).
    """
    pos_of_hash = _POS_OF_HASH
    from retrieval import get_doc_hash  # imported here: main() has it in scope,
    # this function does not, and a module-level import would run at import time
    scores: dict[int, float] = {}
    for rank, (doc, _s) in enumerate(dense_results):
        p = pos_of_hash.get(get_doc_hash(doc))
        if p is not None:
            scores[p] = scores.get(p, 0.0) + w * (1.0 / (k + rank + 1))
    srank = 0
    for idx, score in sparse_results:
        if score <= 0.0:
            continue
        p = idx  # _sparse_ranked already returns chunks.pkl indices
        scores[p] = scores.get(p, 0.0) + (1.0 - w) * (1.0 / (k + srank + 1))
        srank += 1
    return sorted(scores.items(), key=lambda kv: -kv[1])


_POS_OF_HASH: dict = {}


def main() -> int:
    global _POS_OF_HASH
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config as cfg
    from chunk_geometry_sweep import remine_anchors
    from graph import hybrid_retriever
    from retrieval import get_doc_hash

    chunks = hybrid_retriever.chunks
    _POS_OF_HASH = {get_doc_hash(c): i for i, c in enumerate(chunks)}
    manifest = json.loads(
        (ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8-sig")
    )
    questions = {c["case_id"]: c["question"] for c in manifest["cases"]}

    anchors, diag = remine_anchors(manifest, chunks)
    resolution = diag["n_resolved"] / max(1, diag["n_anchor_spans"])
    print("=" * 78)
    print("FUSION WEIGHTING - dense vs BM25 leg weight (no re-bake, Rs 0)")
    print("=" * 78)
    print("  chunks=%d  anchors resolved=%.1f%%  multi-anchor facts=%d"
          % (len(chunks), 100 * resolution, diag["n_multi_fact"]))
    if resolution < 0.90:
        print("  ARM INVALID: anchor resolution below 90%")
        return 2

    by_case: dict[str, list] = {}
    for fid, info in anchors.items():
        by_case.setdefault(info["case_id"], []).append((fid, info))

    # Cache the two legs once per question; weighting is pure post-processing.
    legs: dict[str, tuple] = {}
    for cid, q in questions.items():
        if cid not in by_case:
            continue
        dense = hybrid_retriever.vector_store.similarity_search_with_score(q, k=60)
        sparse = hybrid_retriever._sparse_ranked(
            hybrid_retriever.bm25.get_scores(hybrid_retriever._tokenize(q)), 60)
        legs[cid] = (dense, sparse)

    results = {}
    per_fact_store = {}
    for w in WEIGHTS:
        for width in WIDTHS:
            multi_hit = multi_tot = 0
            anchor_hit = anchor_tot = 0
            gold_slots = total_slots = 0
            chars_l = []
            mf = []
            for cid, (dense, sparse) in legs.items():
                ranked = fused_ranking(dense, sparse, w, RRF_K)
                sel = [p for p, _s in ranked[:width]]
                sel_set = set(sel)
                total_slots += len(sel)
                chars_l.append(sum(len(chunks[p].page_content) for p in sel))
                for fid, info in by_case[cid]:
                    got = 0
                    for s in info["sets"]:
                        anchor_tot += 1
                        if s & sel_set:
                            anchor_hit += 1
                            got += 1
                    gold_slots += len({next(iter(s & sel_set)) for s in info["sets"] if s & sel_set})
                    allin = all(s & sel_set for s in info["sets"])
                    if info["multi"]:
                        multi_tot += 1
                        multi_hit += allin
                        mf.append(allin)
                    else:
                        pass
            key = "w%.2f@%d" % (w, width)
            results[key] = {
                "weight": w, "width": width,
                "multi_anchor_cooccurrence": (multi_hit / multi_tot) if multi_tot else None,
                "anchor_recall": (anchor_hit / anchor_tot) if anchor_tot else None,
                "window_precision": (gold_slots / total_slots) if total_slots else None,
                "mean_chars": statistics.mean(chars_l) if chars_l else 0,
                "multi_tot": multi_tot,
            }
            if width == 12:
                per_fact_store["w%.2f" % w] = mf

    print()
    print("  %-12s %8s %9s %9s %8s" % ("weight", "multi", "anchorR", "winPrec", "chars"))
    for w in WEIGHTS:
        for width in WIDTHS:
            r = results["w%.2f@%d" % (w, width)]
            print("  w=%.2f @%-3d %8.4f %9.4f %9.4f %8.0f"
                  % (w, width, r["multi_anchor_cooccurrence"] or 0,
                     r["anchor_recall"] or 0, r["window_precision"] or 0, r["mean_chars"]))

    # Bookend sanity: if w=0.00 is not clearly worse than w=0.50, the harness is
    # not sensitive to the thing it claims to measure.
    print()
    b0 = results["w0.00@12"]["anchor_recall"] or 0
    b5 = results["w0.50@12"]["anchor_recall"] or 0
    print("  BOOKEND CHECK: sparse-only (w=0) anchorR=%.4f vs production (w=0.5) %.4f"
          % (b0, b5))
    sensitive = b5 - b0 > 0.02
    print("  harness is %s to fusion weighting"
          % ("SENSITIVE" if sensitive else "NOT SENSITIVE - treat all rows with suspicion"))

    verdicts = {}
    print()
    print("  DECISION (pre-registered)")
    for width in WIDTHS:
        ctl = results["w%.2f@%d" % (CONTROL_W, width)]
        print("  width %d:" % width)
        for w in WEIGHTS:
            if abs(w - CONTROL_W) < 1e-9:
                verdicts["w%.2f@%d" % (w, width)] = "CONTROL"
                continue
            r = results["w%.2f@%d" % (w, width)]
            checks = {
                "r1 multi >= +%.2f" % WIN_DELTA:
                    (r["multi_anchor_cooccurrence"] or 0) >= (ctl["multi_anchor_cooccurrence"] or 0) + WIN_DELTA,
                "r2 anchorR > control": (r["anchor_recall"] or 0) > (ctl["anchor_recall"] or 0),
                "r3 precision >= control - %.2f" % MAX_PRECISION_REGRESSION:
                    (r["window_precision"] or 0) >= (ctl["window_precision"] or 0) - MAX_PRECISION_REGRESSION,
            }
            v = "WIN" if all(checks.values()) else "no"
            verdicts["w%.2f@%d" % (w, width)] = v
            failed = [k for k, ok in checks.items() if not ok]
            if v == "WIN":
                print("    w=%.2f WIN" % w)
            elif failed:
                print("    w=%.2f no  (%s)" % (w, "; ".join(failed)))

    wins = [k for k, v in verdicts.items() if v == "WIN"]

    # Bootstrap any winner, per the §8.19 caveat.
    boots = {}
    for k in wins:
        w = float(k.split("@")[0][1:])
        base = per_fact_store["w%.2f" % CONTROL_W]
        test = per_fact_store["w%.2f" % w]
        if not base or not test or len(base) != len(test):
            continue
        rng = random.Random(999)
        n = len(base)
        deltas = []
        for _ in range(N_BOOT):
            idxs = [rng.randrange(n) for _ in range(n)]
            deltas.append((sum(test[i] for i in idxs) - sum(base[i] for i in idxs)) / n)
        deltas.sort()
        lo, hi = deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas))]
        boots[k] = {"ci95": [lo, hi], "p_gt_0": sum(1 for d in deltas if d > 0) / len(deltas)}
        print("  BOOTSTRAP %s: delta CI95 [%+.4f, %+.4f] P(>0)=%.3f"
              % (k, lo, hi, boots[k]["p_gt_0"]))

    print()
    if wins:
        print("  WIN(S): %s" % ", ".join(wins))
        for k in wins:
            b = boots.get(k)
            if b and b["ci95"][0] <= 0:
                print("  BUT %s has a bootstrap CI straddling zero -> LEAD, not a finding."
                      % k)
    else:
        print("  NO WIN. Fusion is now closed in BOTH dimensions: rank scaling (§8.14)")
        print("  and leg weighting (here). The embedding model is the only lever left.")

    out = {"rrf_k": RRF_K, "anchor_resolution": resolution,
           "pre_registered": {"win_delta": WIN_DELTA,
                              "max_precision_regression": MAX_PRECISION_REGRESSION,
                              "grid": WEIGHTS, "widths": WIDTHS},
           "bookend_sensitive": sensitive, "arms": results,
           "verdicts": verdicts, "wins": wins, "bootstraps": boots}
    (RESULTS / "fusion_weighting_2026-10-04.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote fusion_weighting_2026-10-04.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())