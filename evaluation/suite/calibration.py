"""Layer 7 - Confidence calibration for the doc grader.

Builds (predicted_score, is_relevant) pairs from books_v1 scorable questions:
  - retrieve top-10 via hybrid search
  - grade the batch with the live grader (cheap: 1 call per question)
  - label each chunk via evidence-squash matching (strong/weak = relevant)

Fits isotonic regression (PAVA, no sklearn needed) mapping raw score ->
P(relevant). Reports ECE + Brier BEFORE/AFTER and saves the calibration
map to metrics/calibration_isotonic.json for production use.

Run: python evaluation/suite/calibration.py [--model opencode:x-preview-f-free]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from evaluation.suite.retrieval_metrics import load_relevant_sets, squash, judge as truth_judge


def pava_isotonic(scores, labels, weights=None):
    """Pool-adjacent-violators isotonic regression. Returns step function pts."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    blocks = []  # [value_sum, weight, score_level]
    for i in order:
        s, y = float(scores[i]), float(labels[i])
        w = 1.0 if weights is None else float(weights[i])
        if w <= 0:
            continue
        blocks.append([y * w, w, s])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            v2, w2, s2 = blocks.pop()
            v1, w1, s1 = blocks.pop()
            blocks.append([v1 + v2, w1 + w2, (s1 * w1 + s2 * w2) / (w1 + w2)])
    return [(level, val / wt) for val, wt, level in blocks]


def isotonic_apply(points, x):
    lo, hi = 0.0, 1.0
    levels = [p[0] for p in points]
    vals = [p[1] for p in points]
    if x <= levels[0]:
        return vals[0]
    if x >= levels[-1]:
        return vals[-1]
    import bisect
    j = bisect.bisect_left(levels, x)
    if abs(levels[j] - x) < 1e-9:
        return vals[j]
    t = (x - levels[j - 1]) / (levels[j] - levels[j - 1])
    return vals[j - 1] + t * (vals[j] - vals[j - 1])


def ece(conf, correct, bins=10):
    tot, n = 0.0, len(conf)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i in range(n) if lo < conf[i] <= hi or (b == 0 and conf[i] == 0)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        avg = sum(conf[i] for i in idx) / len(idx)
        tot += len(idx) / n * abs(acc - avg)
    return tot


def brier(conf, correct):
    return sum((c - y) ** 2 for c, y in zip(conf, correct)) / len(conf)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="Override grader model. Default: production policy grader.")
    args = ap.parse_args()
    import os
    if args.model:
        # NOTE: policy reads this at import time - must be set before graph import.
        os.environ["STAGE_DOC_GRADING_MODEL"] = args.model

    from graph import hybrid_retriever, eval_each_doc_node
    from unittest.mock import MagicMock

    items = load_relevant_sets()
    # Pre-filter to scorable questions (evidence locatable) using corpus squash.
    from graph import all_chunks
    chunks_sq = [(d, squash(d.page_content)) for d in all_chunks]

    scored_items = []
    for item in items:
        needle = squash(item["evidence"])[:100]
        hits = [d for d, c in chunks_sq if needle and len(needle) > 25 and needle in c]
        if hits:
            item["needle_squash"] = squash(item["evidence"])[:120]
            scored_items.append(item)
    print(f"scorable questions: {len(scored_items)}", flush=True)

    S, Y, W = [], [], []
    per_q, skipped = 0, 0
    for k, item in enumerate(scored_items):
        docs = hybrid_retriever.hybrid_search(item["question"], k=10)[:10]
        state = {
            "question": item["question"],
            "docs": docs,
            "upper_th": 0.7,
            "lower_th": 0.1,
        }
        # Retry once on grader failure (certainty==0 is the degradation sentinel);
        # skip the question entirely if grading keeps failing - zero-score pairs
        # from a dead grader would poison the calibration fit.
        res = None
        for attempt in range(2):
            res = await eval_each_doc_node(state, MagicMock())
            if float(res.get("grader_certainty", 0)) > 0:
                break
        else:
            skipped += 1
            print(f"  SKIP {item['id']}: grader failed twice", flush=True)
            continue
        for d, s in zip(docs, res.get("doc_scores", [])):
            lab = truth_judge(d, item)
            if lab is None:
                continue
            S.append(float(s))
            Y.append(1.0 if lab == "strong" else 0.5 if lab == "weak" else 0.0)
            W.append(1.0 if lab == "strong" else 0.6)
        per_q += 1
        if per_q % 5 == 0:
            print(f"  graded {per_q}/{len(scored_items)}", flush=True)

    n = len(S)
    print(f"pairs collected: {n} | questions skipped: {skipped}")
    if n == 0:
        print("No pairs collected - cannot calibrate.")
        return
    raw_conf = [min(max(s, 0.0), 1.0) for s in S]
    correct = [1.0 if y >= 0.75 else 0.0 for y in Y]  # strong counts as relevant

    points = pava_isotonic(S, [1.0 if y >= 0.75 else 0.0 for y in Y], W)
    cal_conf = [isotonic_apply(points, s) for s in S]

    ece_before = ece(raw_conf, correct)
    ece_after = ece(cal_conf, correct)
    bri_before = brier(raw_conf, correct)
    bri_after = brier(cal_conf, correct)

    print("=" * 60)
    print(f"ECE   before {ece_before:.3f} -> after {ece_after:.3f}")
    print(f"Brier before {bri_before:.3f} -> after {bri_after:.3f}")
    print("reliability bins (raw):")
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        idx = [i for i in range(n) if lo < raw_conf[i] <= hi or (b == 0 and raw_conf[i] == 0)]
        if idx:
            print(f"  [{lo:.1f}-{hi:.1f}) n={len(idx):<4} acc={sum(correct[i] for i in idx)/len(idx):.2f} conf={sum(raw_conf[i] for i in idx)/len(idx):.2f}")

    out = ROOT / "metrics" / "calibration_isotonic.json"
    out.write_text(json.dumps({
        "model": args.model,
        "pairs": n,
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "brier_before": round(bri_before, 4),
        "brier_after": round(bri_after, 4),
        "isotonic_points": points,
    }, indent=2), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    asyncio.run(main())
