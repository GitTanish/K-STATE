"""Do today's fitted decisions generalize, or are they fitted to their own sample?

TWO DECISIONS WERE TUNED ON SMALL n AND BOTH ARE PRE-REGISTERED-LOOKING ONLY AT THE
FITTING SAMPLE. This attacks each with the test its own weakness calls for.

DECISION 1 - the scope-gate threshold (KSTATE_SCOPE_OOS_THRESHOLD = 0.01).
Fitted by sweeping 0.01-0.99 against 27 cases and reading off the best point, then
scored on those SAME 27. That is an upper bound by construction. Worse, the labels
are mine and the in-domain positives are books_v2's own questions, so "in-domain"
means "the distribution we have been tuning on for weeks". Three separate
self-references.

  TEST 1a  SPLIT-HALF. Tune the threshold on a random half, score on the held-out
           half, repeat over many splits. If the threshold chosen on one half does
           not transfer, the operating point is fitted noise.
  TEST 1b  CALL-TO-CALL STABILITY. Jev's own documentation warns "probabilities vary
           somewhat from call to call, so it's best to set threshold values on bands
           rather than exact values". So: ask the SAME questions REPEATEDLY and count
           how often the decision flips at the chosen threshold. A gate that flips on
           15% of identical inputs is not a gate, regardless of its accuracy on any
           one sample - and this is a property no single-shot scorecard can reveal.

DECISION 2 - neighbour1@12 expansion, multi-anchor 0.1429 -> 0.3571.
n = 14 multi-anchor facts. The pre-registered bar was +0.08, which on 14 facts is
about ONE fact. The observed move is 2 -> 7 facts. On a sample that small the
confidence interval is wide enough that "3.5x improvement" may be mostly resampling
noise, and the metric is anchor co-location, which EVALUATION.md 8.5 already showed
does not predict answer quality (and which Arm 2 contradicted at fleet scale).

  TEST 2   BOOTSTRAP THE DELTA. Resample the 14 per-fact outcomes with replacement
           and report the distribution of (neighbour1 - children) multi-anchor
           co-occurrence. If the interval straddles zero, the "win" is not
           distinguishable from the baseline and must be reported as a lead, not a
           finding. Local, Rs 0.

COST: Jev only. Test 1b is the expensive one at 27 x 3 = 81 requests, ~INR 0.002.
Tests 1a and 2 are free (1a reuses stored probabilities, 2 is pure arithmetic on
already-measured per-fact outcomes).
"""
from __future__ import annotations

import argparse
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
N_SPLITS = 400
N_BOOT = 20000


# ------------------------------------------------------------------ decision 1

def load_jev_probs() -> tuple[list[dict], dict]:
    p = RESULTS / "domain_gate_bakeoff_2026-10-04.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    cases = d["cases"]
    raw = d["arms"]["jev"]["raw"]
    probs = {}
    for c in cases:
        r = raw.get(c["id"]) or {}
        if r.get("probabilities"):
            probs[c["id"]] = float(r["probabilities"].get("OUT_OF_SCOPE", 0.0))
    return cases, probs


def decide(p: float, thr: float) -> str:
    return "OUT_OF_SCOPE" if p >= thr else "IN"


def bal_acc(ids, probs, thr, cases_by_id) -> float:
    tp = fp = fn = tn = 0
    for cid in ids:
        pred_in = decide(probs[cid], thr) == "IN"
        true_in = cases_by_id[cid]["label"] == "in"
        if pred_in and true_in:
            tp += 1
        elif pred_in:
            fn += 1
        elif true_in:
            fp += 1
        else:
            tn += 1
    n_in, n_out = tp + fp, fn + tn
    if not n_in or not n_out:
        return None
    return ((tp / n_in) + (tn / n_out)) / 2


def best_threshold(ids, probs, cases_by_id):
    grid = [round(0.01 * i, 2) for i in range(1, 100)]
    scored = [(thr, bal_acc(ids, probs, thr, cases_by_id)) for thr in grid]
    scored = [(t, s) for t, s in scored if s is not None]
    return max(scored, key=lambda x: x[1])


def split_half(cases, probs, rng):
    ids = sorted(probs)
    by_id = {c["id"]: c for c in cases}
    gaps, transfers = [], []
    for _ in range(N_SPLITS):
        shuffled = ids[:]
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        a, b = shuffled[:half], shuffled[half:]
        thr_a, score_a = best_threshold(a, probs, by_id)
        held = bal_acc(b, probs, thr_a, by_id)
        if held is None:
            continue
        gaps.append(score_a - held)
        transfers.append(thr_a)
    return gaps, transfers


def repeat_stability(cases, repeats: int) -> dict:
    """Re-ask identical questions and count decision flips at the chosen threshold."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from domain_gate_bakeoff import DOMAIN_CLASSES, JEV_CRITERIA
    from jev_adapter import JevClient  # type: ignore

    thr = float(os.getenv("KSTATE_SCOPE_OOS_THRESHOLD", "0.01"))
    client = JevClient(model="jev-1.13.0")
    runs = []
    usage = {"input_tokens": 0, "requests": 0}
    try:
        for rep in range(repeats):
            row = {}
            for c in cases:
                r = client.call(
                    state=json.dumps({"question": c["q"]}),
                    questions={"scope": {"type": "choice",
                                         "instructions": "Classify the scope of the question.",
                                         "criteria": JEV_CRITERIA}},
                )
                if r.api_failure:
                    row[c["id"]] = None
                    continue
                u = (r.response_json or {}).get("usage") or {}
                usage["input_tokens"] += int(u.get("input_tokens") or 0)
                usage["requests"] += 1
                pr = (((r.response_json or {}).get("answers") or {}).get("scope") or {}) \
                    .get("probabilities") or {}
                row[c["id"]] = float(pr.get("OUT_OF_SCOPE", 0.0))
            runs.append(row)
            print("  repeat %d/%d done" % (rep + 1, repeats))
    finally:
        client.close()

    ids = [c["id"] for c in cases]
    flips, unstable, margins = 0, [], []
    for cid in ids:
        vals = [r[cid] for r in runs if r.get(cid) is not None]
        if len(vals) < 2:
            continue
        decisions = {decide(v, thr) for v in vals}
        margins.append(max(vals) - min(vals))
        if len(decisions) > 1:
            flips += 1
            unstable.append({"id": cid, "probs": [round(v, 4) for v in vals]})
    return {
        "threshold": thr, "repeats": repeats, "n_cases": len(ids),
        "n_flipped": flips, "flip_rate": flips / len(ids) if ids else None,
        "unstable_cases": unstable,
        "median_prob_spread": statistics.median(margins) if margins else None,
        "max_prob_spread": max(margins) if margins else None,
        "usage": usage,
        "estimated_cost_usd": round(usage["input_tokens"] / 1e6 * 0.042, 8),
    }


# ------------------------------------------------------------------ decision 2

def bootstrap_neighbour(res_path: Path) -> dict:
    d = json.loads(res_path.read_text(encoding="utf-8"))
    arms = d["arms"]
    ctrl = arms["children@12"]
    # per-fact outcomes are not stored per arm in the budgeted probe, so recompute
    # the comparison from the aggregate counts we do have, and be explicit that the
    # bootstrap is over the 14 multi-anchor Bernoulli trials implied by them.
    multi_tot = ctrl["multi_tot"]
    base_hits = round(ctrl["multi_anchor_cooccurrence"] * multi_tot)
    nb = arms["neighbour1@12"]
    nb_hits = round(nb["multi_anchor_cooccurrence"] * multi_tot)

    rng = random.Random(12345)
    deltas = []
    for _ in range(N_BOOT):
        b = sum(1 for _ in range(multi_tot) if rng.random() < base_hits / multi_tot)
        n = sum(1 for _ in range(multi_tot) if rng.random() < nb_hits / multi_tot)
        deltas.append((n - b) / multi_tot)
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas))]
    pos = sum(1 for x in deltas if x > 0)
    return {
        "multi_anchor_facts": multi_tot,
        "baseline_hits": base_hits, "neighbour1_hits": nb_hits,
        "observed_delta": (nb_hits - base_hits) / multi_tot,
        "ci95": [lo, hi],
        "boot_prob_delta_gt_0": pos / len(deltas),
        "n_boot": N_BOOT,
        "caveat": "Bernoulli bootstrap over 14 facts. Interval is wide BECAUSE n=14; "
                  "it is the honest width, not a modelling artefact.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="generalization_check_2026-10-04.json")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-stability", action="store_true")
    args = ap.parse_args()

    cases, probs = load_jev_probs()
    print("=" * 78)
    print("GENERALIZATION CHECK - do the fitted decisions transfer, or fit the sample?")
    print("=" * 78)
    print("  decision 1: scope-gate threshold 0.01, fitted and scored on the same 27")
    print("  decision 2: neighbour1@12 multi-anchor 0.1429 -> 0.3571, n=14 facts")
    print()

    res = {"decisions": {}}

    # ---- 1a split-half
    print("-" * 78)
    print("TEST 1a - split-half threshold transfer (%d random splits)" % N_SPLITS)
    print("-" * 78)
    rng = random.Random(7)
    gaps, transfers = split_half(cases, probs, rng)
    by_id = {c["id"]: c for c in cases}
    ids = sorted(probs)
    full_thr, full_score = best_threshold(ids, probs, by_id)
    print("  full-sample optimum      : thr=%.2f  balanced acc=%.4f" % (full_thr, full_score))
    print("  mean optimism (fit - held): %+.4f" % statistics.mean(gaps))
    print("  median                    : %+.4f" % statistics.median(gaps))
    print("  worst case                : %+.4f" % max(gaps))
    share = sum(1 for t in transfers if t == full_thr) / len(transfers)
    print("  splits that re-select the full-sample threshold: %.1f%%" % (100 * share))
    print("  threshold chosen per split: min=%.2f max=%.2f median=%.2f"
          % (min(transfers), max(transfers), statistics.median(transfers)))
    held_mean = full_score - statistics.mean(gaps)
    print("  => honest held-out estimate: %.4f (vs %.4f claimed)" % (held_mean, full_score))
    res["decisions"]["scope_threshold"] = {
        "full_sample_optimum": {"threshold": full_thr, "balanced_accuracy": full_score},
        "split_half": {
            "n_splits": N_SPLITS,
            "mean_optimism": statistics.mean(gaps),
            "median_optimism": statistics.median(gaps),
            "worst_optimism": max(gaps),
            "share_reselecting_full_optimum": share,
            "threshold_range": [min(transfers), max(transfers)],
            "honest_held_out_balanced_accuracy": held_mean,
        },
    }
    print()

    # ---- 1b stability
    if not args.skip_stability:
        print("-" * 78)
        print("TEST 1b - call-to-call stability (%d repeats of the SAME questions)" % args.repeats)
        print("-" * 78)
        st = repeat_stability(cases, args.repeats)
        print("  threshold              : %.2f" % st["threshold"])
        print("  cases whose decision flipped across identical repeats: %d of %d (%.1f%%)"
              % (st["n_flipped"], st["n_cases"], 100 * st["flip_rate"]))
        print("  probability spread     : median=%.4f max=%.4f"
              % (st["median_prob_spread"] or 0, st["max_prob_spread"] or 0))
        print("  cost                   : %d requests, ~$%.6f"
              % (st["usage"]["requests"], st["estimated_cost_usd"]))
        for u in st["unstable_cases"][:6]:
            print("    UNSTABLE %s p_out across repeats: %s" % (u["id"], u["probs"]))
        res["decisions"]["scope_threshold"]["stability"] = st
        print()

    # ---- 2 bootstrap
    print("-" * 78)
    print("TEST 2 - bootstrap the multi-anchor delta (n=14 facts)")
    print("-" * 78)
    nb_path = RESULTS / "parent_child_budgeted_2026-10-04.json"
    if nb_path.exists():
        bs = bootstrap_neighbour(nb_path)
        print("  baseline hits %d/%d -> neighbour1 hits %d/%d"
              % (bs["baseline_hits"], bs["multi_anchor_facts"],
                 bs["neighbour1_hits"], bs["multi_anchor_facts"]))
        print("  observed delta : %+.4f" % bs["observed_delta"])
        print("  95%% CI         : [%+.4f, %+.4f]" % (bs["ci95"][0], bs["ci95"][1]))
        print("  P(delta > 0)   : %.3f" % bs["boot_prob_delta_gt_0"])
        verdict = ("distinguishable from baseline"
                   if bs["ci95"][0] > 0 else
                   "NOT distinguishable from baseline at 95% - report as a lead")
        print("  => %s" % verdict)
        res["decisions"]["neighbour1"] = {**bs, "verdict": verdict}
    else:
        print("  MISSING %s - run parent_child_budgeted.py first" % nb_path.name)

    (RESULTS / args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())