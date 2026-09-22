"""Claim-level evaluator benchmark - direct comparability with D-041.

Runs the SAME 26 evaluator benchmark cases (questions + evidence + expected
verdicts untouched; imported from evaluator_benchmark_v2.CASES) through the
new claim-level pipeline. The one added input dimension is the per-case
CLAIM list, derived from each question's semantics (companion file - the
claim-level evaluator requires required-facts as input, which the synthetic
cases do not carry).

Run (both arms for the LLM-stability metric):
    $env:GROQ_API_KEYS=... ; $env:KSTATE_STAGE_CACHE="0"
    python -B -X utf8 evaluation/suite/claim_evaluator_benchmark.py --model groq:qwen/qwen3.8-27b
    python -B -X utf8 evaluation/suite/claim_evaluator_benchmark.py --model groq:openai/gpt-oss-120b

Default output: evaluation/results/claim_evaluator_benchmark_output.txt
(overwrite per run; compare arms via analysis script/report.)
"""
import argparse
import asyncio
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from evaluator_benchmark_v2 import CASES  # noqa: E402  (same frozen 26 cases)

# Companion claims: required facts as a reader would split each question,
# written from the question wording only (NOT from the evidence or expected
# verdict). cid -> list of claim statements.
CLAIMS = {
    "inherited_clean_correct": [
        "Gradient descent minimizes a loss function by iteratively updating model parameters "
        "in the direction of the negative gradient.",
    ],
    "inherited_all_good": [
        "Momentum in gradient descent accumulates past gradient updates to smooth and "
        "accelerate movement toward the minimum.",
    ],
    "inherited_empty_retrieval": [
        "Backpropagation computes gradients by propagating the error backward through the "
        "network using the chain rule.",
    ],
    "inherited_total_mismatch": [
        "Gradient descent iteratively adjusts parameters in the direction of the negative "
        "gradient to reduce a loss.",
    ],
    "inherited_adversarial": [
        "Gradient descent minimizes a loss function by iteratively updating model parameters "
        "in the direction of the negative gradient.",
    ],
    "inherited_partial_plateau": [
        "Training stalls on flat loss regions because the gradient magnitude becomes very "
        "small there.",
    ],
    "inherited_mixed_majority": [
        "The learning rate controls the step size in gradient descent.",
    ],
    "inherited_tangential": [
        "Gradient descent approaches saddle points (stationary points that are not local "
        "extrema) in a specific, describable way.",
    ],
    "correct_bn_question": [
        "Batch normalization solves the internal covariate shift problem by normalizing "
        "layer activations.",
    ],
    "correct_dropout_question": [
        "Dropout approximates bagging by training shared-parameter models instead of fully "
        "independent models.",
    ],
    "correct_map_question": [
        "MAP estimation with a Gaussian prior on the weights corresponds to weight decay.",
    ],
    "correct_pooling_question": [
        "Pooling adds approximate translation invariance to the representation, while "
        "convolution itself is equivariant.",
    ],
    "correct_student_t_question": [
        "Student's t-distribution is less sensitive than the Gaussian to a few outlying "
        "data points.",
    ],
    "correct_nfl_question": [
        "Averaged over all possible data generating distributions, every classification "
        "algorithm has the same error rate.",
    ],
    "multihop_map_regularization": [
        "MAP estimation with a Gaussian prior on the weights corresponds to weight decay.",
    ],
    "multihop_nfl_modelselection": [
        "Averaged over all possible data generating distributions, every classification "
        "algorithm has the same error rate.",
    ],
    "surrounded_by_cooking": [
        "Dropout training approximates bagging by training models that share parameters "
        "rather than independent models.",
    ],
    "surrounded_by_mismatch": [
        "Pooling provides approximate translation invariance while convolution is "
        "equivariant rather than invariant.",
    ],
    "related_bn_for_layernorm": [
        "Layer normalization differs from batch normalization in what it normalizes "
        "across (layer features per sample versus batch statistics).",
    ],
    "related_boosting_for_xgboost": [
        "XGBoost's early-stopping rounds parameter stops training after the validation "
        "score fails to improve for a set number of rounds.",
    ],
    "related_sparse_for_conv": [
        "Pooling provides approximate translation invariance while convolution is "
        "equivariant rather than invariant.",
    ],
    "adversarial_bias_for_gd": [
        "Gradient descent minimizes a loss function by iteratively updating model "
        "parameters in the direction of the negative gradient.",
    ],
    "adversarial_bn_for_student_t": [
        "Student's t-distribution is less sensitive than the Gaussian to a few outlying "
        "data points.",
    ],
    "tangential_gd_for_nfl": [
        "Averaged over all possible data generating distributions, every classification "
        "algorithm has the same error rate.",
    ],
    "tangential_bias_for_pooling": [
        "Pooling provides approximate translation invariance while convolution is "
        "equivariant rather than invariant.",
    ],
    "contradictory_pair": [
        "Dropout training approximates bagging by training models that share parameters "
        "rather than independent models.",
    ],
}


async def main(model_override: str = ""):
    import importlib
    import policy
    importlib.reload(policy)

    if model_override:
        os.environ["STAGE_DOC_GRADING_MODEL"] = model_override
        importlib.reload(policy)

    from claim_evaluator import evaluate_claims
    from model_router import ModelRouter

    model_name = model_override or os.getenv("STAGE_DOC_GRADING_MODEL", "groq:qwen/qwen3.8-27b")
    router = ModelRouter()

    y_true, y_pred = [], []
    times = []
    rows = []
    claim_statuses = Counter()

    print(f"Claim evaluator benchmark — model: {model_name}")
    print(f"Cases: {len(CASES)}")
    print("=" * 72)

    for cid, question, texts, expected, rationale in CASES:
        claims = CLAIMS[cid]
        t0 = time.perf_counter()
        try:
            ev = await evaluate_claims(
                router, question, texts, claims, answerable=True
            )
            pred = ev.verdict
        except Exception as exc:
            pred = "ERROR"
            ev = None
        dt = time.perf_counter() - t0
        times.append(dt)

        ok = pred == expected
        y_true.append(expected)
        y_pred.append(pred)

        per_claim = ""
        if ev is not None:
            per_claim = "; ".join(
                f"c{c.claim_index}={c.status}(q:{c.quote_verified})" for c in ev.claim_results
            )
            claim_statuses.update(c.status for c in ev.claim_results)
        status = "PASS" if ok else "** FAIL **"
        print(f"{cid:<38} exp={expected:<12} got={pred:<12} {status}")
        print(f"  rule={ev.rule if ev else 'ERR':<6} support={ev.support if ev else 0:.2f} "
              f"related={ev.related if ev else False}  {per_claim}  {dt:.1f}s")
        if not ok and ev is not None:
            print(f"  EXPLAIN: {' | '.join(ev.explain)}")
        if not ok and ev is None:
            print(f"  RATIONALE: {rationale}")
        rows.append((cid, expected, pred, ok, rationale, ev, dt))

    # ---- Metrics (same shape as evaluator_benchmark_v2) ----
    n = len(y_true)
    labels = ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
    cm = {t: Counter() for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    non_correct = [(t, p) for t, p in zip(y_true, y_pred) if t != "CORRECT"]
    false_correct = sum(1 for t, p in non_correct if p == "CORRECT") / max(1, len(non_correct))
    non_incorrect = [(t, p) for t, p in zip(y_true, y_pred) if t != "INCORRECT"]
    false_incorrect = sum(1 for t, p in non_incorrect if p == "INCORRECT") / max(1, len(non_incorrect))

    print("\n" + "=" * 72)
    print("CONFUSION (rows=true, cols=pred)")
    print(f"{'':<14}" + "".join(f"{c:>14}" for c in labels))
    for t in labels:
        print(f"{t:<14}" + "".join(f"{cm[t].get(c, 0):>14}" for c in labels))
    print("-" * 72)
    print(f"Routing accuracy        : {acc:.1%} ({sum(1 for t, p in zip(y_true, y_pred) if t == p)}/{n})")
    print(f"FALSE-CORRECT rate      : {false_correct:.1%}  <- hallucination risk (headline)")
    print(f"False-INCORRECT rate    : {false_incorrect:.1%}  (wasted web correction)")
    print(f"Claim status distribution: {dict(claim_statuses)}")

    fails = [(cid, exp, got) for cid, exp, got, ok, *_ in rows if not ok]
    if fails:
        print(f"\nFailures ({len(fails)}):")
        for cid, exp, got in fails:
            print(f"  {cid}: expected {exp}, got {got}")
    else:
        print("\nAll cases passed.")

    avg_ms = sum(times) / n * 1000
    p95_ms = sorted(times)[int(n * 0.95)] * 1000
    print(f"\nLatency: avg {avg_ms:.0f}ms, p95 {p95_ms:.0f}ms, total {sum(times):.1f}s")

    # ---- Captured rows (JSON) for offline comparison + audit ----
    import json
    out = {
        "model": model_name,
        "rows": [
            {
                "cid": cid, "expected": exp, "predicted": pred, "ok": ok,
                "rule": ev.rule if ev else None,
                "support": ev.support if ev else None,
                "related": bool(ev.related) if ev else None,
                "claims": [
                    {
                        "index": c.claim_index, "claim_text": c.claim_text,
                        "status": c.status,
                        "evidence_chunk_ids": c.evidence_chunk_ids,
                        "evidence_quote": c.evidence_quote,
                        "quote_verified": c.quote_verified,
                        "confidence": c.confidence, "reason": c.reason,
                    } for c in ev.claim_results
                ] if ev else [],
                "signals": ev.signals.to_dict() if ev else {},
                "explain": ev.explain if ev else [],
            }
            for cid, exp, pred, ok, _, ev, _dt in rows
        ],
    }
    dest = ROOT / "evaluation" / "results" / f"claim_evaluator_{re.sub(r'[^A-Za-z0-9]+', '_', model_name)}.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nCaptured: {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="groq:qwen/qwen3.8-27b")
    args = ap.parse_args()
    asyncio.run(main(model_override=args.model))