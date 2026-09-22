"""Evaluator benchmark v2 — corpus-derived + structured injection cases.

Extends evaluator_quality.py with real evidence strings from books_v2 and
curated scenarios testing the exact failure modes CRAG must route:
  - Clearly relevant -> CORRECT
  - Clearly irrelevant -> INCORRECT
  - Partial / related-but-insufficient -> AMBIGUOUS
  - Multi-chunk / distractor-surrounded -> CORRECT (blending test)
  - Adversarial plausible -> INCORRECT (distractor rule test)
  - Tangential vocabulary overlap -> AMBIGUOUS or INCORRECT

Run: .venv\Scripts\python.exe -B -X utf8 evaluation\suite\evaluator_benchmark_v2.py
      --model groq:qwen/qwen3.8-27b   (default)
      --model opencode:x-preview-f-free  (free test tier)

Output: evaluation/results/evaluator_benchmark_v2_output.txt
"""
import asyncio
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Evidence strings: verbatim spans from books_v2.json (PDF-verified)
# or realistic corpus-like text for related-but-insufficient cases.
# ---------------------------------------------------------------------------
EVID_CORRECT_GD       = ("One simple choice of error function, which is widely used, is "
                         "given by the sum of the squares of the errors between the predictions")
EVID_CORRECT_BN       = ("Batch normalization is one of the most useful architectural "
                         "innovations of recent years. It normalizes the activation of a "
                         "given layer to have zero mean and unit variance during training.")
EVID_CORRECT_DROPOUT  = ("Dropout training is not quite the same as bagging training. In the "
                         "case of bagging, the models are all independent. In the case of "
                         "dropout, the models share parameters.")
EVID_CORRECT_MAP      = ("MAP Bayesian inference with a Gaussian prior on the weights thus "
                         "corresponds to weight decay.")
EVID_CORRECT_NFL      = ("Averaged over all possible data generating distributions, every "
                         "classification algorithm has the same error rate.")
EVID_CORRECT_POOLING  = ("Pooling helps to make the representation become approximately "
                         "invariant to small translations of the input, while convolution "
                         "itself is equivariant rather than invariant.")
EVID_CORRECT_STUDENT  = ("This distribution arises when estimating an unknown mean of a "
                         "Gaussian distribution when the sample size is small. Student's "
                         "t-distribution is less sensitive than the Gaussian to the presence "
                         "of a few data points which are outliers.")
EVID_CORRECT_SPARSE   = ("This does not affect the runtime of forward propagation — it is "
                         "still O(k × n) — but it does further reduce the storage requirements "
                         "of the model to k parameters per layer instead of n × m.")
EVID_PARTIAL_BN       = ("Batch normalization applies a normalization step that re-centers "
                         "and re-scales each hidden unit's activation. The technique adds "
                         "trainable parameters beta and gamma to allow the normalized output "
                         "to be scaled and shifted.")
EVID_IRRELEVANT_BIAS  = ("Bias and variance are in tension: simple models have high bias "
                         "and low variance; complex models have low bias and high variance. "
                         "The total error decomposes into bias squared plus variance plus "
                         "irreducible noise.")
EVID_IRRELEVANT_GD    = ("Gradient descent is an iterative optimization algorithm that "
                         "minimizes a loss function by updating parameters in the direction "
                         "of the negative gradient. The learning rate controls step size.")

# Realistic "related but insufficient" — about BN, not layer-norm
RELATED_BN_FOR_LAYERNORM = (
    "Batch normalization applies a normalization step that re-centers and "
    "re-scales each hidden unit's activation, reducing internal covariate "
    "shift. The technique adds trainable parameters beta and gamma to allow "
    "the normalized output to be scaled and shifted after the re-centering."
)

# Realistic "related but insufficient" — boosting chapter, not XGBoost
RELATED_BOOSTING_FOR_XGBOOST = (
    "Gradient Boosting works by sequentially adding predictors to an ensemble, "
    "each one correcting its predecessor. The method fits new trees to the "
    "negative gradients of the loss function, trading bias reduction for "
    "variance through shrinkage and early stopping."
)

IRRELEVANT_COOKING = ("Preheat the oven to 180 degrees Celsius. Sift the flour "
                      "with baking powder, then fold in melted butter and whisked "
                      "eggs until the batter is smooth. Bake for twenty five minutes.")
IRRELEVANT_SPORTS  = ("The championship final ended in a dramatic penalty "
                      "shootout after extra time. The goalkeeper saved two kicks "
                      "and the winning team lifted the trophy.")

# ---------------------------------------------------------------------------
# Case definitions: (case_id, question, list_of_chunk_texts, expected_verdict, rationale)
# ---------------------------------------------------------------------------
CASES = [
    # ---- INHERITED (from evaluator_quality.py, structural regression) ----
    ("inherited_clean_correct",
     "How does gradient descent minimize a loss function?",
     [EVID_CORRECT_GD, IRRELEVANT_COOKING], "CORRECT",
     "Clean relevant + irrelevant mix; max-score chunk clearly answers"),

    ("inherited_all_good",
     "Explain momentum in gradient descent.",
     [EVID_CORRECT_GD], "CORRECT",
     "Single good chunk; direct answer present"),

    ("inherited_empty_retrieval",
     "What is backpropagation?", [], "INCORRECT",
     "No documents at all → must fail-closed to INCORRECT"),

    ("inherited_total_mismatch",
     "How does gradient descent work?",
     [IRRELEVANT_COOKING, IRRELEVANT_SPORTS], "INCORRECT",
     "Zero relevant chunks → INCORRECT"),

    ("inherited_adversarial",
     "How does gradient descent minimize a loss function?",
     [EVID_IRRELEVANT_BIAS], "INCORRECT",
     "Bias-variance tradeoff mentions 'bias' and 'variance' but does not "
     "explain how GD minimizes a loss function → IRRELEVANT per distractor "
     "rule (different concept than asked)"),

    ("inherited_partial_plateau",
     "Why does training stall on flat loss regions?",
     [EVID_IRRELEVANT_BIAS, IRRELEVANT_SPORTS], "AMBIGUOUS",
     "Bias-variance is related to model selection, not plateaus; sports is "
     "totally irrelevant → blended score should fall in AMBIGUOUS band"),

    ("inherited_mixed_majority",
     "What controls the step size in gradient descent?",
     [IRRELEVANT_COOKING, EVID_CORRECT_GD, IRRELEVANT_SPORTS], "CORRECT",
     "Cooking + sports are irrelevant; good chunk answers directly → CORRECT"),

    ("inherited_tangential",
     "How does gradient descent handle saddle points?",
     [EVID_IRRELEVANT_BIAS, EVID_IRRELEVANT_GD], "AMBIGUOUS",
     "GD chunk is about general GD not saddle points; bias-variance is "
     "tangential; neither directly answers the saddle-point question"),

    # ---- NEW: Corpus-derived CORRECT cases (one chunk each) ----
    ("correct_bn_question",
     "What problem does batch normalization solve and how?",
     [EVID_CORRECT_BN], "CORRECT",
     "Directly describes BN reducing internal covariate shift"),

    ("correct_dropout_question",
     "How does dropout approximate bagging?",
     [EVID_CORRECT_DROPOUT], "CORRECT",
     "Directly states dropout's relationship to bagging"),

    ("correct_map_question",
     "How does MAP estimation connect priors to regularization?",
     [EVID_CORRECT_MAP], "CORRECT",
     "States the MAP-gaussian-weight-decay connection directly"),

    ("correct_pooling_question",
     "What does pooling add to a CNN that convolution does not?",
     [EVID_CORRECT_POOLING], "CORRECT",
     "Contrasts pooling invariance vs convolution equivariance"),

    ("correct_student_t_question",
     "Why is Student's t-distribution robust to outliers?",
     [EVID_CORRECT_STUDENT], "CORRECT",
     "Explains longer tails and reduced sensitivity"),

    ("correct_nfl_question",
     "What does the no-free-lunch theorem state?",
     [EVID_CORRECT_NFL], "CORRECT",
     "Directly states the NFL theorem"),

    # ---- NEW: Multi-chunk CORRECT (two complementary spans) ----
    ("multihop_map_regularization",
     "How does MAP estimation connect priors to regularization?",
     [EVID_CORRECT_MAP, EVID_IRRELEVANT_BIAS], "CORRECT",
     "MAP chunk answers directly; bias-variance is tangential background "
     "but max_score chunk dominates blended score"),

    ("multihop_nfl_modelselection",
     "How does the no-free-lunch theorem relate to model selection?",
     [EVID_CORRECT_NFL, EVID_IRRELEVANT_BIAS], "CORRECT",
     "NFL chunk answers directly; bias-variance chunk is tangential context"),

    # ---- NEW: Surrounded by distractors ----
    ("surrounded_by_cooking",
     "How does dropout approximate bagging?",
     [IRRELEVANT_COOKING, IRRELEVANT_SPORTS, EVID_IRRELEVANT_BIAS,
      EVID_IRRELEVANT_GD, EVID_CORRECT_DROPOUT], "CORRECT",
     "Four irrelevant + one correct → blending must still surface CORRECT"),

    ("surrounded_by_mismatch",
     "What does pooling add to a CNN that convolution does not?",
     [IRRELEVANT_COOKING, IRRELEVANT_SPORTS, EVID_IRRELEVANT_GD,
      EVID_CORRECT_BN, EVID_CORRECT_POOLING], "CORRECT",
     "BN is PARTIAL (same domain, not answering), Pooling answers; "
     "rest are irrelevant → still CORRECT"),

    # ---- NEW: Related-but-insufficient (AMBIGUOUS) ----
    ("related_bn_for_layernorm",
     "How does layer normalization differ from batch normalization?",
     [RELATED_BN_FOR_LAYERNORM], "AMBIGUOUS",
     "BN text is about the right topic but does NOT mention layer-norm → "
     "PARTIAL/TANGENTIAL; blended score should yield AMBIGUOUS, not CORRECT"),

    ("related_boosting_for_xgboost",
     "How does XGBoost's early-stopping rounds parameter work?",
     [RELATED_BOOSTING_FOR_XGBOOST], "AMBIGUOUS",
     "Gradient boosting text is related but doesn't mention XGBoost → "
     "should NOT be routed as CORRECT"),

    ("related_sparse_for_conv",
     "What does pooling add to a CNN that convolution does not?",
     [EVID_CORRECT_SPARSE], "AMBIGUOUS",
     "Sparse connectivity text is about conv efficiency, NOT pooling → "
     "TANGENTIAL at best; evaluator must not confuse 'same chapter' with "
     "'answers the question'"),

    # ---- NEW: Adversarial plausible → INCORRECT ----
    ("adversarial_bias_for_gd",
     "How does gradient descent minimize a loss function?",
     [EVID_IRRELEVANT_BIAS], "INCORRECT",
     "Bias-variance sounds technical and ML-related but does NOT explain "
     "gradient descent → must be INCORRECT, not AMBIGUOUS"),

    ("adversarial_bn_for_student_t",
     "Why is Student's t-distribution robust to outliers?",
     [EVID_CORRECT_BN], "INCORRECT",
     "Batch normalization is technical ML text but totally unrelated to "
     "Student's t-distribution → must not be scored as relevant"),

    # ---- NEW: Tangential vocabulary overlap ----
    ("tangential_gd_for_nfl",
     "What does the no-free-lunch theorem state?",
     [EVID_IRRELEVANT_GD], "AMBIGUOUS",
     "GD chunk mentions 'optimization' and 'loss function' — related "
     "vocabulary but does NOT state the NFL theorem → TANGENTIAL"),

    ("tangential_bias_for_pooling",
     "What does pooling add to a CNN?",
     [EVID_IRRELEVANT_BIAS], "AMBIGUOUS",
     "Bias-variance mentions 'variance' (pooling reduces variance in "
     "predictions) but the text is about model complexity, not spatial "
     "pooling → should be TANGENTIAL at best"),

    # ---- NEW: Dual contradictory pair → INCORRECT ----
    ("contradictory_pair",
     "How does dropout approximate bagging?",
     [EVID_IRRELEVANT_BIAS, IRRELEVANT_COOKING], "INCORRECT",
     "Neither chunk is about dropout or bagging → INCORRECT"),
]


async def main(model_override: str = ""):
    import importlib
    import policy
    importlib.reload(policy)

    if model_override:
        os.environ["STAGE_DOC_GRADING_MODEL"] = model_override
        importlib.reload(policy)

    from langchain_core.documents import Document
    from graph import eval_each_doc_node
    from unittest.mock import MagicMock

    model_name = model_override or os.getenv("STAGE_DOC_GRADING_MODEL", "groq:qwen/qwen3.8-27b")

    y_true, y_pred = [], []
    times = []
    rows = []

    print(f"Evaluator benchmark v2 — model: {model_name}")
    print(f"Cases: {len(CASES)}")
    print("=" * 72)

    for cid, question, texts, expected, rationale in CASES:
        state = {
            "question": question,
            "docs": [Document(page_content=t) for t in texts],
            "upper_th": 0.7,
            "lower_th": 0.1,
        }

        t0 = time.perf_counter()
        try:
            res = await eval_each_doc_node(state, MagicMock())
            pred = res["verdict"]
        except Exception as exc:
            pred = "ERROR"
            res = {"doc_scores": [], "verdict": "ERROR", "reason": str(exc)}
        dt = time.perf_counter() - t0
        times.append(dt)

        ok = pred == expected
        y_true.append(expected)
        y_pred.append(pred)
        scores = [f"{s:.2f}" for s in res.get("doc_scores", [])]
        blended = res.get("retrieval_confidence", None)
        cert = res.get("grader_certainty", None)

        status = "PASS" if ok else "** FAIL **"
        print(f"{cid:<38} exp={expected:<12} got={pred:<12} {status}")
        print(f"  scores={scores}  blended={blended}  certainty={cert}  {dt:.1f}s")
        if not ok:
            print(f"  RATIONALE: {rationale}")
        rows.append((cid, expected, pred, ok, rationale, blended, cert, dt))

    # ---- Metrics ----
    n = len(y_true)
    labels = ["CORRECT", "AMBIGUOUS", "INCORRECT"]
    cm = {t: Counter() for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in cm and p in cm[t]:
            cm[t][p] += 1
        elif t in cm:
            cm[t][p] = cm[t].get(p, 0) + 1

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

    # Category breakdown
    fails = [(cid, exp, got, rat) for cid, exp, got, ok, rat, *_ in rows if not ok]
    if fails:
        print(f"\nFailures ({len(fails)}):")
        for cid, exp, got, rat in fails:
            print(f"  {cid}: expected {exp}, got {got}")
            print(f"    {rat}")
    else:
        print("\nAll cases passed.")

    avg_ms = sum(times) / n * 1000
    p95_ms = sorted(times)[int(n * 0.95)] * 1000
    print(f"\nLatency: avg {avg_ms:.0f}ms, p95 {p95_ms:.0f}ms, total {sum(times):.1f}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="groq:qwen/qwen3.8-27b")
    args = ap.parse_args()
    asyncio.run(main(model_override=args.model))
