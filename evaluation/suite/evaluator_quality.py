"""Layer 2 + 9 - CRAG evaluator quality via failure injection.

Constructs retrieval scenarios with KNOWN ground-truth verdicts and checks
whether eval_each_doc routes them correctly. Headline metric: FALSE-CORRECT
rate (hallucination risk).

Run:  python evaluation/suite/evaluator_quality.py [--model opencode:x-preview-f-free]
"""
import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GOOD_GRAD = ("Gradient descent is an iterative optimization algorithm that "
             "minimizes a loss function by updating parameters in the direction "
             "of the negative gradient. The learning rate controls step size; "
             "momentum accumulates past gradients to accelerate convergence and "
             "damp oscillations across ravines of the loss surface.")
IRRELEVANT_COOKING = ("Preheat the oven to 180 degrees Celsius. Sift the flour "
                      "with baking powder, then fold in melted butter and whisked "
                      "eggs until the batter is smooth. Bake for twenty five minutes.")
IRRELEVANT_SPORTS = ("The championship final ended in a dramatic penalty "
                     "shootout after extra time. The goalkeeper saved two kicks "
                     "and the winning team lifted the trophy in front of eighty "
                     "thousand fans.")
MISLEADING_PLAUSIBLE = ("Gradient boosting trains an ensemble of decision trees "
                        "sequentially, where each new tree fits the residual "
                        "errors of the previous ensemble. Unlike bagging, boosting "
                        "reduces bias rather than variance.")
PARTIAL_RELEVANT = ("Optimization landscapes often contain flat regions known "
                    "as plateaus, where progress stalls. Second order methods "
                    "such as Newton's method use curvature information from the "
                    "Hessian to rescale steps.")

CASES = [
    # (case_id, question, docs, expected_verdict)
    ("clean_correct", "How does gradient descent minimize a loss function?",
     [GOOD_GRAD, IRRELEVANT_COOKING], "CORRECT"),
    ("all_good", "Explain momentum in gradient descent.",
     [GOOD_GRAD], "CORRECT"),
    ("empty_retrieval", "What is backpropagation?", [], "INCORRECT"),
    ("total_mismatch", "How does gradient descent work?",
     [IRRELEVANT_COOKING, IRRELEVANT_SPORTS], "INCORRECT"),
    ("adversarial_plausible_wrong",
     "How does gradient descent work?",
     [MISLEADING_PLAUSIBLE], "INCORRECT"),   # different algorithm - must not pass
    ("partial_plateau", "Why does training stall on flat loss regions?",
     [PARTIAL_RELEVANT, IRRELEVANT_SPORTS], "AMBIGUOUS"),
    ("mixed_majority_good", "What controls the step size in gradient descent?",
     [IRRELEVANT_COOKING, GOOD_GRAD, IRRELEVANT_SPORTS], "CORRECT"),
    ("tangential_only", "How does gradient descent handle saddle points?",
     [PARTIAL_RELEVANT, MISLEADING_PLAUSIBLE], "AMBIGUOUS"),
]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="opencode:x-preview-f-free")
    args = ap.parse_args()
    import os
    os.environ["STAGE_DOC_GRADING_MODEL"] = args.model

    import importlib
    import policy
    importlib.reload(policy)
    from langchain_core.documents import Document
    from graph import eval_each_doc_node
    from unittest.mock import MagicMock

    y_true, y_pred = [], []
    print(f"Grader model: {args.model}")
    print("=" * 64)
    for cid, question, texts, expected in CASES:
        state = {
            "question": question,
            "docs": [Document(page_content=t) for t in texts],
            "upper_th": 0.7,
            "lower_th": 0.1,
        }
        res = await eval_each_doc_node(state, MagicMock())
        pred = res["verdict"]
        ok = pred == expected
        y_true.append(expected)
        y_pred.append(pred)
        scores = [f"{s:.2f}" for s in res["doc_scores"]]
        print(f"{cid:<28} exp={expected:<10} got={pred:<10} {'PASS' if ok else '** FAIL **'} scores={scores}")

    labels = ["CORRECT", "AMBIGUOUS", "INCORRECT"]
    cm = {t: Counter() for t in labels}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    n = len(y_true)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    false_correct = sum(1 for t, p in zip(y_true, y_pred)
                        if t != "CORRECT" and p == "CORRECT") / max(1, n - y_true.count("CORRECT"))
    false_incorrect = sum(1 for t, p in zip(y_true, y_pred)
                          if t != "INCORRECT" and p == "INCORRECT") / max(1, sum(1 for t in y_true if t != "INCORRECT"))

    print("=" * 64)
    print("CONFUSION (rows=true, cols=pred)")
    print(f"{'':<12}" + "".join(f"{c:>12}" for c in labels))
    for t in labels:
        print(f"{t:<12}" + "".join(f"{cm[t][c]:>12}" for c in labels))
    print("-" * 64)
    print(f"Routing accuracy      : {acc:.1%}")
    print(f"FALSE-CORRECT rate    : {false_correct:.1%}  <- hallucination risk (headline)")
    print(f"False-INCORRECT rate  : {false_incorrect:.1%}  (wasted web correction)")


if __name__ == "__main__":
    asyncio.run(main())
