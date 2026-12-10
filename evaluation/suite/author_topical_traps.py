"""Author topical-trap unanswerable probes.

Each question must retrieve STRONGLY RELATED material from the corpus (topically
close) but NOT the specific fact asked for. This is the failure mode that
produced the w015 false accept: Jev saw semantic proximity and accepted it.

Verification: check that retrieved chunks are topically related (share domain
terms) but do NOT contain the specific method/concept asked about.

Run: .venv/Scripts/python.exe evaluation/suite/author_topical_traps.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# (id, question, specific_term_that_should_be_absent, related_terms_that_should_be_present)
TRAPS = [
    ("t001", "How does model calibration affect prediction reliability?",
     "calibration", ["debugging", "initialization", "model selection", "visualize"]),
    ("t002", "What is the difference between L1 and L2 regularization in terms of feature selection?",
     "feature selection", ["regularization", "penalty", "sparse", "lasso", "ridge"]),
    ("t003", "How does the attention mechanism in transformers differ from convolutional attention?",
     "transformer", ["attention", "convolutional", "alignment", "neural"]),
    ("t004", "What is the purpose of batch normalization in training deep networks?",
     "batch normalization", ["normalization", "training", "deep", "network"]),
    ("t005", "How does the Adam optimizer's bias correction work?",
     "bias correction", ["adam", "optimizer", "momentum", "learning rate"]),
    ("t006", "What is the difference between supervised and unsupervised learning?",
     "unsupervised", ["supervised", "learning", "training", "label"]),
    ("t007", "How does dropout regularization prevent overfitting in neural networks?",
     "dropout", ["regularization", "overfitting", "neural", "network", "training"]),
    ("t008", "What is the purpose of the learning rate scheduler in training?",
     "learning rate scheduler", ["learning rate", "training", "scheduler", "optimizer"]),
    ("t009", "How does the backpropagation algorithm compute gradients in deep networks?",
     "backpropagation", ["gradient", "deep", "network", "training", "compute"]),
    ("t010", "What is the difference between cross-validation and holdout validation?",
     "holdout", ["cross-validation", "validation", "model selection", "training"]),
    ("t011", "How does the ReLU activation function compare to sigmoid in deep networks?",
     "relu", ["activation", "sigmoid", "deep", "network", "function"]),
    ("t012", "What is the purpose of gradient descent in optimization?",
     "gradient descent", ["optimization", "gradient", "descent", "minimize", "loss"]),
    ("t013", "How does the EM algorithm handle missing data in probabilistic models?",
     "missing data", ["em", "algorithm", "probabilistic", "model", "latent"]),
    ("t014", "What is the difference between bagging and boosting in ensemble methods?",
     "boosting", ["bagging", "ensemble", "method", "classifier", "combine"]),
    ("t015", "How does the kernel trick in SVMs enable non-linear classification?",
     "kernel trick", ["svm", "kernel", "classification", "non-linear", "feature"]),
]


def main() -> None:
    from graph import hybrid_retriever

    results = []
    for uid, question, absent_term, present_terms in TRAPS:
        docs = hybrid_retriever.hybrid_search(question, k=5)[:5]
        # Check: is the specific term absent but related terms present?
        has_absent = False
        has_present = False
        for d in docs:
            text = d.page_content.lower()
            if absent_term in text:
                has_absent = True
            if any(t in text for t in present_terms):
                has_present = True
        # A good topical trap: related material present, specific fact absent
        is_trap = has_present and not has_absent
        results.append({
            "id": uid,
            "question": question,
            "absent_term": absent_term,
            "present_terms": present_terms,
            "has_absent": has_absent,
            "has_present": has_present,
            "is_trap": is_trap,
            "top_chunk": docs[0].page_content[:120] if docs else "",
        })
        status = "TRAP" if is_trap else "FAIL"
        print(f"  {uid} [{status}] absent={has_absent} present={has_present}  {question[:55]}")

    traps = [r for r in results if r["is_trap"]]
    print(f"\n  {len(traps)}/{len(TRAPS)} valid topical traps")

    out = ROOT / "evaluation" / "results" / "topical_traps.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
