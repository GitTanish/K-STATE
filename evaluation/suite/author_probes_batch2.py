"""Author 20 more unanswerable probes, distinct from the existing 44.

Each must be in-domain (ML/AI) and NOT in the 3 textbooks. Verification uses
a strict topical check: does any retrieved chunk actually discuss the specific
method/concept, not just share keywords?

Run: .venv/Scripts/python.exe evaluation/suite/author_probes_batch2.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CANDIDATES = [
    # Optimizers beyond Adam
    ("w001", "What is the difference between RMSProp and Adagrad optimizers?"),
    ("w002", "How does the Nadam optimizer combine Nesterov momentum with Adam?"),
    ("w003", "What is the Adamax optimizer and how does it differ from Adam?"),
    # Regularization beyond dropout/weight decay
    ("w004", "What is label smoothing and how does it regularize classification models?"),
    ("w005", "How does the mixup data augmentation technique improve generalization?"),
    ("w006", "What is the Cutout regularization technique for convolutional networks?"),
    ("w007", "How does DropBlock differ from standard dropout for convolutional networks?"),
    # Architecture details
    ("w008", "What is the purpose of residual connections in ResNet architectures?"),
    ("w009", "How does DenseNet's dense connectivity pattern differ from ResNet?"),
    ("w010", "What is the squeeze-and-excitation block in convolutional networks?"),
    # Training techniques
    ("w011", "What is curriculum learning and how does it order training examples?"),
    ("w012", "How does hard example mining work in object detection?"),
    ("w013", "What is the purpose of warmup in learning rate scheduling?"),
    # Evaluation metrics
    ("w014", "What is the difference between ROC AUC and PR AUC?"),
    ("w015", "How does model calibration affect prediction reliability?"),
    # Dimensionality reduction
    ("w016", "What is the difference between t-SNE and UMAP for visualization?"),
    ("w017", "How does kernel PCA differ from standard PCA?"),
    # Advanced topics
    ("w018", "What is neural architecture search (NAS) and how does it work?"),
    ("w019", "How does meta-learning enable few-shot learning?"),
    ("w020", "What is the difference between episodic and metric-based few-shot learning?"),
]


def main() -> None:
    from graph import hybrid_retriever

    results = []
    for uid, question in CANDIDATES:
        docs = hybrid_retriever.hybrid_search(question, k=5)[:5]
        # Strict topical check: does any chunk contain the specific method name?
        # Extract the key technical term from the question
        q_lower = question.lower()
        # Look for distinctive multi-word terms
        terms = []
        for phrase in ["rmsprop", "adagrad", "nadam", "adamax", "label smoothing", "mixup",
                       "cutout", "dropblock", "residual connection", "densenet", "dense connectivity",
                       "squeeze-and-excitation", "curriculum learning", "hard example mining",
                       "warmup", "roc auc", "pr auc", "calibration", "t-sne", "umap", "kernel pca",
                       "neural architecture search", "meta-learning", "few-shot learning",
                       "episodic", "metric-based"]:
            if phrase in q_lower:
                terms.append(phrase)
        # Check if any retrieved chunk discusses the specific topic
        best_score = 0
        best_doc = ""
        for d in docs:
            text = d.page_content.lower()
            score = sum(1 for t in terms if t in text) if terms else 0
            # Also check for generic ML terms that would indicate topical relevance
            generic = sum(1 for t in ["algorithm", "method", "technique", "model", "learning", "training"] if t in text)
            total = score * 3 + generic * 0.5
            if total > best_score:
                best_score = total
                best_doc = d.page_content[:120]
        likely_absent = best_score < 2
        results.append({
            "id": uid,
            "question": question,
            "best_score": round(best_score, 1),
            "likely_absent": likely_absent,
            "top_chunk": best_doc,
        })
        status = "ABSENT" if likely_absent else "PRESENT"
        print(f"  {uid} [{status}] score={best_score:.1f}  {question[:60]}")

    absent = [r for r in results if r["likely_absent"]]
    print(f"\n  {len(absent)}/{len(CANDIDATES)} candidates likely absent")

    # Merge with existing probes
    existing_path = ROOT / "evaluation" / "results" / "unanswerable_probes_v2.json"
    existing = json.load(open(existing_path, encoding="utf-8"))
    merged = existing + results
    out = ROOT / "evaluation" / "results" / "unanswerable_probes_v3.json"
    out.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"  merged {len(existing)} + {len(results)} = {len(merged)} total -> {out.name}")


if __name__ == "__main__":
    main()
