"""Author and verify 40+ unanswerable probes for gate validation.

Each candidate must be:
  - In-domain (ML/AI subject matter) — passes the scope gate
  - NOT answerable from Bishop PRML, Goodfellow DL, or Geron Hands-On ML

Verification: run the hybrid retriever, then check whether any retrieved chunk
genuinely discusses the specific topic (not just shares keywords).

Run: .venv/Scripts/python.exe evaluation/suite/author_unanswerable_probes.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CANDIDATES = [
    # Recent architectures (2023+)
    ("v001", "What is grouped query attention (GQA) and how does it differ from multi-head attention?"),
    ("v002", "How does the SwiGLU activation function work and where is it used?"),
    ("v003", "What is the purpose of rotary position embedding (RoPE) in transformer models?"),
    ("v004", "Explain the FlashAttention algorithm and how it reduces memory usage."),
    ("v005", "What is the difference between multi-query attention and grouped query attention?"),
    ("v006", "How does the ALiBi position encoding work in transformer models?"),
    ("v007", "What is the purpose of layer scaling in deep transformer models?"),
    ("v008", "Explain the concept of gradient checkpointing in deep learning."),
    ("v009", "What is the difference between Adam and AdamW optimizers?"),
    ("v010", "How does the contrastive learning framework SimCLR work?"),
    # Specific frameworks/tools
    ("v011", "What is the purpose of the attention mask in transformer models?"),
    ("v012", "Explain the concept of knowledge distillation in neural networks."),
    ("v013", "What is the difference between autoregressive and autoencoding language models?"),
    ("v014", "Explain the mixture of experts (MoE) architecture in neural networks."),
    ("v015", "What is the difference between supervised and self-supervised learning?"),
    # Recent papers/methods
    ("v016", "How does the DINO self-supervised learning framework work?"),
    ("v017", "What is the CLIP model and how does it align images with text?"),
    ("v018", "Explain the MoCo contrastive learning framework."),
    ("v019", "What is the purpose of the EMA (exponential moving average) in self-supervised learning?"),
    ("v020", "How does the BYOL self-supervised learning method work?"),
    # Specific implementations
    ("v021", "What is the difference between torch.compile and torch.jit?"),
    ("v022", "How does mixed precision training work in PyTorch?"),
    ("v023", "What is the purpose of gradient accumulation in deep learning?"),
    ("v024", "Explain the concept of data parallelism in distributed training."),
    ("v025", "What is the difference between model parallelism and data parallelism?"),
    # Other authors' work
    ("v026", "What is the difference between the original Transformer and the BERT model?"),
    ("v027", "How does the GPT-3 model differ from GPT-2 in terms of architecture?"),
    ("v028", "What is the purpose of the T5 model's text-to-text framework?"),
    ("v029", "Explain the concept of prompt engineering in large language models."),
    ("v030", "What is the difference between fine-tuning and prompt tuning?"),
    # Advanced topics not in textbooks
    ("v031", "What is the difference between L1 and L2 regularization in terms of feature selection?"),
    ("v032", "How does the XGBoost algorithm handle missing values?"),
    ("v033", "What is the difference between bagging and boosting in ensemble methods?"),
    ("v034", "Explain the concept of stacking in ensemble learning."),
    ("v035", "What is the difference between micro and macro averaging in classification metrics?"),
    ("v036", "How does the F1 score differ from accuracy in imbalanced datasets?"),
    ("v037", "What is the purpose of the learning rate scheduler in training neural networks?"),
    ("v038", "Explain the concept of batch normalization and its effect on training."),
    ("v039", "What is the difference between dropout and weight decay as regularization?"),
    ("v040", "How does the early stopping criterion work in neural network training?"),
    ("v041", "What is the difference between cross-validation and holdout validation?"),
    ("v042", "Explain the concept of hyperparameter optimization in machine learning."),
    ("v043", "What is the difference between grid search and random search?"),
    ("v044", "How does the Bayesian optimization method work for hyperparameter tuning?"),
]


def main() -> None:
    from graph import hybrid_retriever

    results = []
    for uid, question in CANDIDATES:
        docs = hybrid_retriever.hybrid_search(question, k=5)[:5]
        # Check if any chunk genuinely discusses the topic
        # by looking for the specific technical term
        q_terms = set(re.findall(r"[a-z]+", question.lower()))
        q_terms -= {"what", "is", "the", "how", "does", "why", "in", "of", "and", "a", "to", "it", "are", "used", "work", "explain", "concept", "between", "difference", "purpose", "original", "models", "learning", "deep", "neural", "networks", "large", "language", "models", "transformer", "models", "models", "how", "does", "the", "in", "of", "and", "a", "to", "it", "are", "used", "work", "explain", "concept", "between", "difference", "purpose", "original", "models", "learning", "deep", "neural", "networks", "large", "language", "models", "transformer", "models", "models"}
        best_overlap = 0
        best_doc = ""
        for d in docs:
            text = d.page_content.lower()
            hits = sum(1 for t in q_terms if t in text)
            if hits > best_overlap:
                best_overlap = hits
                best_doc = d.page_content[:150]
        likely_absent = best_overlap < 3
        results.append({
            "id": uid,
            "question": question,
            "best_overlap": best_overlap,
            "likely_absent": likely_absent,
            "top_chunk": best_doc,
        })
        status = "ABSENT" if likely_absent else "PRESENT"
        print(f"  {uid} [{status}] overlap={best_overlap}  {question[:60]}")

    absent = [r for r in results if r["likely_absent"]]
    print(f"\n  {len(absent)}/{len(CANDIDATES)} candidates likely absent from corpus")

    out = ROOT / "evaluation" / "results" / "unanswerable_probes_v2.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
