"""Create additional unanswerable probes for answerability-gate validation.

The current negative set is 6 cases (g077-g082). To validate the gate beyond that,
we need more in-domain questions whose answers are NOT in the 3 textbooks.

Strategy: author candidate questions that are clearly ML/AI (in-domain for the scope
gate) but whose specific content is not covered by Bishop PRML, Goodfellow DL, or
Geron Hands-On ML. Then verify absence by running the hybrid retriever and checking
that no retrieved chunk is topically relevant.

Run: .venv/Scripts/python.exe evaluation/suite/create_unanswerable_probes.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CANDIDATES = [
    ("u001", "What is the GELU activation function and why is it used in BERT?"),
    ("u002", "How does the learning rate warmup schedule work in the original Transformer?"),
    ("u003", "What is the difference between batch normalization and layer normalization?"),
    ("u004", "Explain the concept of gradient checkpointing in deep learning."),
    ("u005", "What is the SwiGLU activation function and where is it used?"),
    ("u006", "How does rotary position embedding (RoPE) work in large language models?"),
    ("u007", "What is the difference between Adam and AdamW optimizers?"),
    ("u008", "Explain the mixture of experts (MoE) architecture in neural networks."),
    ("u009", "What is the purpose of the attention mask in transformer models?"),
    ("u010", "How does the contrastive learning framework SimCLR work?"),
    ("u011", "What is the difference between autoregressive and autoencoding language models?"),
    ("u012", "Explain the concept of knowledge distillation in neural networks."),
    ("u013", "What is the purpose of layer scaling in deep transformer models?"),
    ("u014", "How does the FlashAttention algorithm reduce memory usage?"),
    ("u015", "What is the difference between supervised and self-supervised learning?"),
]


def main() -> None:
    from graph import hybrid_retriever

    results = []
    for uid, question in CANDIDATES:
        docs = hybrid_retriever.hybrid_search(question, k=10)[:10]
        # Check if any retrieved chunk is topically relevant
        # by looking for key content terms from the question
        q_terms = set(question.lower().replace("?", "").replace(".", "").split())
        q_terms -= {"what", "is", "the", "how", "does", "why", "in", "of", "and", "a", "to", "it", "are", "used", "work", "explain", "concept", "between", "difference", "purpose", "original", "models", "learning", "deep", "neural", "networks", "large", "language", "models", "transformer", "models", "models"}
        best_overlap = 0
        best_doc = ""
        for d in docs:
            text = d.page_content.lower()
            hits = sum(1 for t in q_terms if t in text)
            if hits > best_overlap:
                best_overlap = hits
                best_doc = d.page_content[:120]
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
        if not likely_absent:
            print(f"      top: {best_doc}")

    absent = [r for r in results if r["likely_absent"]]
    print(f"\n  {len(absent)}/{len(CANDIDATES)} candidates likely absent from corpus")

    out = ROOT / "evaluation" / "results" / "unanswerable_probes_candidates.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
