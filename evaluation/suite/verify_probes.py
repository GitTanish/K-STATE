import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CANDIDATES = [
    ("u004", "Explain the concept of gradient checkpointing in deep learning."),
    ("u006", "How does rotary position embedding (RoPE) work in large language models?"),
    ("u007", "What is the difference between Adam and AdamW optimizers?"),
    ("u009", "What is the purpose of the attention mask in transformer models?"),
    ("u010", "How does the contrastive learning framework SimCLR work?"),
    ("u013", "What is the purpose of layer scaling in deep transformer models?"),
    ("u015", "What is the difference between supervised and self-supervised learning?"),
    ("u012", "Explain the concept of knowledge distillation in neural networks."),
    ("u011", "What is the difference between autoregressive and autoencoding language models?"),
    ("u008", "Explain the mixture of experts (MoE) architecture in neural networks."),
]


def main() -> None:
    from graph import hybrid_retriever

    for uid, question in CANDIDATES:
        docs = hybrid_retriever.hybrid_search(question, k=5)[:5]
        print("=" * 96)
        print(f"{uid}: {question}")
        for i, d in enumerate(docs):
            src = d.metadata.get("source", "?")
            page = d.metadata.get("page", -1) + 1
            text = d.page_content[:180].replace("\n", " ")
            print(f"  [{i}] {src} p{page}: {text}")
        print()


if __name__ == "__main__":
    main()
