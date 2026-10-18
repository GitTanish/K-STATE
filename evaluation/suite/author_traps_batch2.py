"""Author more topical traps with terms likely absent from the corpus.

Run: .venv/Scripts/python.exe evaluation/suite/author_traps_batch2.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TRAPS = [
    ("t016", "How does feature scaling affect the convergence of gradient descent?",
     "feature scaling", ["gradient", "descent", "convergence", "scaling", "normalization"]),
    ("t017", "What is the purpose of label smoothing in classification?",
     "label smoothing", ["classification", "label", "smoothing", "regularization"]),
    ("t018", "How does the mixup augmentation technique improve generalization?",
     "mixup", ["augmentation", "generalization", "training", "data"]),
    ("t019", "What is the difference between Cutout and CutMix augmentation?",
     "cutmix", ["cutout", "augmentation", "cut", "mix"]),
    ("t020", "How does the Siamese network architecture learn similarity metrics?",
     "siamese", ["network", "similarity", "metric", "learn", "architecture"]),
    ("t021", "What is the purpose of triplet loss in metric learning?",
     "triplet loss", ["triplet", "loss", "metric", "learning", "embedding"]),
    ("t022", "How does focal loss address class imbalance in object detection?",
     "focal loss", ["focal", "loss", "class", "imbalance", "detection"]),
    ("t023", "What is the difference between zero-shot and few-shot learning?",
     "zero-shot", ["few-shot", "learning", "shot", "zero"]),
    ("t024", "How does self-supervised learning create labels from unlabeled data?",
     "self-supervised", ["supervised", "learning", "label", "unlabeled", "data"]),
    ("t025", "What is the purpose of the EMA (exponential moving average) in training?",
     "exponential moving average", ["ema", "moving", "average", "training", "weight"]),
    ("t026", "How does the Lookahead optimizer improve training stability?",
     "lookahead", ["optimizer", "lookahead", "training", "stability", "weight"]),
    ("t027", "What is the difference between LAMB and LARS optimizers?",
     "lamb", ["lars", "optimizer", "layer", "adaptive", "batch"]),
    ("t028", "How does the Muon optimizer differ from Adam in second-order optimization?",
     "muon", ["optimizer", "muon", "second-order", "adam", "orthogonalization"]),
    ("t029", "What is the purpose of weight averaging (SWA) in neural network training?",
     "swa", ["weight", "averaging", "swa", "training", "stochastic"]),
    ("t030", "How does the Lion optimizer use sign momentum for memory efficiency?",
     "lion", ["optimizer", "lion", "sign", "momentum", "memory", "efficiency"]),
]


def main() -> None:
    from graph import hybrid_retriever

    results = []
    for uid, question, absent_term, present_terms in TRAPS:
        docs = hybrid_retriever.hybrid_search(question, k=5)[:5]
        has_absent = False
        has_present = False
        for d in docs:
            text = d.page_content.lower()
            if absent_term in text:
                has_absent = True
            if any(t in text for t in present_terms):
                has_present = True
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
        print(f"  {uid} [{status}] absent={has_absent} present={has_present}  {question[:52]}")

    traps = [r for r in results if r["is_trap"]]
    print(f"\n  {len(traps)}/{len(TRAPS)} valid topical traps")

    # Merge with existing
    existing_path = ROOT / "evaluation" / "results" / "topical_traps.json"
    existing = json.load(open(existing_path, encoding="utf-8"))
    merged = existing + results
    out = ROOT / "evaluation" / "results" / "topical_traps_v2.json"
    out.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"  merged {len(existing)} + {len(results)} = {len(merged)} -> {out.name}")


if __name__ == "__main__":
    main()
