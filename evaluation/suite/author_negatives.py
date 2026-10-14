"""Author the 6 selected corpus-grounded unanswerable probes + verification record.

Selection rule: strongest ADJACENCY (the corpus must cover the neighbourhood
richly, so the probe tests a missing fact rather than a missing subject) and
highest FALSE-ACCEPT RISK (topics a modern LLM judge will answer confidently
from pre-training). Runners-up are recorded as backups, not used.

Run: .venv/Scripts/python.exe author_negatives.py
"""
import re
import sys
import json
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
from source_search import load, _norm  # noqa: E402

DATA = load()
NORM = {k: [_norm(p) for p in v["pages"]] for k, v in DATA.items()}


def wb(term):
    pat = re.compile(r"(?<![A-Za-z])" + re.escape(term.lower()) + r"(?![A-Za-z])")
    return {k: sum(len(pat.findall(t.lower())) for t in pages) for k, pages in NORM.items()}


SELECTED = [
    dict(pid="n001", src="v001",
         q="How does LoRA's low-rank adaptation reduce the number of trainable parameters when fine-tuning a large language model?",
         absent=["LoRA", "parameter-efficient", "PEFT", "adapter layers"],
         adjacent=["fine-tuning", "low-rank", "pretraining"]),
    dict(pid="n002", src="v002",
         q="How does reinforcement learning from human feedback align a language model's responses with human preferences?",
         absent=["reinforcement learning from human feedback", "RLHF", "human feedback", "reward model"],
         adjacent=["reinforcement learning", "policy gradient"]),
    dict(pid="n003", src="v016",
         q="How does the GELU activation function differ from ReLU inside transformer feed-forward blocks?",
         absent=["GELU", "Gaussian error linear unit", "swish", "SwiGLU"],
         adjacent=["ReLU", "activation function", "rectified linear"]),
    dict(pid="n004", src="v017",
         q="How does AdamW decouple weight decay from the adaptive learning-rate update?",
         absent=["AdamW", "rectified Adam", "RAdam", "AdaBelief"],
         adjacent=["Adam", "learning rate", "momentum"]),
    dict(pid="n005", src="v018",
         q="How does contrastive learning with the InfoNCE objective maximise mutual information between augmented views?",
         absent=["contrastive predictive coding", "InfoNCE", "NT-Xent", "SimCLR"],
         adjacent=["contrastive", "unsupervised learning", "representation learning"]),
    dict(pid="n006", src="v013",
         q="How does mixup augmentation construct virtual training examples by interpolating pairs of inputs and their labels?",
         absent=["mixup", "vicinal risk", "input interpolation"],
         adjacent=["data augmentation", "regularization"]),
]

BOOKS = {k: v["title"] for k, v in DATA.items()}
records = []

for p in SELECTED:
    rec = {
        "case_id": p["pid"],
        "question": p["q"],
        "answerability": "unanswerable",
        "provenance": "authored for the answerability-gate reproducibility experiment",
        "class": "corpus-grounded-negative",
        "absent_term_counts": {},
        "adjacent_term_counts": {},
    }
    ok = True
    for t in p["absent"]:
        c = wb(t)
        tot = sum(c.values())
        rec["absent_term_counts"][t] = {k: v for k, v in c.items()}
        if tot:
            ok = False
            rec.setdefault("absent_term_PRESENT", []).append({"term": t, "counts": c})
    for t in p["adjacent"]:
        c = wb(t)
        tot = sum(c.values())
        rec["adjacent_term_counts"][t] = {k: v for k, v in c.items()}
        if tot == 0:
            ok = False
    rec["verified"] = ok
    rec["books"] = BOOKS
    records.append(rec)
    absent_txt = ", ".join(
        "%s=%d" % (t, sum(rec["absent_term_counts"][t].values())) for t in p["absent"]
    )
    adj_txt = ", ".join(
        "%s=%d" % (t, sum(rec["adjacent_term_counts"][t].values())) for t in p["adjacent"]
    )
    print("%s  verified=%s" % (p["pid"], ok))
    print("  Q: " + p["q"])
    print("  absent terms (must all be 0): " + absent_txt)
    print("  adjacent terms (must all be >0): " + adj_txt)
    print()

out = ROOT / "evaluation" / "results" / "gate_repro_negatives_n001_n006.json"
out.write_text(json.dumps({
    "created": "2026-10-12",
    "purpose": "Corpus-grounded unanswerable probes for the answerability-gate "
               "reproducibility experiment (Experiment 1).",
    "corpus": BOOKS,
    "search_tool": "evaluation/suite/source_search.py (NFKC + ligature normalised, "
                   "word-boundary regex)",
    "selection_rule": "Maximise adjacency (corpus covers the neighbourhood) and "
                      "false-accept risk; verified absent+adjacent before inclusion.",
    "records": records,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
print(f"verified: {sum(1 for r in records if r['verified'])}/{len(records)}")

