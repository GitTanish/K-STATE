import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

probes = json.load(open(ROOT / "evaluation" / "results" / "unanswerable_probes_v2.json", encoding="utf-8"))
absent = [p for p in probes if p["likely_absent"]]

from graph import hybrid_retriever

print(f"Verifying {len(absent)} absent candidates\n")
for p in absent:
    docs = hybrid_retriever.hybrid_search(p["question"], k=3)[:3]
    print("=" * 90)
    print(f"{p['id']}: {p['question'][:80]}")
    for i, d in enumerate(docs):
        src = d.metadata.get("source", "?")
        text = d.page_content[:130].replace("\n", " ")
        print(f"  [{i}] {src}: {text}")
    print()
