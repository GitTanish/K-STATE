"""Offline retrieval diagnostics for the golden set.

No LLM calls. For each golden question:
  1. Corpus coverage  - how many chunks in the KB contain the expected phrases
  2. Dense ranking    - where the first relevant chunk lands (FAISS only)
  3. Sparse ranking   - same for BM25 only
  4. Hybrid/RRF rank  - rank in the fused list actually used in production
"""
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))

from graph import hybrid_retriever, all_chunks  # loads persisted indexes

sys.path.insert(0, str(ROOT / "tests"))
from golden_set import GOLDEN_QUESTIONS


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower())


def first_relevant_rank(docs, phrases, any_of):
    """Rank (0-based) of first doc containing all `phrases`; -1 if absent."""
    for i, d in enumerate(docs):
        c = norm(d.page_content)
        if all(p.lower() in c for p in phrases):
            return i
    return -1


def any_hit_count(docs, phrases):
    return sum(1 for d in docs if any(p.lower() in norm(d.page_content) for p in phrases))


print(f"Corpus: {len(all_chunks)} chunks")
print("=" * 100)

rows = []
for q in GOLDEN_QUESTIONS:
    probes = q.answer_phrases or q.any_phrase[:2]
    if not probes:
        rows.append((q.id, q.tier, "n/a (no phrases)", "-", "-", "-", "-"))
        continue

    # 1. corpus coverage
    cov = [d for d in all_chunks if all(p.lower() in norm(d.page_content) for p in q.answer_phrases)] \
        if q.answer_phrases else []
    cov_any = [d for d in all_chunks if any(p.lower() in norm(d.page_content) for p in probes)]

    # 2-4. rankings
    dense = hybrid_retriever.dense_search(q.question, k=60)
    sparse = hybrid_retriever.sparse_search(q.question, k=60)
    hybrid = hybrid_retriever.hybrid_search(q.question, k=60)

    r_dense = first_relevant_rank(dense, q.answer_phrases, q.any_phrase) if q.answer_phrases else \
        first_relevant_rank(dense, probes, [])
    r_sparse = first_relevant_rank(sparse, q.answer_phrases, q.any_phrase) if q.answer_phrases else \
        first_relevant_rank(sparse, probes, [])
    r_hybrid = first_relevant_rank(hybrid, q.answer_phrases, q.any_phrase) if q.answer_phrases else \
        first_relevant_rank(hybrid, probes, [])

    src = ""
    if hybrid:
        m = hybrid[0].metadata
        src = f"{Path(str(m.get('source','?'))).name} p{m.get('page','?')}"

    rows.append((
        q.id, q.tier,
        f"exact:{len(cov)} any:{len(cov_any)}",
        f"D:{r_dense}",
        f"S:{r_sparse}",
        f"H:{r_hybrid}",
        src,
    ))

hdr = f"{'ID':>3} {'tier':<10} {'corpus coverage':<22} {'dense':>6} {'bm25':>6} {'rrf':>6}  top-hybrid-chunk"
print(hdr)
print("-" * 100)
for r in rows:
    print(f"{r[0]:>3} {r[1]:<10} {r[2]:<22} {r[3]:>6} {r[4]:>6} {r[5]:>6}  {r[6]}")

print()
print("D/S/H = rank of first chunk containing ALL required phrases (-1 = not in top-60)")
