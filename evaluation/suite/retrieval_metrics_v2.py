"""Offline retrieval scoring for books_v2 (evidence-only, no LLM calls).

Judging mirrors evaluation/suite/retrieval_metrics.py but adapts to the
production pymupdf_md index whose page metadata is non-functional (all
page=0): strong = verbatim evidence in chunk; weak = same-book chunk in
top-k. Adds chunk-grounded Recall@1/3/5/10 + MRR where an evidence hit is a
chunk whose 0-based position in all_chunks appears in the record's
gold_chunk_pos (from enrich_chunk_ids_v2.py). Records with gold_chunk_status
'unmatched' (PDF-text-layer damage) or 'unanswerable' are triaged, never
silently dropped.

Run: .venv/Scripts/python.exe evaluation/suite/retrieval_metrics_v2.py
"""
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"


def squash(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    from graph import hybrid_retriever, all_chunks
    from retrieval import get_doc_hash

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    items = [q for q in data["questions"] if q["category"] != "unanswerable"]
    chunks_sq = [(d, squash(d.page_content)) for d in all_chunks]
    # Map a candidate doc back to its 0-based position by content hash. The
    # persisted index order == all_chunks order, so position == gold_chunk_pos.
    pos_by_hash = {get_doc_hash(d): i for i, (d, _) in enumerate(chunks_sq)}

    matched = [q for q in items if q.get("gold_chunk_status") == "matched"]
    unmatched = [q for q in items if q.get("gold_chunk_status") != "matched"]

    K = 10
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    rr_sum = strong = n = 0
    chunk_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    chunk_rr_sum = chunk_n = 0
    per_cat: dict[str, Counter] = {}
    misses = []
    for item in items:
        needle = squash(item["expected_evidence"])[:120]
        docs = hybrid_retriever.hybrid_search(item["question"], k=K)[:K]
        judged = []
        gold_pos = set(item.get("gold_chunk_pos", []))
        chunk_found = False
        for d in docs:
            h = get_doc_hash(d)
            pos = pos_by_hash.get(h)
            if pos is not None and pos in gold_pos:
                chunk_found = True
            if needle and needle in squash(d.page_content):
                judged.append("strong")
                continue
            src = Path(str(d.metadata.get("source", ""))).stem.lower()
            judged.append("weak" if item["expected_book"] in src else None)
        first_any = next((i for i, j in enumerate(judged) if j), None)
        first_strong = next((i for i, j in enumerate(judged) if j == "strong"), None)
        for k in hits:
            if first_any is not None and first_any < k:
                hits[k] += 1
        if first_any is not None:
            rr_sum += 1.0 / (first_any + 1)
        if first_strong is not None:
            strong += 1
        else:
            misses.append(item["id"])
        n += 1
        st = per_cat.setdefault(item["category"], Counter())
        st["n"] += 1
        if first_any is not None and first_any < 5:
            st["hit5"] += 1
        if first_strong is not None:
            st["strong"] += 1

        # chunk-grounded scoring only for records with a gold chunk (matched)
        if item.get("gold_chunk_status") == "matched":
            chunk_n += 1
            first_chunk = next((i for i, d in enumerate(docs)
                                if pos_by_hash.get(get_doc_hash(d)) in gold_pos),
                               None)
            for k in chunk_hits:
                if first_chunk is not None and first_chunk < k:
                    chunk_hits[k] += 1
            if first_chunk is not None:
                chunk_rr_sum += 1.0 / (first_chunk + 1)

    print(f"books_v2 retrieval (hybrid RRF, k={K}, evidence-only)")
    print("=" * 60)
    print(f"  Weak same-book Recall@1  {hits[1]/n:.1%} ({hits[1]}/{n})")
    print(f"  Weak same-book Recall@3  {hits[3]/n:.1%} ({hits[3]}/{n})")
    print(f"  Weak same-book Recall@5  {hits[5]/n:.1%} ({hits[5]}/{n})")
    print(f"  Weak same-book MRR@10    {rr_sum/n:.3f}")
    print(f"  Strong-hit (verbatim)    {strong/n:.1%} ({strong}/{n})")
    print(f"  <- of {n} answerable cases")
    if unmatched:
        print("-" * 60)
        print(f"  Chunk-grounded scoring uses {chunk_n}/{n} cases with a gold ",
              "chunk")
        print("  (excluded, not dropped from report: "
              + ", ".join(q["id"] for q in unmatched) + ")")
    if chunk_n:
        print("=" * 60)
        print(f"  Chunk-grounded Recall@1  {chunk_hits[1]/chunk_n:.1%} "
              f"({chunk_hits[1]}/{chunk_n})")
        print(f"  Chunk-grounded Recall@3  {chunk_hits[3]/chunk_n:.1%} "
              f"({chunk_hits[3]}/{chunk_n})")
        print(f"  Chunk-grounded Recall@5  {chunk_hits[5]/chunk_n:.1%} "
              f"({chunk_hits[5]}/{chunk_n})")
        print(f"  Chunk-grounded Recall@10 {chunk_hits[10]/chunk_n:.1%} "
              f"({chunk_hits[10]}/{chunk_n})")
        print(f"  Chunk-grounded MRR@10    {chunk_rr_sum/chunk_n:.3f}")
    print("-" * 56)
    for cat, st in sorted(per_cat.items()):
        print(f"  {cat:<26} R@5 {st['hit5']}/{st['n']}  strong {st['strong']}/{st['n']}")
    if misses:
        print(f"\nNo-evidence-found cases (weak/strong triage): {', '.join(misses)}")
    if not chunk_hits[3]:
        print("NOTE: no chunk-grounded hits at R@3 - investigate!")


if __name__ == "__main__":
    main()