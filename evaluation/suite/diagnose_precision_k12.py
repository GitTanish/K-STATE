"""Diagnose low Precision@12: what's filling the top-12 slots?"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
K = 12


def main() -> None:
    from graph import hybrid_retriever, all_chunks
    from retrieval import get_doc_hash

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    items = [q for q in data["questions"] if q["category"] != "unanswerable"]
    pos_by_hash = {get_doc_hash(d): i for i, d in enumerate(all_chunks)}

    total_slots = 0
    total_relevant = 0
    book_match_count = 0
    page_match_count = 0
    same_book_wrong_page = 0
    wrong_book = 0
    relevant_per_case = []

    for item in items:
        docs = hybrid_retriever.hybrid_search(item["question"], k=K)[:K]
        gold_pos = set(item.get("gold_chunk_pos", []))
        expected_book = item["expected_book"]
        acceptable_pages = set()
        for start, end in item.get("expected_page_ranges", []):
            for p in range(start, end + 1):
                acceptable_pages.add(p)

        case_relevant = 0
        for d in docs:
            total_slots += 1
            pos = pos_by_hash.get(get_doc_hash(d))
            src = str(d.metadata.get("source", ""))
            page = d.metadata.get("page", -1) + 1

            is_relevant = pos is not None and pos in gold_pos
            is_book_match = expected_book in src.lower()
            is_page_match = page in acceptable_pages

            if is_relevant:
                total_relevant += 1
                case_relevant += 1
            elif is_book_match and is_page_match:
                page_match_count += 1
            elif is_book_match:
                same_book_wrong_page += 1
                book_match_count += 1
            else:
                wrong_book += 1

        relevant_per_case.append((item["id"], case_relevant, len(gold_pos)))

    n = len(items)
    print(f"Precision@12 Diagnosis (k={K}, {n} cases)")
    print("=" * 60)
    print(f"  Total slots:      {total_slots}")
    print(f"  Relevant chunks:  {total_relevant}")
    print(f"  Precision@12:     {total_relevant/total_slots:.4f}")
    print()
    print("  Breakdown of non-relevant slots:")
    print(f"    Same book, wrong page:  {same_book_wrong_page} ({same_book_wrong_page/total_slots:.1%})")
    print(f"    Wrong book entirely:    {wrong_book} ({wrong_book/total_slots:.1%})")
    print(f"    Same book, right page:  {page_match_count} ({page_match_count/total_slots:.1%})")
    print()
    print(f"  Avg relevant per case: {total_relevant/n:.2f}")
    print(f"  Avg gold chunks per case: {sum(g for _, _, g in relevant_per_case)/n:.2f}")
    print()
    print("  Cases with 0 relevant in top-12:")
    for cid, rel, gold in relevant_per_case:
        if rel == 0:
            print(f"    {cid} (gold: {gold})")
    print()
    print("  Cases with <3 relevant in top-12:")
    for cid, rel, gold in relevant_per_case:
        if rel < 3:
            print(f"    {cid}: {rel}/{gold} gold chunks retrieved")


if __name__ == "__main__":
    main()
