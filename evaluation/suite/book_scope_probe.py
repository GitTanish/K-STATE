"""Offline check: does scoping retrieval to the book a question names help?

Follows the refuted author-prefix probe. Prefixing every chunk with an author
token destroyed the BM25 channel (32/38 -> 0/38) because BM25's IDF depends on a
token being RARE, and we made it universal.

The defensible version uses the same information as a CONSTRAINT rather than as
text: if the question names an author, restrict candidates to that book. This is
a ranking-side change - it needs no re-bake, no re-embedding, and no fingerprint
update - and it is the recall-side fix that matches our evidence (ranking is
provably not the lever; R@10 0.973 changed no answers).

₹0. Same corpus, same live BM25, no writes.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"
BOOK_OF = {"bishop": "book1", "geron": "book2", "géron": "book2", "goodfellow": "book3"}
BOOK_LABEL = {"book1": "bishop", "book2": "geron", "book3": "goodfellow"}


def named_books(question: str) -> set[str]:
    q = question.lower()
    return {b for token, b in BOOK_OF.items() if token in q}


def main() -> None:
    from graph import all_chunks, hybrid_retriever
    from evidence_gate import content_tokens
    from retrieval import get_doc_hash

    manifest = json.loads((ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8"))
    dataset = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in dataset["questions"]}

    chunk_book = [
        next((b for b in BOOK_LABEL if b in str(c.metadata.get("source", ""))), None)
        for c in all_chunks
    ]
    hash_to_store: dict[str, str] = {}
    for i, doc in enumerate(all_chunks):
        sid = hybrid_retriever.vector_store.index_to_docstore_id.get(i)
        if sid:
            hash_to_store[str(get_doc_hash(doc))] = str(sid)

    gold: dict[str, set[str]] = {}
    for case in manifest["cases"]:
        ids = {
            str(a["chunk_id"])
            for fact in case["required_facts"]
            for a in (fact.get("gold_anchors") or [])
            if a.get("chunk_id")
        }
        gold[case["case_id"]] = ids

    # Sanity: the join must resolve before any number is interpreted.
    resolvable = {g for ids in gold.values() for g in ids} & set(hash_to_store.values())
    print(f"hash->store {len(hash_to_store)}  gold ids resolvable {len(resolvable)}"
          f"/{len({g for ids in gold.values() for g in ids})}")
    assert resolvable, "gold ids do not resolve - fix the join before reading results"
    print("join verified, interpreting results\n")

    bm25 = hybrid_retriever.bm25
    n_cases = len([c for c in manifest["cases"] if c["case_id"] in by_id and gold[c["case_id"]]])
    single = [c for c in manifest["cases"]
              if c["case_id"] in by_id and gold[c["case_id"]] and len(named_books(by_id[c["case_id"]]["question"])) == 1]
    multi = [c for c in manifest["cases"]
             if c["case_id"] in by_id and gold[c["case_id"]] and len(named_books(by_id[c["case_id"]]["question"])) > 1]
    none = [c for c in manifest["cases"]
            if c["case_id"] in by_id and gold[c["case_id"]] and not named_books(by_id[c["case_id"]]["question"])]
    print(f"cases with gold anchors: {n_cases}  single-book {len(single)}  multi-book {len(multi)}  unnamed {len(none)}")

    def hits(cases: list[dict[str, Any]], scope: bool, depth: int = 30) -> dict[str, int]:
        out: dict[str, int] = {}
        for case in cases:
            cid = case["case_id"]
            q = by_id[cid]["question"]
            scores = bm25.get_scores(sorted(content_tokens(q)))
            order = scores.argsort()[::-1]
            if scope:
                books = named_books(q)
                if books:
                    order = [i for i in order if chunk_book[int(i)] in books]
                    if not order:                      # fall back if the filter empties
                        order = scores.argsort()[::-1]
            ids = {hash_to_store.get(str(get_doc_hash(all_chunks[int(i)]))) for i in order[:depth]}
            out[cid] = 1 if (gold[cid] & ids) else 0
        return out

    results: dict[str, Any] = {}
    for label, cases, scope in (
        ("single-book, unscoped", single, False),
        ("single-book, AUTHOR-SCOPED", single, True),
        ("multi-book, unscoped", multi, False),
        ("multi-book, AUTHOR-SCOPED", multi, True),
        ("unnamed, unscoped", none, False),
    ):
        if not cases:
            continue
        h = hits(cases, scope)
        results[label] = {"n": len(cases), "found": sum(h.values())}
        print(f"  {label:32} gold anchor in top-30: {sum(h.values()):3}/{len(cases)}")

    un = hits(single, False)
    sc = hits(single, True)
    gained = [c for c in un if un[c] == 0 and sc[c] == 1]
    lost = [c for c in un if un[c] == 1 and sc[c] == 0]
    print(f"\n  single-book scoping: gained {len(gained)} {gained}  lost {len(lost)} {lost}  net {len(gained)-len(lost):+d}")

    (RESULTS / "book_scope_probe_2026-09-27.json").write_text(json.dumps({
        "probe": "book_scope_bm25",
        "cost": "zero - no re-bake, no re-embedding, index untouched",
        "join": {"hash_to_store": len(hash_to_store), "gold_resolvable": len(resolvable)},
        "case_split": {"single": len(single), "multi": len(multi), "unnamed": len(none)},
        "results": results,
        "single_book": {"gained": gained, "lost": lost},
    }, indent=2), encoding="utf-8")
    print("\nwrote book_scope_probe_2026-09-27.json")


if __name__ == "__main__":
    main()
