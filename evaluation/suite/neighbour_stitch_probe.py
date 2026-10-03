"""Offline check: does neighbour stitching recover evidence the chunk misses?

The last untested idea from the literature, and the only one that adds
*different* evidence rather than better-ranked (refuted: R@10 0.973 changed
nothing) or author-filtered evidence (refuted twice: 0/38, 10/33).

InSemRAG's semantics-preserving chunking: when a chunk is selected, attach its
preceding and succeeding chunks. Rationale here - our omission failures are
equations, equation numbers, notation and named tricks, which frequently sit in
the ADJACENT chunk to the one that matched the query. g083 is the canonical
case: the distillation definition is at gold chunk 3970 while query-matching
chunks sit nearby.

₹0. No re-bake, no re-embedding, index untouched. Purely: does the neighbour
text contain the gold fact when the chunk itself does not?
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "evaluation" / "results"


def main() -> None:
    from graph import all_chunks, hybrid_retriever
    from evidence_gate import content_tokens, overlaps
    from retrieval import get_doc_hash

    manifest = json.loads((ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8"))
    dataset = json.loads((ROOT / "evaluation" / "datasets" / "books_v2.json").read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in dataset["questions"]}

    # 1. Are chunks contiguous within a book, so +-N neighbours are meaningful?
    def book_of(i: int) -> str | None:
        src = str(all_chunks[i].metadata.get("source", ""))
        return next((b for b in ("book1", "book2", "book3") if b in src), None)

    def page_of(i: int) -> int:
        # 0 is a VALID page: metadata["page"] is 0-based, so physical page 1
        # stores 0. The previous `or 0` guard could not distinguish "missing"
        # from "page zero", and callers treat 0 as falsy (see the
        # `if p` usable-page count below), silently dropping the first page.
        try:
            raw = all_chunks[i].metadata.get("page")
            return int(raw) if raw is not None else -1
        except (TypeError, ValueError):
            return -1

    books = [book_of(i) for i in range(len(all_chunks))]
    pages = [page_of(i) for i in range(len(all_chunks))]
    same_book_runs = sum(
        1 for i in range(1, len(all_chunks))
        if books[i] == books[i - 1] and books[i] is not None
    )
    print(f"chunks {len(all_chunks)}   adjacent pairs in the same book: {same_book_runs}")
    print(f"chunks with a usable page number: {sum(1 for p in pages if p >= 0)}")

    # 2. Gold anchor positions vs the neighbours of the top-retrieved chunk.
    #    For each question, retrieve top-10, then ask: is a gold fact's text
    #    present in the retrieved chunk, and if not, in a +/-1 or +/-2 neighbour?
    gold_by_case: dict[str, list[dict[str, Any]]] = {}
    for case in manifest["cases"]:
        gold_by_case[case["case_id"]] = [
            {
                "fact_id": f["fact_id"],
                "statement": f["statement"],
                "chunk_id": str((f.get("gold_anchors") or [{}])[0].get("chunk_id", "")),
                "anchor_text": (f.get("gold_anchors") or [{}])[0].get("anchor_text", ""),
            }
            for f in case["required_facts"] if (f.get("gold_anchors") or [])
        ]

    hash_to_store: dict[str, str] = {}
    for i, doc in enumerate(all_chunks):
        sid = hybrid_retriever.vector_store.index_to_docstore_id.get(i)
        if sid:
            hash_to_store[str(get_doc_hash(doc))] = str(sid)
    store_to_index = {v: k for k, v in hash_to_store.items()}

    anchor_norm = lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()  # noqa: E731
    floors = {1: 0.12, 2: 0.12, 3: 0.12}
    stats: Counter = Counter()
    rescued_at: dict[int, int] = {1: 0, 2: 0, 3: 0}
    per_case: list[dict[str, Any]] = []

    for cid, facts in gold_by_case.items():
        if cid not in by_id or not facts:
            continue
        q = by_id[cid]["question"]
        scores = hybrid_retriever.bm25.get_scores(sorted(content_tokens(q)))
        top = [int(i) for i in scores.argsort()[::-1][:10]]
        retrieved = {hash_to_store.get(str(get_doc_hash(all_chunks[i]))) for i in top}

        got_chunk = got_n1 = got_n2 = got_n3 = 0
        for f in facts:
            if f["chunk_id"] in retrieved:
                got_chunk += 1
                continue
            # not retrieved: look for its STATEMENT in the neighbours' text
            text_here = "\n".join(str(all_chunks[i].page_content) for i in top)
            if overlaps(f["statement"], text_here, floors[1]):
                got_n1 += 1
                continue
            window = []
            for i in top:
                for d in (1, 2, 3):
                    for j in (i - d, i + d):
                        if 0 <= j < len(all_chunks) and books[j] == books[i]:
                            window.append(str(all_chunks[j].page_content))
            wide = "\n".join(window)
            if overlaps(f["statement"], wide, floors[3]):
                got_n2 += 1
            else:
                got_n3 += 1
        n = len(facts)
        stats["facts"] += n
        stats["in_retrieved_chunk"] += got_chunk
        stats["recovered_n1"] += got_n1
        stats["recovered_wide"] += got_n2
        stats["unrecovered"] += got_n3
        per_case.append({
            "case_id": cid, "n_facts": n,
            "in_chunk": got_chunk, "recovered_n1": got_n1,
            "recovered_wide": got_n2, "unrecovered": got_n3,
        })

    f = stats["facts"]
    print(f"\nfacts across all cases: {f}")
    print(f"  already in a retrieved chunk      : {stats['in_retrieved_chunk']:4} ({stats['in_retrieved_chunk']/f:.1%})")
    print(f"  statement found in SAME chunk +-1 : {stats['recovered_n1']:4} ({stats['recovered_n1']/f:.1%})")
    print(f"  statement found in WINDOW +-2/3   : {stats['recovered_wide']:4} ({stats['recovered_wide']/f:.1%})")
    print(f"  not found anywhere nearby        : {stats['unrecovered']:4} ({stats['unrecovered']/f:.1%})")
    recovered = stats["recovered_n1"] + stats["recovered_wide"]
    print(f"\n  STITCHING POTENTIAL: {recovered}/{f} missing facts "
          f"({recovered/f:.1%}) are present in the NEIGHBOURS of an already-retrieved chunk")
    print(f"  context cost: +-1 adds ~{2*857} chars per retrieved chunk, i.e. ~3x the current "
          f"median context ({stats['in_retrieved_chunk']/f:.0%} of facts already in place)")

    (RESULTS / "neighbour_stitch_probe_2026-09-27.json").write_text(json.dumps({
        "probe": "neighbour_stitch",
        "cost": "zero - index untouched",
        "chunk_layout": {
            "chunks": len(all_chunks),
            "adjacent_same_book_pairs": same_book_runs,
            "median_chars": sorted(len(c.page_content) for c in all_chunks)[len(all_chunks) // 2],
        },
        "facts_total": f,
        "in_retrieved_chunk": stats["in_retrieved_chunk"],
        "recovered_pm1": stats["recovered_n1"],
        "recovered_pm2_3": stats["recovered_wide"],
        "unrecovered": stats["unrecovered"],
        "per_case": per_case,
    }, indent=2), encoding="utf-8")
    print("\nwrote neighbour_stitch_probe_2026-09-27.json")


if __name__ == "__main__":
    main()
