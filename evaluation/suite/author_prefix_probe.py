"""Offline anchor-presence probe: would author-prefixed chunks be retrievable?

₹0, no re-bake. The question is whether a chunk's text is currently *findable*
by the tokens a question actually uses. Our questions name the author; the
author's own text almost never does:

  book1 Bishop    13/44 questions name him,  3.3% of his 2,437 chunks say it
  book2 Geron      9/44 questions name him,  0.0% of his 2,680 chunks
  book3 Goodfellow 17/44 questions name him, 0.0% of his 1,604 chunks

BM25 is half our hybrid, so an author token present in 0% of a book's chunks is a
token the sparse channel cannot use. This probes whether prefixing the author
would change WHICH CHUNKS COME BACK, using the real HybridRetriever on a
prefixed copy of the corpus. The index itself is untouched: we rebuild an
in-memory BM25 over the prefixed text and compare against the current one.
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

from langchain_core.documents import Document  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"

# Author per book, from corpus provenance, not inferred from text.
BOOK_AUTHOR = {"book1": "bishop", "book2": "geron", "book3": "goodfellow"}
AUTHOR_LABEL = {"book1": "Bishop", "book2": "Geron", "book3": "Goodfellow"}


def prefix_for(chunk: Document) -> str | None:
    src = str(chunk.metadata.get("source", ""))
    for book, author in BOOK_AUTHOR.items():
        if book in src:
            return f"[{book} | {AUTHOR_LABEL[book]}]"
    return None


def build_prefixed(chunks: list[Document]) -> list[Document]:
    out = []
    for c in chunks:
        tag = prefix_for(c)
        if not tag:
            out.append(c)
            continue
        out.append(Document(
            page_content=f"{tag} {c.page_content}",
            metadata={**c.metadata, "author_prefix": tag.strip("[] ")},
        ))
    return out


def main() -> None:
    from graph import all_chunks, hybrid_retriever
    from rank_bm25 import BM25Okapi
    from evidence_gate import content_tokens

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in dataset["questions"]}
    gold: dict[str, set[str]] = {}
    for case in manifest["cases"]:
        ids = set()
        for fact in case["required_facts"]:
            for a in fact.get("gold_anchors") or []:
                if a.get("chunk_id"):
                    ids.add(str(a["chunk_id"]))
        gold[case["case_id"]] = ids

    pref_docs = build_prefixed(list(all_chunks))
    pref_texts = [str(c.page_content) for c in pref_docs]
    gold_all = {cid for ids in gold.values() for cid in ids}

    print(f"chunks: {len(all_chunks)}   prefixed: {sum(1 for c in pref_docs if 'author_prefix' in c.metadata)}")
    print("building in-memory BM25 over the prefixed corpus (index untouched)")
    toks = [sorted(content_tokens(t)) for t in pref_texts]
    bm25_prefixed = BM25Okapi(toks)

    # Map hash -> prefixed text index so we can ask the same retriever shape.
    # chunk_id lives on the DocumentStore id, NOT in chunk.metadata, so it is
    # only reachable via get_doc_hash. The first version of this probe read
    # metadata["chunk_id"], got "" for every chunk, and scored 0/0 in both arms
    # by construction - which looked like "no effect" rather than a bug.
    from retrieval import get_doc_hash

    hash_to_store: dict[str, str] = {}
    for i, doc in enumerate(all_chunks):
        sid = hybrid_retriever.vector_store.index_to_docstore_id.get(i)
        if sid:
            hash_to_store[str(get_doc_hash(doc))] = str(sid)
    print(f"hash->store entries: {len(hash_to_store)}  "
          f"gold ids resolvable: {len({g for g in gold_all if g in set(hash_to_store.values())})}"
          f"/{len(gold_all)}")

    def probe(chunks: list[Document], bm25, label: str) -> dict[str, int]:
        found_at: dict[str, int] = {}
        for case in manifest["cases"]:
            if case["case_id"] not in by_id or not gold[case["case_id"]]:
                continue
            q = by_id[case["case_id"]]["question"]
            if not any(n in q.lower() for n in BOOK_AUTHOR.values()):
                continue
            scores = bm25.get_scores(sorted(content_tokens(q)))
            top = scores.argsort()[::-1][:30]
            ids = {hash_to_store.get(str(get_doc_hash(chunks[int(i)]))) for i in top}
            found_at[case["case_id"]] = 1 if (gold[case["case_id"]] & ids) else 0
        print(f"\n{label}: author-naming questions with a gold anchor in top-30: "
              f"{sum(found_at.values())}/{len(found_at)}")
        return found_at

    # Current sparse behaviour, using the live retriever's own BM25.
    base_probe = probe(list(all_chunks), hybrid_retriever.bm25, "CURRENT (live BM25)")
    pref_probe = probe(pref_docs, bm25_prefixed, "AUTHOR-PREFIXED (in-memory BM25)")

    gained = [c for c in base_probe if base_probe[c] == 0 and pref_probe[c] == 1]
    lost = [c for c in base_probe if base_probe[c] == 1 and pref_probe[c] == 0]
    print(f"\nnewly found: {len(gained)} {gained}")
    print(f"lost:       {len(lost)} {lost}")
    print(f"net:        {len(gained) - len(lost):+d}")

    out = {
        "probe": "author_prefix_bm25",
        "cost": "zero - in-memory BM25 only, index NOT rebuilt",
        "chunks": len(all_chunks),
        "questions_probed": len(base_probe),
        "current_found": sum(base_probe.values()),
        "prefixed_found": sum(pref_probe.values()),
        "gained": gained,
        "lost": lost,
        "per_case": {c: {"current": base_probe[c], "prefixed": pref_probe[c]} for c in base_probe},
    }
    (R if (R := RESULTS) else RESULTS) / "author_prefix_probe_2026-09-27.json"
    (RESULTS / "author_prefix_probe_2026-09-27.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote author_prefix_probe_2026-09-27.json")


if __name__ == "__main__":
    main()
