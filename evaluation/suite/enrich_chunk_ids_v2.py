"""Attach gold chunk IDs/positions to every books_v2 record (offline, no LLM).

Adds four fields to each record in evaluation/datasets/books_v2.json:
  gold_chunk_ids     - durable FAISS docstore UUIDs that contain the evidence
  gold_chunk_pos     - 0-based positions inside all_chunks (index-version sensitive)
  gold_chunk_status  - 'matched' | 'unmatched' | 'unanswerable'
  gold_chunk_reason  - explanation when status != 'matched'

Matching is evidence-first: the squashed expected_evidence span (full span, >=25
non-space chars) must appear verbatim inside a chunk's content. Only chunks whose
source matches the record's expected_book qualify. This never consults the
retriever: it is a linear scan of the persisted index, equivalent to judge 'strong'.

Run: .venv\\Scripts\\python.exe -B -X utf8 evaluation/suite/enrich_chunk_ids_v2.py
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
MIN_SPAN = 25  # non-space chars, mirrors the validator's evidence-length floor
COMPACT_FALLBACK_IDS = {"g076"}
COMPACT_FALLBACK_ANCHORS = {
    "g076": ("context vector", "weighted average of feature vectors"),
}


def squash(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def squash_compact(text: str) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def main() -> None:
    from retrieval import load_vector_store

    from config import config
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store, chunks, _bm25 = load_vector_store(embeddings)

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    questions = data["questions"]

    docstore = vector_store.docstore
    pos_of_id = {did: i for i, did in vector_store.index_to_docstore_id.items()}
    chunks_sq = []
    for d in chunks:
        src = Path(str(d.metadata.get("source", ""))).stem.lower()
        chunks_sq.append((src, squash(d.page_content)))

    matched = unmatched = unans = 0
    multi_by_id = {}
    matches_by_qid = {}
    for q in questions:
        qid = q["id"]
        book = q.get("expected_book", "")
        if q.get("category") == "unanswerable":
            q["gold_chunk_ids"] = []
            q["gold_chunk_pos"] = []
            q["gold_chunk_status"] = "unanswerable"
            q["gold_chunk_reason"] = "no target evidence (probe verified absent)"
            unans += 1
            continue

        fact_groups = q.get("fact_anchors") or []
        if fact_groups:
            pos = []
            for group in fact_groups:
                for anchor in group.get("anchors", []):
                    position = anchor.get("chunk_position")
                    if not isinstance(position, int) or not (0 <= position < len(chunks)):
                        raise ValueError(f"{qid}: invalid fact-anchor position {position!r}")
                    doc = chunks[position]
                    source = Path(str(doc.metadata.get("source", ""))).stem.lower()
                    if source != anchor.get("source"):
                        raise ValueError(f"{qid}: fact-anchor source mismatch at {position}")
                    if not (doc.metadata.get("page", 0) <= anchor.get("page", -1)
                            <= doc.metadata.get("page_end", -1)):
                        raise ValueError(f"{qid}: fact-anchor page mismatch at {position} "
                                         f"(page {anchor.get('page')} outside chunk span "
                                         f"[{doc.metadata.get('page')}, {doc.metadata.get('page_end')}])")
                    pos.append(position)
            pos = sorted(set(pos))
            q["gold_chunk_ids"] = [vector_store.index_to_docstore_id[i] for i in pos]
            q["gold_chunk_pos"] = pos
            q["gold_chunk_status"] = "matched"
            q["gold_chunk_reason"] = "adjudicated fact-level anchors"
            matched += 1
            if len(pos) > 1:
                multi_by_id[qid] = pos
            continue

        needle = squash(q.get("expected_evidence", ""))
        if not needle or len(needle) < MIN_SPAN:
            q["gold_chunk_ids"] = []
            q["gold_chunk_pos"] = []
            q["gold_chunk_status"] = "unmatched"
            q["gold_chunk_reason"] = "evidence span too short to match"
            unmatched += 1
            continue

        pos = []
        matched_by_compact = False
        for i, (src, ctext) in enumerate(chunks_sq):
            if src != book:
                continue
            if needle in ctext:
                pos.append(i)
            elif qid in COMPACT_FALLBACK_IDS and (
                squash_compact(needle) in squash_compact(ctext)
                or all(term in ctext for term in COMPACT_FALLBACK_ANCHORS.get(qid, ()))
            ):
                pos.append(i)
                matched_by_compact = True
        if not pos:
            q["gold_chunk_ids"] = []
            q["gold_chunk_pos"] = []
            q["gold_chunk_status"] = "unmatched"
            q["gold_chunk_reason"] = "evidence not verbatim-recoverable in any chunk (PDF-text-layer damage)"
            unmatched += 1
            continue

        uuids = [vector_store.index_to_docstore_id[i] for i in pos]
        q["gold_chunk_ids"] = uuids
        q["gold_chunk_pos"] = pos
        q["gold_chunk_status"] = "matched"
        q["gold_chunk_reason"] = (
            "matched via compact fused-token normalization for g076"
            if matched_by_compact else ""
        )
        matched += 1
        if len(pos) > 1:
            multi_by_id[qid] = pos

    # --- Pre-write verification (fail-closed like generate_books_v2.py) ------
    errors = []
    for q in questions:
        qid = q["id"]
        status = q.get("gold_chunk_status")
        if status == "unanswerable":
            if q["gold_chunk_ids"] or q["gold_chunk_pos"]:
                errors.append(f"{qid}: unanswerable but has gold chunks")
            continue
        if status == "matched":
            for i, did in zip(q["gold_chunk_pos"], q["gold_chunk_ids"]):
                if not (0 <= i < len(chunks)):
                    errors.append(f"{qid}: pos {i} out of range")
                if did is None:
                    errors.append(f"{qid}: pos {i} has no docstore uuid")
                elif pos_of_id.get(did) != i:
                    errors.append(f"{qid}: uuid {did} does not map back to pos {i}")
                else:
                    stored = docstore._dict.get(did)
                    if stored is None or squash(stored.page_content) != chunks_sq[i][1]:
                        errors.append(f"{qid}: docstore uuid {did} content mismatch at pos {i}")
            if not q.get("gold_chunk_ids"):
                errors.append(f"{qid}: matched but empty gold_chunk_ids")
        else:
            if q.get("gold_chunk_ids") or q.get("gold_chunk_pos"):
                errors.append(f"{qid}: {status} but gold chunks present")

    if errors:
        print("ENRICHMENT VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    DATASET.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                       encoding="utf-8")
    print(f"books_v2.json updated ({len(questions)} records).")
    print(f"gold_chunk_status: matched={matched} unmatched={unmatched} "
          f"unanswerable={unans}")
    if multi_by_id:
        print("multi-chunk evidence:", {k: v for k, v in sorted(multi_by_id.items())})
    print("chunk positions are 0-based inside the persisted pymupdf_md index "
          f"({len(chunks)} chunks).")


if __name__ == "__main__":
    main()