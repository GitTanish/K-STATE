"""Verify the Phase 1 alternate corpus/index without promoting it."""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "evaluation" / "results" / "phase1_index_verification_2026-09-23.json"


def body_hash(chunks: list[object]) -> str:
    body = "\n".join(
        doc.page_content.split("\n", 1)[1]
        if "\n" in doc.page_content else doc.page_content
        for doc in chunks
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def main() -> None:
    import faiss

    production = pickle.loads((ROOT / "chunks.pkl").read_bytes())
    alternate = pickle.loads((ROOT / "chunks_alt.pkl").read_bytes())
    bm25 = pickle.loads((ROOT / "bm25_index_alt.pkl").read_bytes())
    faiss_index = faiss.read_index(str(ROOT / "faiss_index_alt" / "index.faiss"))
    docstore_payload = pickle.loads((ROOT / "faiss_index_alt" / "index.pkl").read_bytes())
    docstore = docstore_payload[0] if isinstance(docstore_payload, tuple) else docstore_payload
    mapping = docstore_payload[1] if isinstance(docstore_payload, tuple) else {}
    page_counts = {"book1": 758, "book2": 801, "book3": 564}
    page_errors = []
    for pos, doc in enumerate(alternate):
        source = Path(str(doc.metadata.get("source", ""))).stem
        page = doc.metadata.get("page")
        page_end = doc.metadata.get("page_end")
        count = page_counts.get(source)
        if count is None or not isinstance(page, int) or not isinstance(page_end, int):
            page_errors.append({"position": pos, "reason": "missing metadata", "metadata": doc.metadata})
        elif page < 0 or page >= count:
            page_errors.append({"position": pos, "reason": "page_out_of_range", "metadata": doc.metadata})
        elif page_end <= page:
            # `page` is 0-based (retrieval.py:107 writes p_start - 1) while
            # `page_end` is 1-based (p_end, unconverted). A single-page chunk
            # therefore has page_end == page + 1. The previous guard compared
            # them directly, so it could never fire and the validator passed a
            # KB carrying a mixed-base defect. Compare in a single base.
            page_errors.append({"position": pos, "reason": "page_end_before_page", "metadata": doc.metadata})
        elif page_end - 1 > count:
            page_errors.append({"position": pos, "reason": "page_end_out_of_range", "metadata": doc.metadata})
    content_mismatches = []
    for pos in range(min(len(alternate), len(mapping))):
        doc_id = mapping.get(pos) or mapping.get(str(pos))
        stored = docstore._dict.get(doc_id) if doc_id else None
        if stored is None or stored.page_content != alternate[pos].page_content or dict(stored.metadata) != dict(alternate[pos].metadata):
            content_mismatches.append(pos)
    result = {
        "production_chunks": len(production),
        "alternate_chunks": len(alternate),
        "body_hash_production": body_hash(production),
        "body_hash_alternate": body_hash(alternate),
        "body_geometry_identical": body_hash(production) == body_hash(alternate),
        "bm25_doc_count": getattr(bm25, "corpus_size", None),
        "faiss_ntotal": int(faiss_index.ntotal),
        "docstore_count": len(docstore._dict),
        "mapping_count": len(mapping),
        "page_error_count": len(page_errors),
        "page_errors": page_errors[:20],
        "docstore_content_mismatch_count": len(content_mismatches),
        "docstore_content_mismatch_positions": content_mismatches[:20],
        "page_distribution": {
            str(page): sum(1 for doc in alternate if doc.metadata.get("page") == page)
            for page in sorted({doc.metadata.get("page") for doc in alternate})
        },
    }
    result["counts_match"] = (
        result["alternate_chunks"] == result["bm25_doc_count"] == result["faiss_ntotal"] == result["docstore_count"] == result["mapping_count"]
    )
    result["passed"] = (
        result["body_geometry_identical"]
        and result["counts_match"]
        and result["page_error_count"] == 0
        and result["docstore_content_mismatch_count"] == 0
    )
    OUTPUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
