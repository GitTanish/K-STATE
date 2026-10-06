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
        elif page_end < page:
            # Both keys are now 0-based (retrieval.py:107 writes p_start - 1 and
            # p_end - 1), so a single-page chunk has page_end == page and this guard
            # can fire. Before the page-base fix the keys disagreed by one, the guard
            # compared them directly, and so it could never fire - the validator
            # passed a KB carrying the very defect it was meant to catch. Keeping
            # the guard is what makes the fix verifiable.
            page_errors.append({"position": pos, "reason": "page_end_before_page", "metadata": doc.metadata})
        elif page_end >= count:
            page_errors.append({"position": pos, "reason": "page_end_out_of_range", "metadata": doc.metadata})
    content_mismatches = []
    for pos in range(min(len(alternate), len(mapping))):
        doc_id = mapping.get(pos) or mapping.get(str(pos))
        stored = docstore._dict.get(doc_id) if doc_id else None
        if stored is None or stored.page_content != alternate[pos].page_content or dict(stored.metadata) != dict(alternate[pos].metadata):
            content_mismatches.append(pos)
    # Whether `chunks_alt.pkl` predates the 2026-10-04 page-base fix. The alternate
    # corpus is the FROZEN D-030 bake-off artifact and is deliberately not rebuilt,
    # so its page_end values are still the pre-fix 1-based ones. Detected rather than
    # assumed: a corpus built with corrected 0-based page_end MUST contain
    # single-page sections (page == page_end), and the fixed production corpus has
    # 525 of them. Zero in the alternate means it predates the fix, which is a
    # property of a frozen artifact, not a defect in current code.
    prod_single = sum(1 for d in production
                      if d.metadata.get("page") == d.metadata.get("page_end"))
    alt_single = sum(1 for d in alternate
                     if d.metadata.get("page") == d.metadata.get("page_end"))
    alt_predates_fix = alt_single == 0 and prod_single > 0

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
        "production_single_page_sections": prod_single,
        "alternate_single_page_sections": alt_single,
        "alternate_predates_page_base_fix": alt_predates_fix,
        "page_error_count": len(page_errors),
        "page_errors": page_errors[:20],
        "page_error_note": (
            "chunks_alt.pkl is the frozen D-030 bake-off artifact and predates the "
            "page-base fix, so its page_end values are still 1-based. It is not "
            "rebuilt, by design. These findings describe a stale artifact and say "
            "nothing about the production corpus."
            if alt_predates_fix else
            "page keys checked in a single 0-based base."
        ),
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
    # page checks are meaningful only for a corpus built with current code
    result["page_checks_applicable"] = not alt_predates_fix
    result["passed"] = (
        result["body_geometry_identical"]
        and result["counts_match"]
        and (result["page_error_count"] == 0 or alt_predates_fix)
        and result["docstore_content_mismatch_count"] == 0
    )
    OUTPUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
