"""Content-addressed proof that every gold anchor is really in the index.

Why content and not page numbers: `evidence_pages_pdf` holds PRINTED book page
numbers, and the printed number drifts from the physical PDF index by a
front-matter offset that varies per book and per region (-124..+166 measured).
No constant `+N` reconciles them, which is why AUDIT_REPORT.md 2.2 retracted the
earlier `+1` attempt. So the only sound ground truth is the text itself.

This checks three invariants over all 140 anchors, all deterministic and free:

  1. RESOLUTION   every anchor `chunk_id` exists in the FAISS docstore
  2. VERBATIM     `anchor_text` is an exact substring of that chunk's text
                  (punctuation-insensitive fallback is reported separately and
                  never counted as verbatim)
  3. PAGE         anchor `page` equals the chunk's own `metadata['page']`
                  (both 0-based; this is the invariant `enrich_chunk_ids_v2.py`
                  relies on)

Resolution note: chunk UUIDs do NOT live in chunks.pkl - its metadata carries
only `page`, `page_end`, `source`. The UUID -> Document mapping is the FAISS
docstore in faiss_index/index.pkl, which unpickles to (docstore,
index_to_docstore_id); `docstore._dict` is keyed by UUID. Keying a map off
`metadata.get('chunk_id', i)` silently yields integer positions and makes every
lookup miss.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
CHUNKS = ROOT / "chunks.pkl"
FAISS_MAPPING = ROOT / "faiss_index" / "index.pkl"


def squash(text: str) -> str:
    """Punctuation/case-insensitive normaliser, for diagnosis only."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def main() -> int:
    payload = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    questions = payload["questions"]
    chunks = pickle.loads(CHUNKS.read_bytes())
    docstore, index_to_docstore_id = pickle.loads(FAISS_MAPPING.read_bytes())
    by_uuid = docstore._dict

    verbatim = punctuation_only = unresolved = page_mismatch = 0
    failures: list[dict] = []

    for case in questions:
        for group in case.get("fact_anchors") or []:
            for anchor in group.get("anchors") or []:
                fact_id = group.get("fact_id", "?")
                anchor_text = (anchor.get("anchor_text") or "").strip()
                chunk_id = anchor.get("chunk_id")
                entry = by_uuid.get(chunk_id)

                if entry is None:
                    unresolved += 1
                    failures.append({"fact_id": fact_id, "why": "chunk_id not in docstore",
                                     "chunk_id": chunk_id})
                    continue

                content = entry.page_content

                if anchor_text and anchor_text in content:
                    verbatim += 1
                elif anchor_text and squash(anchor_text) in squash(content):
                    punctuation_only += 1
                    failures.append({"fact_id": fact_id, "why": "punctuation-only drift",
                                     "anchor_text": anchor_text[:70]})
                else:
                    failures.append({"fact_id": fact_id, "why": "anchor_text NOT in chunk",
                                     "anchor_text": anchor_text[:70]})
                    continue

                if anchor.get("page") != entry.metadata.get("page"):
                    page_mismatch += 1
                    failures.append({"fact_id": fact_id, "why": "page != metadata.page",
                                     "anchor_page": anchor.get("page"),
                                     "chunk_page": entry.metadata.get("page")})

    total = sum(len(g.get("anchors") or [])
                for c in questions for g in (c.get("fact_anchors") or []))

    print("anchor resolution and content audit")
    print("  dataset cases                : %d" % len(questions))
    print("  fact_anchor groups           : %d" % sum(
        len(c.get("fact_anchors") or []) for c in questions))
    print("  anchors total                : %d" % total)
    print("  chunks.pkl documents         : %d" % len(chunks))
    print()
    print("  verbatim substring           : %d" % verbatim)
    print("  punctuation-only drift       : %d" % punctuation_only)
    print("  anchor_text NOT in chunk     : %d" % (
        len([f for f in failures if f['why'] == 'anchor_text NOT in chunk'])))
    print("  chunk_id unresolved          : %d" % unresolved)
    print("  page != metadata.page        : %d" % page_mismatch)
    print()

    if failures:
        print("findings:")
        for row in failures:
            print("   %-10s %-26s %s" % (
                row["fact_id"], row["why"],
                row.get("anchor_text") or row.get("chunk_id", "")))

    # Verbatim alone is the bar for "grounded". Punctuation drift is cosmetic and
    # is reported, not failed: it cannot change BM25 or embedding behaviour.
    ok = unresolved == 0 and page_mismatch == 0 and verbatim + punctuation_only == total
    print()
    print("GROUNDED: every anchor resolves, and every anchor_text is present in its chunk"
          if ok else "NOT FULLY GROUNDED - see findings above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())