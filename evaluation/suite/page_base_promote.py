"""Promote the page-base fix: metadata-only, with backups.

PROVEN SAFE FIRST by page_base_rebake_check.py, which verified:
  * chunk count identical (6,721)
  * `page_content` sequence byte-identical -> ORDER and every embedding unchanged
  * `page` unchanged -> chunk ids, chunk positions and all 140 anchor records stay
    valid, so NO anchor re-mine and NO re-embed
  * `page_end` is the only differing field
  * single-page sections go 0 -> 525, exactly the count EVALUATION.md 8.13 item 4
    already documented as single-page. That is an INDEPENDENT confirmation the
    corrected values are right, not merely self-consistent.

What gets touched:
  chunks.pkl            rewritten with corrected page_end metadata
  faiss_index/index.pkl the InMemoryDocstore holds COPIES of the metadata, so it is
                        patched in place. `verify_phase1_index.py` compares stored
                        metadata against a fresh rebuild, so a stale docstore would
                        make the validator report a mismatch on a correct corpus.

What is deliberately NOT touched:
  faiss_index/index.faiss  vectors depend only on page_content, unchanged
  bm25_index.pkl           tokenises page_content only, unchanged
  books_v2.json / fact_manifest.json   anchors store `page` and `chunk_position`,
                          neither of which moved

A NOTE ON AN EARLIER VERSION OF THIS SCRIPT. It expected a scratch pickle from the
safety check. That file never existed: `build_chunks_pymupdf_md` RETURNS the list
and the disk write happens in `load_chunks`, which the check bypassed. The check's
comparison was still valid because it ran in memory, but promotion had nothing to
load. It now rebuilds in memory, and re-verifies the preconditions itself rather
than trusting the earlier run's JSON alone.

Backups carry a `.pre_pagebase` suffix so this is reversible without git.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

SUFFIX = ".pre_pagebase"


def build_fresh_chunks():
    """Rebuild the corpus with the corrected page_end, in memory."""
    import config
    from retrieval import build_chunks_pymupdf_md

    orig = config.config.chunks_persist_path
    # Throwaway persist path so that if anything inside the builder ever decides to
    # write, it cannot clobber the live chunks.pkl.
    config.config.chunks_persist_path = str(ROOT / "chunks.pkl.promote_scratch")
    try:
        return build_chunks_pymupdf_md(config.config.books_dir)
    finally:
        config.config.chunks_persist_path = orig


def main() -> int:
    check_path = ROOT / "evaluation" / "results" / "page_base_rebake_check_2026-10-04.json"
    if not check_path.exists():
        print("ABORT: run page_base_rebake_check.py first")
        return 2
    check = json.loads(check_path.read_text(encoding="utf-8"))
    if not check.get("safe_to_promote"):
        print("ABORT: the safety check did not pass; refusing to promote")
        return 2

    print("rebuilding corpus in memory with the corrected page_end ...")
    new_chunks = build_fresh_chunks()
    old_chunks = pickle.loads((ROOT / "chunks.pkl").read_bytes())

    pre = {
        "count_identical": len(old_chunks) == len(new_chunks),
        "page_content_identical": len(old_chunks) == len(new_chunks) and all(
            a.page_content == b.page_content for a, b in zip(old_chunks, new_chunks)),
        "page_unchanged": not any(
            o.metadata.get("page") != n.metadata.get("page")
            for o, n in zip(old_chunks, new_chunks)),
    }
    if not all(pre.values()):
        print("ABORT: preconditions no longer hold:", pre)
        return 2
    print("  preconditions re-verified: %s" % pre)

    # --- backup
    for rel in ("chunks.pkl", "faiss_index/index.pkl"):
        src, dst = ROOT / rel, ROOT / (rel + SUFFIX)
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print("  backed up %s -> %s" % (rel, dst.name))

    # --- promote chunks.pkl
    (ROOT / "chunks.pkl").write_bytes(pickle.dumps(new_chunks))
    print("  promoted chunks.pkl (%d chunks)" % len(new_chunks))

    # --- patch FAISS docstore metadata copies
    idx_pkl = ROOT / "faiss_index" / "index.pkl"
    payload = pickle.loads(idx_pkl.read_bytes())
    if isinstance(payload, tuple) and len(payload) == 2:
        docstore, mapping = payload
    else:
        docstore, mapping = payload, None
    by_pos = {}
    if mapping:
        for pos, did in mapping.items():
            try:
                by_pos[int(pos)] = did
            except (TypeError, ValueError):
                pass
    patched = 0
    for pos, did in by_pos.items():
        d = docstore._dict.get(did)
        if d is None or pos >= len(new_chunks):
            continue
        if d.metadata.get("page_end") == new_chunks[pos].metadata.get("page_end"):
            continue
        d.metadata = dict(new_chunks[pos].metadata)
        patched += 1
    idx_pkl.write_bytes(pickle.dumps((docstore, mapping) if mapping else docstore))
    print("  patched FAISS docstore metadata for %d of %d entries"
          % (patched, len(by_pos)))

    # --- verify immediately
    live = pickle.loads((ROOT / "chunks.pkl").read_bytes())
    eq = sum(1 for c in live if c.metadata.get("page") == c.metadata.get("page_end"))
    bad = sum(1 for c in live
              if c.metadata.get("page_end", 0) < c.metadata.get("page", 0))
    single_before = sum(1 for c in old_chunks
                        if c.metadata.get("page") == c.metadata.get("page_end"))
    print()
    print("  VERIFY live chunks.pkl")
    print("    single-page sections (page == page_end): %d (was %d)"
          % (eq, single_before))
    print("    page_end < page (impossible)          : %d" % bad)
    print("    page_content unchanged                : %s"
          % all(a.page_content == b.page_content for a, b in zip(old_chunks, live)))
    print("    BM25 / FAISS vectors                  : untouched")
    print("    anchors need re-mine                  : NO")

    out = {"promoted": True, "preconditions": pre,
           "single_page_sections_before": single_before,
           "single_page_sections_after": eq, "impossible_spans_after": bad,
           "docstore_entries_patched": patched,
           "backups": ["chunks.pkl" + SUFFIX, "faiss_index/index.pkl" + SUFFIX]}
    (ROOT / "evaluation" / "results" / "page_base_promoted_2026-10-04.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote page_base_promoted_2026-10-04.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())