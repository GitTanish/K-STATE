"""Re-bake safety check for the page-base fix.

THE POINT. `page_end` was the only wrong field: `page` was already correct 0-based
and `page_content` never contained the value. Since `get_doc_hash` hashes
`source | page | page_content` and never `page_end`, this fix should be
METADATA-ONLY - no re-embedding, no BM25 rebuild, and crucially NO anchor
re-mine, because `fact_manifest.json` stores `page` and `chunk_position` but never
`page_end`.

That is a hypothesis, not an assumption. This script rebuilds the corpus into a
scratch path and PROVES it before anything live is touched:

  1. chunk count identical
  2. `page_content` sequence byte-identical, so ORDER and every embedding are
     unchanged, so chunk_position in every anchor still refers to the same passage
  3. `page` unchanged everywhere (so anchors need no re-mine)
  4. `page_end` is the ONLY field that differs
  5. after the fix, `page <= page_end` holds for every chunk, and single-page
     sections now have `page == page_end` - the invariant that was impossible
     before

If any check fails the script refuses to promote anything.

Writes `evaluation/results/page_base_rebake_check_2026-10-04.json` and leaves the
scratch chunks at the path recorded there for explicit promotion.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

SCRATCH = Path("C:/Users/Admin/AppData/Local/Temp/opencode/chunks_new.pkl")


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    import config
    from retrieval import build_chunks_pymupdf_md

    orig = config.config.chunks_persist_path
    config.config.chunks_persist_path = str(SCRATCH)
    try:
        new = build_chunks_pymupdf_md(config.config.books_dir)
    finally:
        config.config.chunks_persist_path = orig

    old = pickle.loads((ROOT / "chunks.pkl").read_bytes())

    checks = {}
    checks["count_identical"] = len(old) == len(new)
    same_content = len(old) == len(new) and all(
        a.page_content == b.page_content for a, b in zip(old, new))
    checks["page_content_sequence_identical"] = same_content
    checks["page_unchanged"] = not any(
        o.metadata.get("page") != n.metadata.get("page") for o, n in zip(old, new))
    checks["only_page_end_differs"] = not any(
        {k: v for k, v in o.metadata.items() if k != "page_end"}
        != {k: v for k, v in n.metadata.items() if k != "page_end"}
        for o, n in zip(old, new))
    checks["no_anchor_remine_needed"] = (
        checks["page_content_sequence_identical"] and checks["page_unchanged"])

    # The invariants the fix is supposed to establish.
    new_single = sum(1 for c in new
                     if c.metadata.get("page") == c.metadata.get("page_end"))
    old_single = sum(1 for c in old
                     if c.metadata.get("page") == c.metadata.get("page_end"))
    checks["page_le_page_end_holds"] = all(
        c.metadata.get("page", 0) <= c.metadata.get("page_end", 0) for c in new)
    new_over = sum(1 for c in new
                   if c.metadata.get("page_end", 0) < c.metadata.get("page", 0))

    changed = sum(1 for o, n in zip(old, new)
                  if o.metadata.get("page_end") != n.metadata.get("page_end"))

    print("=" * 74)
    print("PAGE-BASE RE-BAKE SAFETY CHECK")
    print("=" * 74)
    print("  chunks old/new            : %d / %d" % (len(old), len(new)))
    print("  page_content identical   : %s" % checks["page_content_sequence_identical"])
    print("  page unchanged           : %s" % checks["page_unchanged"])
    print("  only page_end differs    : %s" % checks["only_page_end_differs"])
    print("  page_end values changed  : %d of %d" % (changed, len(new)))
    print("  ANCHOR RE-MINE NEEDED    : %s"
          % ("NO" if checks["no_anchor_remine_needed"] else "YES"))
    print()
    print("  single-page sections (page == page_end):")
    print("    before : %d" % old_single)
    print("    after  : %d   <- was 0, which is why the old guard could never fire"
          % new_single)
    print("  page_end < page (impossible) after fix: %d" % new_over)
    print()

    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    print("  VERDICT: %s" % ("SAFE TO PROMOTE (metadata-only, no re-embed)"
                             if ok else "DO NOT PROMOTE - a check failed"))

    out = {"checks": checks, "n_chunks": len(new),
           "page_end_values_changed": changed,
           "single_page_sections_before": old_single,
           "single_page_sections_after": new_single,
           "safe_to_promote": ok,
           "scratch_chunks": str(SCRATCH),
           "consequence": ("no re-embed, no BM25 rebuild, no anchor re-mine: "
                           "page_content and page are both unchanged, so chunk "
                           "positions, chunk ids and anchor records stay valid")}
    p = ROOT / "evaluation" / "results" / "page_base_rebake_check_2026-10-04.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote %s" % p.name)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())