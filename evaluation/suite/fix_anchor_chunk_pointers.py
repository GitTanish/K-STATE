"""Repoint the 9 stale anchor chunk pointers to the anchor_text's home chunk.

Post-hoc correction (2026-10-16), user-approved. The 2026-10-16 reconciliation
relabelled source/page for 10 anchors to the phase-4 source_search-verified
values but kept the old chunk_id/chunk_position. For 5 of them the pointed chunk
does not contain the anchor_text at all; for the other 4 of the 9 the pointer's
source/page disagrees with the anchor. The 10th (g074-f01) already points at the
text's home chunk; only its page is mid-span, which the loosened containment
contract (page within [page, page_end]) covers.

Per anchor this script ASSERTS before editing:
  - the manifest currently carries the recorded stale chunk_position,
  - the normalised anchor_text head is present in the target chunk,
  - the target chunk's source stem matches the anchor's source,
  - the anchor's verified page lies within the target chunk's [page, page_end],
  - the docstore uuid for the target position round-trips back to it.
Then (--apply) writes chunk_id and chunk_position for the 9, after backing the
manifest up to fact_manifest.json.bak_anchorpointers.

Run: .venv/Scripts/python.exe evaluation/suite/fix_anchor_chunk_pointers.py [--apply]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
BACKUP = MANIFEST.with_suffix(".json.bak_anchorpointers")

# (case_id, fact_id): (stale_pos, home_pos, check_phrase); None -> anchor_text[:60]
CORRECTIONS = {
    ("g008", "g008-f02"): (1505, 245, None),
    ("g062", "g062-f01"): (807, 5487, None),
    ("g065", "g065-f02"): (1416, 1420, None),
    ("g073", "g073-f01"): (1415, 1427, "notable feature of the"),
    ("g073", "g073-f03"): (1415, 1484, None),
    ("g074", "g074-f03"): (2890, 2833, None),
    ("g076", "g076-f01"): (4073, 4068, None),
    ("g082", "g082-f01"): (5702, 5693, None),
    ("g082", "g082-f02"): (5702, 5707, None),
}
# Verified no-op: pointer already at the text's home; page 154 is mid-span.
NOOP_BUT_VERIFIED = {("g074", "g074-f01"): (2890, None)}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(s).lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    import graph as G  # noqa: E402 - loads vector store + chunks once

    chunks = G.all_chunks
    pos_of_id = {did: i for i, did in G.vector_store.index_to_docstore_id.items()}

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in man["cases"]}

    edits = []
    for (case_id, fact_id), (stale_pos, home_pos, phrase) in CORRECTIONS.items():
        fact = next(f for f in cases[case_id]["required_facts"] if f["fact_id"] == fact_id)
        anchor = fact["gold_anchors"][0]
        assert anchor.get("chunk_position") == stale_pos, (
            f"{fact_id}: expected stale pos {stale_pos}, found {anchor.get('chunk_position')}")
        chunk = chunks[home_pos]
        stem = Path(str(chunk.metadata.get("source", ""))).stem.lower()
        check = phrase if phrase is not None else norm(anchor.get("anchor_text", ""))[:60]
        assert stem == str(anchor.get("source", "")).lower(), f"{fact_id}: source mismatch"
        assert check and check in norm(chunk.page_content), (
            f"{fact_id}: '{check[:40]}' not found in chunk {home_pos}")
        page = anchor.get("page")
        assert chunk.metadata["page"] <= page <= chunk.metadata["page_end"], (
            f"{fact_id}: verified page {page} outside chunk span "
            f"[{chunk.metadata['page']}, {chunk.metadata['page_end']}]")
        uuid = G.vector_store.index_to_docstore_id.get(home_pos)
        assert uuid and pos_of_id.get(uuid) == home_pos, f"{fact_id}: uuid round-trip failed"
        edits.append((fact_id, anchor.get("chunk_id"), anchor.get("chunk_position"),
                      uuid, home_pos, page))

    for (case_id, fact_id), (pos, phrase) in NOOP_BUT_VERIFIED.items():
        fact = next(f for f in cases[case_id]["required_facts"] if f["fact_id"] == fact_id)
        anchor = fact["gold_anchors"][0]
        assert anchor.get("chunk_position") == pos, f"{fact_id}: unexpected pointer"
        check = phrase if phrase is not None else norm(anchor.get("anchor_text", ""))[:60]
        assert check and check in norm(chunks[pos].page_content), f"{fact_id}: phrase not in pointed chunk"
        assert chunks[pos].metadata["page"] <= anchor["page"] <= chunks[pos].metadata["page_end"], (
            f"{fact_id}: page not covered by containment")

    print(f"evidence checks passed for {len(CORRECTIONS)} repoints + "
          f"{len(NOOP_BUT_VERIFIED)} verified no-op")
    for fact_id, old_id, old_pos, uuid, home_pos, page in edits:
        print(f"  {fact_id}: pos {old_pos} -> {home_pos}  uuid {str(old_id)[:8]} -> {uuid[:8]}  "
              f"(page {page} stays)")

    if not args.apply:
        print("DRY RUN - nothing written")
        return

    BACKUP.write_text(json.dumps(json.loads(MANIFEST.read_text(encoding="utf-8")),
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    for (case_id, fact_id), (stale_pos, home_pos, phrase) in CORRECTIONS.items():
        fact = next(f for f in cases[case_id]["required_facts"] if f["fact_id"] == fact_id)
        anchor = fact["gold_anchors"][0]
        anchor["chunk_id"] = G.vector_store.index_to_docstore_id[home_pos]
        anchor["chunk_position"] = home_pos
    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"APPLIED {len(edits)} edits; backup at {BACKUP.name}")


if __name__ == "__main__":
    main()
