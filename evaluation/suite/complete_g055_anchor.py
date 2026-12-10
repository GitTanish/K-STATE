"""Complete the g055 correction by anchoring the appended Geron fact.

The R3 correction appended the Geron fact text but no anchor, leaving it
unverifiable and breaking the judge (anchor_in_context derives from
gold_chunk_ids). This adds the resolved anchor (book3 chunk 6018, pp.330-331)
to the case's fact_anchors and gold_chunk_ids/pos.

Run: .venv/Scripts/python.exe evaluation/suite/complete_g055_anchor.py --apply
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DS = ROOT / "evaluation" / "datasets" / "books_v2.json"
ANCHOR = {
    "fact_id": "g055-f03",
    "anchors": [{
        "source": "book3",
        "page": 330,
        # 2026-10-18: was the md5 content-hash of the chunk text; the schema
        # requires the docstore UUID (repaired repo-wide for g055).
        "chunk_id": "d1ebac6c-0091-42be-9c22-b68e9b7d8402",
        "chunk_position": 6018,
        "anchor_text": (
            "Assuming the mushrooms are symmetrical, you can also flip the "
            "pictures horizontally."
        ),
        "role": "positive",
    }],
}


def main() -> None:
    apply = "--apply" in sys.argv
    ds = json.loads(DS.read_text(encoding="utf-8"))
    c = next(x for x in ds["questions"] if x["id"] == "g055")

    existing_ids = {g["fact_id"] for g in c.get("fact_anchors", [])}
    print("g055 fact_anchors before:", sorted(existing_ids))
    print("appended fact:", c["required_facts"][-1][:80])

    if ANCHOR["fact_id"] in existing_ids:
        print("anchor already present — nothing to do")
        return

    if apply:
        c.setdefault("fact_anchors", []).append(ANCHOR)
        c.setdefault("gold_chunk_ids", []).append(ANCHOR["anchors"][0]["chunk_id"])
        c.setdefault("gold_chunk_pos", []).append(ANCHOR["anchors"][0]["chunk_position"])
        DS.write_text(json.dumps(ds, ensure_ascii=False, indent=1), encoding="utf-8")
        print("APPLIED: anchor", ANCHOR["fact_id"], "->", ANCHOR["anchors"][0]["chunk_id"])
    else:
        print("DRY RUN: would append", ANCHOR["fact_id"])


if __name__ == "__main__":
    main()
