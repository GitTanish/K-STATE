"""Resolve the gold anchor for the g055 Geron fact appended by the R3 correction.

The correction added the fact text but no anchor, which left it unverifiable and
broke the judge (whose anchor_in_context comes from gold_chunk_ids). Find the
chunk carrying book3's 'symmetrical, you can also flip the pictures horizontally'
passage and report its chunk_id / chunk_position.

Run: .venv/Scripts/python.exe evaluation/suite/resolve_g055_anchor.py
"""
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NEEDLE = "symmetrical, you can also flip the pictures horizontally"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("\ufb01", "fi"), ("\ufb02", "fl")):
        s = s.replace(a, b)
    return " ".join(s.split()).lower()


def main() -> None:
    from graph import all_chunks
    from retrieval import get_doc_hash

    n = norm(NEEDLE)
    hits = []
    for i, d in enumerate(all_chunks):
        src = str(d.metadata.get("source", "")).lower()
        if "book3" not in src:
            continue
        if n in norm(d.page_content):
            j = norm(d.page_content).find(n)
            hits.append({
                "chunk_position": i,
                "chunk_id": get_doc_hash(d),
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "page_end": d.metadata.get("page_end"),
                "excerpt": " ".join(d.page_content.split())[max(0, j - 260):j + len(n) + 120],
            })

    print(f"matches in book3: {len(hits)}")
    for h in hits:
        print(json.dumps(h, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
