"""Dump a batch of cases with everything needed for evidence-level adjudication.

For each case: question, required facts, expected book/pages, expected evidence,
fact anchors, reference answer, and the source passage the anchor points at
(searched live in the extracted textbook text).

No judge is involved. This is for reading.

Run: .venv/Scripts/python.exe evaluation/suite/audit_batch.py g001 g002 g003
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
CACHE = ROOT / "books" / "source_pages.json"


def words(s, n=26):
    return " ".join(s.split()[:n])


def find_in_source(needle, book=None, context=200, hits=3):
    """Search the extracted textbook text. Returns [(book, pdf_page, snippet)]."""
    data = json.loads(CACHE.read_text(encoding="utf-8"))
    n = needle.lower()
    out = []
    keys = [book] if book else list(data.keys())
    for k in keys:
        if k not in data:
            continue
        for i, text in enumerate(data[k]["pages"]):
            low = text.lower()
            start = 0
            while True:
                j = low.find(n, start)
                if j < 0:
                    break
                a = max(0, j - context)
                b = min(len(text), j + len(n) + context)
                out.append((k, i + 1, " ".join(text[a:b].split())))
                start = j + len(n)
                if len(out) >= hits:
                    return out
    return out


def main() -> None:
    ids = sys.argv[1:] or ["g001", "g002", "g003", "g004", "g005"]
    ds = json.loads(DATASET.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in ds["questions"]}

    for cid in ids:
        c = by_id.get(cid)
        if not c:
            print(f"!! {cid} not found")
            continue
        print("=" * 100)
        print(f"CASE {cid}   [{c.get('category')} / {c.get('answerability')}]")
        print("=" * 100)
        print(f"QUESTION: {c.get('question')}")
        print(f"EXPECTED BOOK: {c.get('expected_book')}   PAGES: {c.get('expected_page_ranges')}"
              f"   PDF pages: {c.get('evidence_pages_pdf')}")
        print(f"REFERENCE ANSWER: {words(c.get('reference_answer',''), 60)}")
        print()
        print("REQUIRED FACTS:")
        for f in c.get("required_facts") or []:
            print(f"  * {f}")
        print()
        print("EXPECTED EVIDENCE (the dataset's anchor):")
        print(f"  \"{c.get('expected_evidence','')}\"")
        print()
        fa = c.get("fact_anchors") or []
        if fa:
            print("FACT ANCHORS (per fact):")
            for group in fa:
                for a in group.get("anchors", []):
                    print(f"  [{group.get('fact_id')}] {a.get('source')} p{a.get('page')} "
                          f"chunk_pos={a.get('chunk_position')} role={a.get('role')}")
                    print(f"      anchor_text: {words(a.get('anchor_text',''), 40)}")
            print()
        if c.get("answerability") == "unanswerable":
            print("RELATED-BUT-INSUFFICIENT PASSAGE:")
            print(f"  {words(c.get('insufficient_supporting_passage',''), 40)}")
            print()
        # Live source search on the anchor text, so we can compare the dataset's
        # claim against what the book actually says.
        ev = (c.get("expected_evidence") or "").strip()
        if ev:
            print("SOURCE SEARCH on expected_evidence:")
            for book, page, snip in find_in_source(words(ev, 12), c.get("expected_book"), context=260, hits=2):
                print(f"  [{book}] PDF page {page}: ...{snip}...")
            print()
        print("SOURCE SEARCH per required fact (first 6 words):")
        for f in c.get("required_facts") or []:
            key = " ".join(f.replace("*", " ").split()[:4])
            print(f"  fact: {f}")
            for book, page, snip in find_in_source(key, c.get("expected_book"), context=200, hits=2):
                print(f"    [{book}] p{page}: ...{snip}...")
            print()


if __name__ == "__main__":
    main()
