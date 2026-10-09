"""Source-search tool: extract per-page text from the three textbooks.

The source PDFs are the authority for grounding claims. This extracts their text
once into a JSON cache (books/source_pages.json) so phrase searches are instant
and cite (book, printed page, PDF page).

Usage:
  python evaluation/suite/source_search.py --build          # extract and cache
  python evaluation/suite/source_search.py "free lunch"     # search all books
  python evaluation/suite/source_search.py "kernel" --book book1

Run: .venv/Scripts/python.exe evaluation/suite/source_search.py --build
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "books" / "source_pages.json"
BOOKS = {
    "book1": "Bishop, Pattern Recognition and Machine Learning",
    "book2": "Goodfellow, Deep Learning",
    "book3": "Geron, Hands-On Machine Learning",
}


def build():
    import pymupdf
    out = {}
    for key, title in BOOKS.items():
        path = ROOT / "books" / f"{key}.pdf"
        if not path.exists():
            print(f"  MISSING {path}")
            continue
        doc = pymupdf.open(path)
        pages = []
        for i, page in enumerate(doc):
            try:
                text = page.get_text("text")
            except Exception:
                text = ""
            pages.append(text)
        out[key] = {"title": title, "pdf_pages": len(pages), "pages": pages}
        doc.close()
        print(f"  {key}: {len(pages)} PDF pages -> cached")
    CACHE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {CACHE} ({CACHE.stat().st_size/1e6:.1f} MB)")


def load():
    if not CACHE.exists():
        print("no cache; run with --build first")
        sys.exit(1)
    return json.loads(CACHE.read_text(encoding="utf-8"))


def search(needle, book=None, context=220, hits=12):
    data = load()
    n = needle.lower()
    keys = [book] if book else list(data.keys())
    total = 0
    for k in keys:
        if k not in data:
            print(f"unknown book {k}")
            continue
        pages = data[k]["pages"]
        shown = 0
        for i, text in enumerate(pages):
            low = text.lower()
            start = 0
            while True:
                j = low.find(n, start)
                if j < 0:
                    break
                total += 1
                if shown < hits:
                    a = max(0, j - context)
                    b = min(len(text), j + len(n) + context)
                    snippet = " ".join(text[a:b].split())
                    print(f"  [{k}] PDF page {i+1} (printed may differ): ...{snippet}...")
                    shown += 1
                start = j + len(n)
                if shown >= hits:
                    break
    print(f"\n  '{needle}': {total} match(es)" + (f" in {book}" if book else ""))


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    else:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        book = None
        if "--book" in sys.argv:
            book = sys.argv[sys.argv.index("--book") + 1]
        if not args:
            print(__doc__)
        else:
            search(" ".join(args), book=book)
