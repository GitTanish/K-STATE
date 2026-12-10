"""Cross-document audit: does each required fact genuinely need two books?

A case labelled cross_document is only meaningful if its required facts draw on
more than one source. This checks, per fact, which books its anchors point at.

Run: .venv/Scripts/python.exe evaluation/suite/audit_cross_document.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
IDS = ["g057", "g058", "g059", "g060", "g062"]


def main() -> None:
    ds = json.loads(DATASET.read_text(encoding="utf-8"))
    by = {c["id"]: c for c in ds["questions"]}

    verdicts = {}
    for cid in IDS:
        c = by[cid]
        fa = c.get("fact_anchors") or []
        rows = []
        for g in fa:
            fid = g.get("fact_id")
            books = sorted({a.get("source") for a in g.get("anchors", []) if a.get("source")})
            rows.append((fid, books))
        all_books = sorted({b for _, bs in rows for b in bs})
        multi = len(all_books) > 1

        print("=" * 90)
        print(f"{cid}  expected_book={c.get('expected_book')}")
        print(f"  Q: {c.get('question')}")
        print(f"  required_facts:")
        for f in c.get("required_facts") or []:
            print(f"    - {f}")
        print(f"  anchors by fact:")
        for fid, books in rows:
            tag = "MULTI" if len(books) > 1 else "single"
            print(f"    {fid}: {books}  [{tag}]")
        print(f"  => books touched: {all_books}   "
              f"{'CROSS-DOCUMENT CONFIRMED' if multi else 'SINGLE-BOOK — label questionable'}")
        print()

        verdicts[cid] = {
            "question": c.get("question"),
            "expected_book": c.get("expected_book"),
            "required_facts": c.get("required_facts"),
            "anchors_by_fact": {fid: books for fid, books in rows},
            "books_touched": all_books,
            "multi_book": multi,
        }

    print("=" * 90)
    print("SUMMARY")
    print("=" * 90)
    for cid, v in verdicts.items():
        print(f"  {cid}: {len(v['books_touched'])} book(s) {v['books_touched']} "
              f"-> {'cross_document confirmed' if v['multi_book'] else 'DEFECT: single-book case labelled cross_document'}")

    out = ROOT / "evaluation" / "results" / "audit_cross_document.json"
    out.write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
