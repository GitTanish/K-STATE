"""Verify topical-trap absence against the FULL corpus, not the retriever's top-5.

A term can be absent from the top-5 retrieved chunks yet present elsewhere in the
6,721-chunk corpus. This checks every chunk.

Run: .venv/Scripts/python.exe evaluation/suite/verify_traps_full_corpus.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    from graph import all_chunks

    traps = json.load(open(ROOT / "evaluation" / "results" / "topical_traps_v2.json", encoding="utf-8"))
    print(f"corpus: {len(all_chunks)} chunks\n")

    # Build a lowercase corpus text for substring search
    corpus_texts = [d.page_content.lower() for d in all_chunks]

    verified = []
    for t in traps:
        term = t["absent_term"].lower()
        hits = sum(1 for text in corpus_texts if term in text)
        genuinely_absent = hits == 0
        verified.append({**t, "corpus_hits": hits, "genuinely_absent": genuinely_absent})
        status = "ABSENT" if genuinely_absent else f"PRESENT ({hits} chunks)"
        print(f"  {t['id']} [{status:>18}]  term='{term}'  {t['question'][:48]}")

    absent = [v for v in verified if v["genuinely_absent"]]
    print(f"\n  {len(absent)}/{len(verified)} genuinely absent from the full corpus")

    out = ROOT / "evaluation" / "results" / "topical_traps_verified.json"
    out.write_text(json.dumps(verified, indent=1), encoding="utf-8")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
