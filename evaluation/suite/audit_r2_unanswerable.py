"""R2: corpus-grounding audit of expected_evidence for unanswerable probes g077-g082.

For each case:
  1. dump the question, expected_evidence, required_facts, anchors,
     related-but-insufficient passage
  2. run a battery of source searches on every load-bearing token/phrase in
     expected_evidence, so a zero-hit is never taken as proof of absence
  3. report which strings are verbatim, which are absent, and which are
     fabricated/conflated

Run: .venv/Scripts/python.exe evaluation/suite/audit_r2_unanswerable.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
SOURCES = json.loads((ROOT / "books" / "source_pages.json").read_text(encoding="utf-8"))

CASES = ["g077", "g078", "g079", "g080", "g081", "g082"]


def norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("\ufb01", "fi"), ("\ufb02", "fl"), ("\ufb00", "ff"),
                 ("\ufb03", "ffi"), ("\ufb04", "ffl")):
        s = s.replace(a, b)
    return " ".join(s.split())


def count_hits(phrase: str) -> dict:
    n = norm(phrase).lower()
    out = {}
    for bk, data in SOURCES.items():
        hits = 0
        pages = []
        for i, p in enumerate(data["pages"]):
            if n in norm(p).lower():
                hits += 1
                pages.append(i + 1)
        out[bk] = {"hits": hits, "pages": pages[:6]}
    return out


def show(phrase: str, limit: int = 2) -> list:
    n = norm(phrase).lower()
    out = []
    for bk, data in SOURCES.items():
        for i, p in enumerate(data["pages"]):
            t = norm(p)
            low = t.lower()
            j = low.find(n)
            if j >= 0:
                out.append((bk, i + 1, t[max(0, j - 200):j + len(n) + 200]))
                if len(out) >= limit:
                    return out
    return out


def main() -> None:
    ds = json.loads(DATASET.read_text(encoding="utf-8"))
    by = {c["id"]: c for c in ds["questions"]}
    report = {}

    for cid in CASES:
        c = by[cid]
        ev = c.get("expected_evidence", "") or ""
        q = c.get("question", "")
        print("=" * 100)
        print(f"{cid}  [{c.get('category')}]")
        print(f"Q: {q}")
        print(f"EXPECTED_EVIDENCE: {ev!r}")
        print(f"anchor roles: "
              f"{ {a['role'] for g in c.get('fact_anchors', []) for a in g.get('anchors', [])} }")
        print(f"insufficient passage: {c.get('insufficient_supporting_passage','')[:160]!r}")
        print()

        # battery: distinctive tokens from expected_evidence
        toks = [t for t in __import__("re").findall(r"[A-Za-z0-9%.\-]{3,}", ev)]
        # keep distinctive ones (drop generic)
        generic = {"the", "and", "that", "with", "for", "from", "this", "not", "but"}
        toks = [t for t in toks if t.lower() not in generic]
        uniq = []
        for t in toks:
            if t.lower() not in [u.lower() for u in uniq]:
                uniq.append(t)

        entry = {"expected_evidence": ev, "question": q, "token_hits": {}}
        print("  token/phrase hit counts across the 3 books:")
        for t in uniq[:14]:
            hit = count_hits(t)
            total = sum(v["hits"] for v in hit.values())
            entry["token_hits"][t] = hit
            pages = {k: v["pages"] for k, v in hit.items() if v["hits"]}
            print(f"    {t!r:52} -> {total:>3}  {pages}")

        # whole-string check
        whole = count_hits(ev)
        entry["whole_string_hits"] = whole
        wtotal = sum(v["hits"] for v in whole.values())
        print(f"    {'WHOLE expected_evidence':52} -> {wtotal}")
        print()

        # whether the quoted content actually exists
        report[cid] = entry

    out = ROOT / "evaluation" / "results" / "r2_unanswerable_evidence_audit.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
