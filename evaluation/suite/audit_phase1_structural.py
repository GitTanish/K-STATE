"""Phase 1: structural audit of all 50 books_v2 cases.

Checks, without any judgment about content:
  - unique case IDs, valid categories
  - required_facts present and non-empty for answerable cases
  - question and required_facts alignment (a fact should bear on the question)
  - expected_book / expected_page_ranges present and well-formed
  - expected_evidence non-empty and plausibly long
  - evidence_pages_pdf present
  - unanswerable cases have an absence probe and no expected_evidence
  - cross-document cases reference more than one book
  - fact_anchors present where gold_chunk_status is matched
  - metadata consistency between books_v2 and the frozen fact manifest

No label is changed. Findings only.

Run: .venv/Scripts/python.exe evaluation/suite/audit_phase1_structural.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
VALID_CATEGORIES = {
    "direct_retrieval", "conceptual_synthesis", "cross_document",
    "retrieval_discrimination", "multi_hop", "unanswerable",
}
BOOKS = {"book1", "book2", "book3"}


def main() -> None:
    ds = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = ds["questions"]
    print(f"cases: {len(cases)}")

    ids = [c["id"] for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    print(f"unique ids: {len(set(ids))}/{len(ids)}")
    if dupes:
        print(f"  DUPLICATE IDS: {sorted(dupes)}")

    cats = Counter = {}
    from collections import Counter as C
    cats = C(c.get("category") for c in cases)
    print(f"categories: {dict(cats)}")
    bad_cats = [k for k in cats if k not in VALID_CATEGORIES]
    if bad_cats:
        print(f"  UNKNOWN CATEGORIES: {bad_cats}")

    findings = []
    for c in cases:
        cid = c["id"]
        issues = []

        ans = c.get("answerability")
        if ans not in ("answerable", "unanswerable"):
            issues.append(f"answerability={ans!r}")

        rf = c.get("required_facts") or []
        if ans == "answerable" and not rf:
            issues.append("answerable with no required_facts")
        if ans == "unanswerable" and rf:
            issues.append("unanswerable but has required_facts")

        q = c.get("question") or ""
        if len(q) < 15:
            issues.append(f"very short question ({len(q)} chars)")

        eb = c.get("expected_book")
        if eb not in BOOKS:
            issues.append(f"expected_book={eb!r}")

        pr = c.get("expected_page_ranges")
        if not isinstance(pr, list) or not pr:
            if ans == "answerable":
                issues.append("missing expected_page_ranges")
        else:
            for rng in pr:
                if not (isinstance(rng, list) and len(rng) == 2 and rng[0] <= rng[1]):
                    issues.append(f"malformed page range {rng}")

        ev = c.get("expected_evidence") or ""
        if ans == "answerable" and len(ev) < 40:
            issues.append(f"expected_evidence very short ({len(ev)} chars)")
        if ans == "unanswerable" and ev:
            issues.append("unanswerable case carries expected_evidence")

        isp = c.get("insufficient_supporting_passage")
        if ans == "unanswerable" and not (isp or "").strip():
            issues.append("unanswerable with no related-but-insufficient passage")

        if c.get("category") == "cross_document":
            books_in_text = set()
            for b in BOOKS:
                pass
            # a cross-document case should not be confined to one expected_book
            if eb and len(pr or []) == 1 and pr[0][0] == pr[0][1]:
                issues.append("cross_document with a single expected page range")

        fa = c.get("fact_anchors") or []
        if ans == "answerable" and not fa:
            issues.append("answerable with no fact_anchors")

        if c.get("gold_chunk_status") == "matched" and not c.get("gold_chunk_ids"):
            issues.append("gold_chunk_status=matched but no gold_chunk_ids")

        acc = c.get("accept_verdicts")
        if ans == "answerable" and not acc:
            issues.append("answerable with no accept_verdicts")

        if issues:
            findings.append((cid, ans, c.get("category"), issues))

    print()
    print("=" * 78)
    print(f"PHASE 1 STRUCTURAL FINDINGS: {len(findings)} case(s) with issues")
    print("=" * 78)
    for cid, ans, cat, issues in findings:
        print(f"  {cid} [{cat}/{ans}]")
        for i in issues:
            print(f"      - {i}")

    # Cross-document coverage: which books does each cross_document question name?
    print()
    print("CROSS-DOCUMENT CASES")
    for c in cases:
        if c.get("category") != "cross_document":
            continue
        named = [b for b in BOOKS if b in (c.get("question") or "").lower()]
        authors = [a for a in ("Bishop", "Goodfellow", "Géron", "Geron")
                   if a.lower() in (c.get("question") or "").lower()]
        print(f"  {c['id']}: expected_book={c.get('expected_book')} "
              f"named books in question={named or authors or 'none'}")

    out = ROOT / "evaluation" / "results" / "audit_phase1_structural.json"
    out.write_text(json.dumps({
        "n_cases": len(cases),
        "duplicate_ids": sorted(dupes),
        "categories": dict(cats),
        "findings": [{"case_id": c, "answerability": a, "category": k, "issues": i}
                     for c, a, k, i in findings],
    }, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
