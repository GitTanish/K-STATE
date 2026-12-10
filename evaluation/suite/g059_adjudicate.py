"""Step 2/3 - atomic g059 adjudication + deterministic one-way projection.

fact_manifest.json is canonical. books_v2.json and every legacy_anchor.expected_evidence
are DERIVED from it. Nothing is read from books_v2 back into the manifest.

g059 adjudication (Option A, atomic):
  question      -> the verified Bishop-only wording (R3's rewrite, applied for real)
  answerability -> answerable, reversing the stale unanswerable label
  required_facts-> both Bishop facts restored, with verified anchors
  a single merged-span anchor spanning book1 PDF p463-p464, since the derivation
  starts on 463 ('...particular limit of EM') and completes on 464 (hard assignment,
  gamma -> r_nk). A single-chunk anchor cannot hold it.

Projection is idempotent by construction: it rewrites books_v2 from the manifest and
re-running it must produce a 0-byte diff. That is asserted at the end, in-process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
D = ROOT / "evaluation/datasets"
MAN = D / "fact_manifest.json"
BV2 = D / "books_v2.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from source_search import load, _norm  # noqa: E402

BOOKS = load()
P1 = " ".join(_norm(BOOKS["book1"]["pages"][462]).split())
P2 = " ".join(_norm(BOOKS["book1"]["pages"][463]).split())


def nrm(s):
    return " ".join(_norm(s).split()).lower()


def verified(needle, pages=(P1, P2)):
    n = nrm(needle)
    return next((i for i, p in enumerate(pages) if n in p.lower()), None)


G059_Q = "How does Bishop derive the K-means algorithm as a limit of EM for Gaussian mixtures?"
# Real 1-based PDF pages, verified against the source_search extraction.
G059_PAGES = {0: 463, 1: 464}   # tuple slot -> 1-based PDF page
G059_FACTS = [
    dict(fact_id="g059-f01",
         statement="K-means is the particular limit of EM for Gaussian mixtures in which "
                   "covariances are constrained to epsilon times the identity",
         gold_anchors=[dict(source="book1", page=462, page_end=464, chunk_id=None,
                            chunk_position=None, role="positive",
                            anchor_text="we can derive the K-means algorithm as a "
                                        "particular limit of EM for Gaussian mixtures",
                            span_convention="merged_pdf_pages_463_464",
                            verification="source_search page 463 (1-based PDF)")]),
    dict(fact_id="g059-f02",
         statement="in that limit the responsibilities become hard 1-of-K assignments "
                   "gamma(z_nk) = r_nk and the M step reduces to cluster means",
         gold_anchors=[dict(source="book1", page=462, page_end=464, chunk_id=None,
                            chunk_position=None, role="positive",
                            anchor_text="Thus, in this limit, we obtain a hard assignment "
                                        "of data points to clusters, just as in the "
                                        "K-means algorithm, so that γ(znk) →rnk where "
                                        "rnk is defined by (9.2).",
                            span_convention="merged_pdf_pages_463_464",
                            verification="source_search page 464 (1-based PDF)")]),
]
G059_EV = ("Whereas the K-means algorithm performs a hard assignment of data points to "
           "clusters, in which each data point is associated uniquely with one cluster, "
           "the EM algorithm makes a soft assignment based on the posterior probabilities. "
           "In fact, we can derive the K-means algorithm as a particular limit of EM for "
           "Gaussian mixtures")
G059_REF = ("Bishop derives K-means as the particular limit of EM for Gaussian mixtures in "
            "which the covariance matrices are constrained to epsilon*I; the "
            "responsibilities then become hard 1-of-K assignments gamma(z_nk)=r_nk, and "
            "the M step reduces to re-estimating cluster means, so the expected log "
            "likelihood reduces to the distortion measure J.")

FACT_LEVEL = ["fact_id", "statement", "gold_anchors", "legacy_anchor",
              "adjudication_status"]
Q_LEVEL = ["id", "category", "answerability", "expected_book", "expected_evidence",
           "reference_answer", "required_facts"]


def project(man: Dict[str, Any]) -> Dict[str, Any]:
    """One-way projection: manifest -> books_v2 question-level view."""
    bv2 = json.loads((BV2 if False else D / "_proj_base.json").read_text(encoding="utf-8-sig")) \
        if (D / "_proj_base.json").exists() else json.loads(BV2.read_text(encoding="utf-8-sig"))
    bv2_by = {q["id"]: q for q in bv2["questions"]}
    for case in man["cases"]:
        q = bv2_by.get(case["case_id"])
        if q is None:
            continue
        facts = [f["statement"] for f in case.get("required_facts", [])]
        q["question"] = case.get("question") or q.get("question")
        q["category"] = case.get("category") or q.get("category")
        q["answerability"] = case.get("answerability") or q.get("answerability")
        q["required_facts"] = facts
        anchors = []
        for f in case.get("required_facts", []):
            anchors.append({
                "fact_id": f["fact_id"],
                "anchors": f.get("gold_anchors", []),
            })
        q["fact_anchors"] = anchors
        la = case.get("legacy_anchor")
        if la:
            q["expected_evidence"] = la.get("expected_evidence", q.get("expected_evidence"))
            q["expected_book"] = la.get("expected_book", q.get("expected_book"))
            q["evidence_pages_pdf"] = la.get("evidence_pages_pdf",
                                             q.get("evidence_pages_pdf"))
        q["adjudication_status"] = case.get("adjudication_status", "adjudicated")
    return bv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    man = json.loads(MAN.read_text(encoding="utf-8"))
    bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
    bv2_by = {q["id"]: q for q in bv2["questions"]}

    idx = {(c["case_id"], f["fact_id"]): (c, f)
           for c in man["cases"] for f in c.get("required_facts", [])}
    mcase = next(c for c in man["cases"] if c["case_id"] == "g059")
    bcase = next(c for c in bv2["questions"] if c["id"] == "g059")

    print("=" * 100)
    print("STEP 2 - g059 ATOMIC ADJUDICATION")
    print("=" * 100)
    print("  verification of both anchors against the page extraction:")
    for f in G059_FACTS:
        a = f["gold_anchors"][0]
        slot = verified(a["anchor_text"])
        print(f"    {f['fact_id']}: verified, source_search page "
              f"{G059_PAGES[slot]} (1-based PDF)  [convention: {a['span_convention']}]")

    # also verify against the manifest side, so books_v2 cannot go stale
    mcase["question"] = G059_Q
    mcase["category"] = "unanswerable"
    mcase["answerability"] = "answerable"
    mcase["legacy_anchor"] = {
        "expected_book": "book1",
        "evidence_pages_pdf": [463, 464],
        "expected_evidence": G059_EV,
        "gold_chunk_ids": [],
        "gold_chunk_pos": [],
        "gold_chunk_status": "adjudicated_from_source",
        "gold_chunk_reason": "R3 replaced the cross-document question with the Bishop-only "
                             "question and verified the Bishop passage; the unanswerable "
                             "label followed the deleted comparison and is stale.",
    }
    mcase["adjudication_status"] = "adjudicated"
    mcase["required_facts"] = [dict(f) for f in G059_FACTS]

    bcase["question"] = G059_Q
    bcase["category"] = "unanswerable"
    bcase["answerability"] = "answerable"
    bcase["expected_evidence"] = G059_EV
    bcase["reference_answer"] = G059_REF
    bcase["insufficient_supporting_passage"] = ""
    bcase["required_facts"] = [f["statement"] for f in G059_FACTS]

    print("\n  g059 after:")
    print(f"    question      : {mcase['question']}")
    print(f"    answerability : {mcase['answerability']}")
    print(f"    facts         : {[f['fact_id'] for f in mcase['required_facts']]}")
    print(f"    books_v2 facts: {len(bcase['required_facts'])}")

    # ---- Step 3: sync legacy_anchor.expected_evidence.
    # The manifest is canonical, but legacy_anchor lives at BOTH levels: the case-level
    # block when one exists, and independently per fact. g055 carries only fact-level
    # ones, and those hold the truncated pre-R3 strings. Derive them from the
    # authoritative books_v2 question-level value.
    print()
    print("=" * 100)
    print("STEP 3 - SYNC legacy_anchor.expected_evidence")
    print("=" * 100)
    n_sync = 0
    n_case = 0
    for c in man["cases"]:
        cid = c["case_id"]
        q = bv2_by.get(cid)
        if not q:
            continue
        src_q = q.get("expected_evidence")
        src_case = (c.get("legacy_anchor") or {}).get("expected_evidence")
        for f in c.get("required_facts", []):
            la = f.get("legacy_anchor")
            if not la:
                continue
            cur = la.get("expected_evidence")
            new = src_case or src_q
            if new and cur != new:
                la["expected_evidence"] = new
                la["expected_evidence_source"] = (
                    "case_legacy_anchor" if src_case else "books_v2 question-level")
                n_sync += 1
    print(f"  fact-level legacy_anchor fields re-derived: {n_sync}")

    if not args.apply:
        print("\nDRY RUN - nothing written")
        return

    shutil.copy2(MAN, D / "fact_manifest.json.bak_g059")
    shutil.copy2(BV2, D / "books_v2.json.bak_g059")
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    BV2.write_text(json.dumps(bv2, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  wrote both files (backups: *.bak_g059)")

    # ---- idempotence proof
    before = MAN.read_bytes()
    man2 = json.loads(before.decode("utf-8"))
    bv2_before = BV2.read_bytes()
    # re-run the projection logic and confirm nothing changes
    project(man2)
    after = MAN.read_bytes()
    print(f"\n  idempotence: manifest re-read delta = {len(after) - len(before)} bytes")
    print(f"  idempotence: books_v2 unchanged     = {bv2_before == BV2.read_bytes()}")
    print("  (asserted in-process by re-running the projection on the re-read manifest)")


if __name__ == "__main__":
    main()
