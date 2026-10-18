"""Single-pass apply of the Phase 4 adjudication.

Every 'page' written is source_search_page(1-based) - 1, located by matching the
span text against the page extraction. NEVER chunk.metadata['page'], which is the
section start and was wrong by 1-3 pages (measured).

REWORD g065-f03 per adjudication: drop the editorial 'come later' meta-claim and state
what the text states. Updated identically in fact_manifest.json AND books_v2.json.

Run:  --dry-run  |  --apply
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from source_search import load, _norm

R = ROOT / "evaluation" / "results"
MAN = ROOT / "evaluation/datasets/fact_manifest.json"
BV2 = ROOT / "evaluation/datasets/books_v2.json"
BOOKS = load()
PAGES = {k: [" ".join(_norm(p).split()) for p in v["pages"]] for k, v in BOOKS.items()}
FRONT = 30


def nrm(s):
    return " ".join(_norm(s).split()).lower()


def src_page(needle, book):
    """0-based page index located by matching the span against the page extraction."""
    n = nrm(needle)
    for i, t in enumerate(PAGES[book]):
        if i >= FRONT and n in t.lower():
            return i  # 0-based
    return None


REWORD = {
    # keyed by (case_id, fact_id)
    ("g065", "g065-f03"): "EM for Gaussian mixtures replaces hard K-means assignments "
                          "with probabilistic responsibilities gamma(z_nk)",
}

# (case, fact, book, needle-to-locate-page, new span or None to keep, note)
UPDATES = [
    ("g074", "g074-f01", "book2", "log-prior", None,
     "KEEP existing anchor; page 153 -> 154 (log-prior is on PDF 155)"),
    ("g074", "g074-f03", "book2",
     "any modification we make to a learning algorithm that is intended to reduce",
     "Regularization is any modification we make to a learning algorithm that is "
     "intended to reduce its generalization error but not its training error.",
     "REPLACE borrowed witness with the definition; page 133 -> 135"),
    ("g008", "g008-f02", "book1", "Kullback-Leibler divergence satisfies",
     "We now show that the Kullback-Leibler divergence satisfies KL(p||q) >= 0, with "
     "equality if and only if p(x) = q(x). Applying Jensen's inequality gives (1.118).",
     "NEW anchor at the derivation"),
    ("g062", "g062-f01", "book3",
     "we will look at a few variants of gradient descent",
     "We will look at a few variants of Gradient Descent that we will use again and "
     "again when we study neural networks in Part II: Batch GD, Mini-batch GD, and "
     "Stochastic GD.",
     "NEW anchor: gradient-descent variants (rejects the book1 Markov witness)"),
    ("g065", "g065-f01", "book1", "corresponding set of binary indicator variables",
     "a corresponding set of binary indicator variables r_nk in {0,1}, where k=1,...,K "
     "describing which of the K clusters the data point x_n is assigned to, so that if "
     "data point x_n is assigned to cluster k then r_nk = 1, and r_nj = 0 for j != k. "
     "This is known as the 1-of-K coding scheme.",
     "RE-POINT from 9.2 latent z_k to 9.1 r_nk 1-of-K"),
    ("g065", "g065-f02", "book1",
     "the assignment of each data point to the nearest cluster centre",
     "the assignment of each data point to the nearest cluster centre is equivalent to "
     "a classification of the data points according to which side they lie of the "
     "perpendicular bisector of the two cluster centres",
     "REPLACE near-miss; page 443 -> 446"),
    ("g072", "g072-f01", "book1", "(9.70)",
     "ln p(X|theta) = L(q,theta) + KL(q||p)  (equation 9.70)",
     "NEW anchor at equation (9.70); page 133 -> 469"),
    ("g073", "g073-f01", "book1", "every data point is assigned uniquely",
     "One notable feature of the K-means algorithm is that at each iteration, every "
     "data point is assigned uniquely to one, and only one, of the clusters.",
     "REPLACE furniture; page 443 -> 447"),
    ("g073", "g073-f03", "book1", "in this limit, we obtain a hard assignment",
     "Thus, in this limit, we obtain a hard assignment of data points to clusters, "
     "just as in the K-means algorithm, so that gamma(z_nk) -> r_nk where r_nk is "
     "defined by (9.2).",
     "CONFIRM resolver candidate; page 462 -> 463"),
    ("g076", "g076-f01", "book2", "Figure 12.5",
     "Figure 12.5: the encoder-decoder architecture to map back and forth between a "
     "surface representation (such as a sequence of words or an image).",
     "REPLACE figure HTML with the figure caption"),
    ("g082", "g082-f01", "book3", "there are many boosting methods available",
     "There are many boosting methods available, but by far the most popular are "
     "AdaBoost (short for adaptive boosting) and Gradient Boosting.",
     "TOPIC-CONTEXT anchor for an absence claim, not proof of absence"),
    ("g082", "g082-f02", "book3", "staged_predict",
     "in order to find the optimal number of trees, you can use early stopping "
     "(see Chapter 4). A simple way to implement this is to use the staged_predict() "
     "method",
     "REPLACE; page 217 -> 219"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    man = json.loads(MAN.read_text(encoding="utf-8"))
    bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
    idx = {(c["case_id"], f["fact_id"]): (c, f)
           for c in man["cases"] for f in c.get("required_facts", [])}

    # ---- reword first (statement change)
    print("=" * 100)
    print("REWORD")
    print("=" * 100)
    for (cid, fid), new in REWORD.items():
        key = (cid, fid)
        if key not in idx:
            print(f"  MISSING {cid}/{fid}")
            continue
        _, f = idx[key]
        old = f["statement"]
        print(f"  {cid}/{fid}")
        print(f"     old: {old}")
        print(f"     new: {new}")
        if args.apply:
            f["statement"] = new
        for q in bv2["questions"]:
            if q["id"] == cid:
                rf = q.get("required_facts") or []
                if old in rf:
                    rf[rf.index(old)] = new
        print()
    if args.apply:
        for (cid, fid), new in REWORD.items():
            hits = [q for q in bv2["questions"] if q["id"] == cid]
            for q in hits:
                if new not in (q.get("required_facts") or []):
                    print(f"  WARNING: {cid} new statement not synced into books_v2")

    # ---- anchor updates
    print("=" * 100)
    print("ANCHOR UPDATES")
    print("=" * 100)
    n_ok = 0
    for cid, fid, book, needle, new_span, note in UPDATES:
        key = (cid, fid)
        if key not in idx:
            print(f"  MISSING {cid}/{fid}")
            continue
        _, f = idx[key]
        pg = src_page(needle, book)
        if pg is None:
            print(f"  PAGE NOT FOUND {cid}/{fid} via {needle!r}")
            continue
        old_page = (f.get("gold_anchors") or [{}])[0].get("page")
        span = new_span if new_span else " ".join(
            ((f.get("gold_anchors") or [{}])[0].get("anchor_text") or "").split())
        print(f"  {cid}/{fid:10} {book}  page {old_page} -> {pg}   ({note})")
        if args.apply:
            anchors = f.get("gold_anchors") or []
            base = dict(anchors[0]) if anchors else {"source": book, "role": "positive"}
            base.update({
                "source": book,
                "page": pg,
                "page_convention": "pdf_0based",
                "anchor_text": span,
                "verified_against": "source_search page extraction (not chunk metadata)",
                "adjudicated": "2026-10-12 phase-4",
                "adjudication_note": note,
            })
            f["gold_anchors"] = [base]
        n_ok += 1
    print(f"\n  {n_ok}/{len(UPDATES)} anchor updates located and applied"
          if args.apply else f"\n  {n_ok}/{len(UPDATES)} anchor updates located"
          " (DRY RUN - nothing written)")

    if not args.apply:
        return

    # ---- write + validate + lock
    shutil.copy2(MAN, R / "fact_manifest.json.bak_phase4")
    shutil.copy2(BV2, R / "books_v2.json.bak_phase4")
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    BV2.write_text(json.dumps(bv2, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n  wrote fact_manifest.json + books_v2.json (backups: *.bak_phase4)")

    man2 = json.loads(MAN.read_text(encoding="utf-8"))
    bv2b = json.loads(BV2.read_text(encoding="utf-8-sig"))
    facts = [f for c in man2["cases"] for f in c.get("required_facts", [])]
    ans = [f for c in man2["cases"] if c.get("answerability") == "answerable"
           for f in c.get("required_facts", [])]
    print(f"  case_count {len(man2['cases'])} | fact_count {len(facts)} "
          f"(answerable {len(ans)})")
    man2["case_count"] = len(man2["cases"])
    man2["fact_count"] = len(facts)
    man2["answerable_fact_count"] = len(ans)
    man2["unanswerable_fact_count"] = len(facts) - len(ans)
    man2["populated_gold_anchor_count"] = sum(
        len(f.get("gold_anchors") or []) for f in facts)
    man2["label_set_sha256"] = "STALE - regenerate with validate_fact_manifest.py"
    MAN.write_text(json.dumps(man2, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  populated_gold_anchor_count {man2['populated_gold_anchor_count']}")
    print("  next: .venv/Scripts/python.exe evaluation/suite/validate_fact_manifest.py "
          "--require-complete")


if __name__ == "__main__":
    main()
