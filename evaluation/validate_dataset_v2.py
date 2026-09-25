"""Offline validator for the corpus-grounded books_v2 golden dataset.

Unlike books_v1 (which shipped evidence strings that fail verbatim checks),
books_v2 validates three things against the raw source PDFs, BEFORE any
retrieval runs:

  1. Structural: ids/questions/categories/verdicts/difficulties, duplicates.
  2. Answerable cases: the expected_evidence span must appear verbatim
     (squash-normalized) on at least one of the declared PDF page indices.
  3. Unanswerable cases: the probe phrase must be absent from the whole
     corpus, and a related-but-insufficient passage must be recorded.

Run: .venv\\Scripts\\python.exe evaluation\\validate_dataset_v2.py
Exit code 0 only when every label is source-verified.
"""
import json
import os
import re
import sys
import unicodedata
from collections import Counter

import fitz  # PyMuPDF

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
DATASET_PATH = os.path.join(EVAL_DIR, "datasets", "books_v2.json")
PDF_DIR = os.path.join(PROJECT_ROOT, "books")

PAGE_OFFSET = {"book1": 19, "book2": 15, "book3": 21}
VALID_BOOKS = {"book1", "book2", "book3"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_CATEGORIES = {
    "direct_retrieval",
    "conceptual_synthesis",
    "cross_document",
    "retrieval_discrimination",
    "multi_hop",
    "unanswerable",
}
VERDICTS = {"CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"}

ANSWERABLE_CATEGORIES = VALID_CATEGORIES - {"unanswerable"}


def squash(text: str) -> str:
    """Space-insensitive normalization: survives PDF linebreak hyphenation
    and fused-word damage ('evidencelowerbound')."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with open(DATASET_PATH, encoding="utf-8-sig") as f:
        data = json.load(f)
    questions = data.get("questions", [])
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    # --- Phase 1: structural ---------------------------------------------
    for q in questions:
        qid = q.get("id", "?")
        if qid in seen_ids:
            errors.append(f"[{qid}] duplicate id")
        seen_ids.add(qid)
        text = q.get("question", "")
        if len(text.strip()) < 15:
            errors.append(f"[{qid}] question too short")
        if text.lower() in seen_questions:
            errors.append(f"[{qid}] duplicate question text")
        seen_questions.add(text.lower())
        if q.get("expected_book") not in VALID_BOOKS:
            errors.append(f"[{qid}] invalid book {q.get('expected_book')}")
        if q.get("category") not in VALID_CATEGORIES:
            errors.append(f"[{qid}] invalid category {q.get('category')}")
        if q.get("difficulty") not in VALID_DIFFICULTIES:
            errors.append(f"[{qid}] invalid difficulty {q.get('difficulty')}")
        if q.get("expected_verdict") not in VERDICTS:
            errors.append(f"[{qid}] invalid verdict {q.get('expected_verdict')}")
        if q.get("answerability") not in ("answerable", "unanswerable"):
            errors.append(f"[{qid}] invalid answerability")
        is_unans = q.get("category") == "unanswerable"
        if is_unans != (q.get("answerability") == "unanswerable"):
            errors.append(f"[{qid}] category/answerability mismatch")
        for field in ("required_facts", "reference_answer",
                      "expected_insufficient_behavior", "expected_verdict",
                      "chapter", "topic"):
            if not q.get(field):
                errors.append(f"[{qid}] missing {field}")
        ranges = q.get("expected_page_ranges") or []
        if not ranges or not all(isinstance(r, list) and len(r) == 2 for r in ranges):
            errors.append(f"[{qid}] bad expected_page_ranges")

        # --- gold chunk fields (added 2026-09-18) --------------------------
        status = q.get("gold_chunk_status")
        ids_ = q.get("gold_chunk_ids", [])
        pos = q.get("gold_chunk_pos", [])
        if status not in ("matched", "unmatched", "unanswerable"):
            errors.append(f"[{qid}] invalid gold_chunk_status {status}")
        if len(ids_) != len(pos):
            errors.append(f"[{qid}] gold_chunk_ids/pos length mismatch")
        if status == "unanswerable" and (ids_ or pos):
            errors.append(f"[{qid}] unanswerable but has gold chunks")
        if status in ("matched", "unmatched"):
            if is_unans:
                errors.append(f"[{qid}] category=unanswerable but gold_chunk_status={status}")
            if status == "matched" and not ids_:
                errors.append(f"[{qid}] matched but empty gold_chunk_ids")
            if status == "unmatched" and not q.get("gold_chunk_reason"):
                errors.append(f"[{qid}] unmatched but no gold_chunk_reason")
        if not all(isinstance(i, int) for i in pos):
            errors.append(f"[{qid}] gold_chunk_pos must be ints")
        if not all(isinstance(u, str) and u for u in ids_):
            errors.append(f"[{qid}] gold_chunk_ids must be non-empty strings")

    if errors:
        print("STRUCTURAL VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print(f"Structural validation passed ({len(questions)} questions).")

    # --- Phase 2: source verification -------------------------------------
    docs = {b: fitz.open(os.path.join(PDF_DIR, f"{b}.pdf")) for b in VALID_BOOKS}
    squashed_pages = {
        b: [squash(p.get_text()) for p in d] for b, d in docs.items()
    }
    whole = {b: " ".join(pages) for b, pages in squashed_pages.items()}

    verified = review = 0
    for q in questions:
        qid = q["id"]
        book = q["expected_book"]
        needle = squash(q.get("expected_evidence", ""))
        if q["category"] == "unanswerable":
            probe = squash(q["expected_evidence"])
            if probe and any(probe in whole[source_book] for source_book in whole):
                errors.append(f"[{qid}] 'absent' probe found in corpus")
            if not q.get("insufficient_supporting_passage"):
                errors.append(f"[{qid}] unanswerable case lacks related-but-insufficient passage")
            continue
        if not needle or len(needle) < 25:
            errors.append(f"[{qid}] evidence span too short")
            continue
        idxs = q.get("evidence_pages_pdf") or []
        if not idxs:
            errors.append(f"[{qid}] no evidence_pages_pdf")
            continue
        for i in idxs:
            if not (0 <= i < len(squashed_pages[book])):
                errors.append(f"[{qid}] pdf index {i} out of range for {book}")
                continue
            if needle in squashed_pages[book][i]:
                verified += 1
                break
        else:
            review += 1
            errors.append(f"[{qid}] evidence span NOT found verbatim on declared pages {idxs} of {book}")

    # --- Report ------------------------------------------------------------
    cats = Counter(q["category"] for q in questions)
    books = Counter(q["expected_book"] for q in questions)
    diffs = Counter(q["difficulty"] for q in questions)
    print("\n--- Dataset statistics ---")
    print(f"Total: {len(questions)}")
    print("Categories:", dict(cats))
    print("Books:", dict(books))
    print("Difficulties:", dict(diffs))
    print(f"\nVerbatim-verified answerable evidence: {verified}")
    print(f"Requiring review: {review}")
    print(f"Unanswerable probes checked for absence: {cats.get('unanswerable', 0)}")

    if errors:
        print("\nGROUND-TRUTH FAILURES:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("\nALL GROUND TRUTH VERIFIED AGAINST SOURCE PDFS.")


if __name__ == "__main__":
    main()
