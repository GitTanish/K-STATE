import json
import os
import sys
import fitz  # PyMuPDF
import string
import unicodedata
import re
from collections import Counter
from rapidfuzz import fuzz

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
DATASET_PATH = os.path.join(EVAL_DIR, "datasets", "books_v1.json")
PDF_DIR = os.path.join(PROJECT_ROOT, "books")

VALID_BOOKS = {"book1", "book2", "book3"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}

# Hardcoded page offsets (Printed Page -> Physical PDF Index)
PAGE_OFFSET = {
    "book1": 19,
    "book2": 18,
    "book3": 21,
}

# Edition sanity checks (Printed Page, Expected Phrase)
SANITY_CHECKS = {
    "book1": (5, "sum of the squares"),
    "book2": (81, "softmax"),
    "book3": (8, "supervised learning"),
}

def normalize_text(text):
    """
    Aggressive normalization to handle PDF extraction quirks.
    Replaces hyphens and slashes with spaces to preserve token boundaries.
    """
    # 1. Normalize unicode (NFKC) to convert ligatures (ﬁ -> fi)
    text = unicodedata.normalize('NFKC', text)
    # 2. Replace smart punctuation
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("’", "'").replace("`", "'")
    # 3. Replace hyphens and slashes with spaces to prevent merging words
    text = text.replace("-", " ").replace("/", " ")
    # 4. Remove all remaining punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 5. Lowercase and collapse whitespace
    text = text.lower()
    text = " ".join(text.split())
    return text

def get_best_sentence_match(evidence, page_text):
    sentences = re.split(r'(?<=[.!?])\s+|\n', page_text)
    best_score = 0
    best_sentence = ""
    
    for sent in sentences:
        if len(sent) < 10:
            continue
        score = fuzz.partial_ratio(normalize_text(evidence), normalize_text(sent))
        if score > best_score:
            best_score = score
            best_sentence = sent
            
    return best_score, best_sentence.strip()

def validate_dataset():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset file not found at {DATASET_PATH}")
        sys.exit(1)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = data.get("questions", [])
    errors = []
    seen_ids = set()
    seen_questions = set()

    print(f"Linting dataset: {data.get('version')} ({len(questions)} questions)...\n")

    # ---------------------------------------------------------
    # Phase 1: Structural Validation (Hard Fail)
    # ---------------------------------------------------------
    for idx, q in enumerate(questions, 1):
        q_id = q.get("id")
        text = q.get("question", "").strip()
        book = q.get("expected_book")
        ranges = q.get("expected_page_ranges", [])
        diff = q.get("difficulty")
        chapter = q.get("chapter")
        topic = q.get("topic")

        if not q_id or q_id in seen_ids:
            errors.append(f"[{idx}] Duplicate or missing ID: {q_id}")
        seen_ids.add(q_id)

        if book not in VALID_BOOKS:
            errors.append(f"[{q_id}] Invalid book '{book}'.")

        if diff not in VALID_DIFFICULTIES:
            errors.append(f"[{q_id}] Invalid difficulty '{diff}'.")

        if not isinstance(ranges, list) or not ranges:
            errors.append(f"[{q_id}] 'expected_page_ranges' must be a non-empty list.")
        else:
            sorted_ranges = sorted(ranges, key=lambda x: x[0])
            for i in range(len(sorted_ranges) - 1):
                if sorted_ranges[i][1] >= sorted_ranges[i+1][0]:
                    errors.append(f"[{q_id}] Overlapping page ranges detected: {sorted_ranges[i]} and {sorted_ranges[i+1]}")
            
            for r in ranges:
                if not isinstance(r, list) or len(r) != 2:
                    errors.append(f"[{q_id}] Invalid range format: {r}.")
                elif not (isinstance(r[0], int) and isinstance(r[1], int)):
                    errors.append(f"[{q_id}] Range endpoints must be integers: {r}")
                elif r[0] < 1 or r[1] < 1:
                    errors.append(f"[{q_id}] Page numbers cannot be negative or zero: {r}")
                elif r[0] > r[1]:
                    errors.append(f"[{q_id}] Start page cannot be greater than end page: {r}")

        if len(text) < 15:
            errors.append(f"[{q_id}] Question string is too short.")
            
        if not chapter or not topic:
            errors.append(f"[{q_id}] Missing 'chapter' or 'topic' metadata.")

        if text.lower() in seen_questions:
            errors.append(f"[{q_id}] Duplicate question text: '{text}'")
        seen_questions.add(text.lower())

    if errors:
        print("❌ STRUCTURAL VALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    
    print("✅ Structural validation passed.")
    
    print("\n--- Dataset Statistics ---")
    print(f"Total Questions: {len(questions)}")
    book_counts = Counter(q["expected_book"] for q in questions)
    print("Books:", dict(book_counts))
    diff_counts = Counter(q["difficulty"] for q in questions)
    print("Difficulties:", dict(diff_counts))

    # ---------------------------------------------------------
    # Phase 2: PDF Sanity Checks & Ground Truth Verification
    # ---------------------------------------------------------
    print("\nLoading PDFs and running sanity checks...")
    pdf_paths = {
        "book1": os.path.join(PDF_DIR, "book1.pdf"),
        "book2": os.path.join(PDF_DIR, "book2.pdf"),
        "book3": os.path.join(PDF_DIR, "book3.pdf")
    }

    docs = {}
    page_cache = {} # (book_id, physical_page) -> normalized_text
    
    try:
        # Open PDFs
        for book_id, path in pdf_paths.items():
            if os.path.exists(path):
                docs[book_id] = fitz.open(path)
            else:
                print(f"Warning: PDF not found for {book_id} at {path}")

        # Verify Editions
        for book_id, doc in docs.items():
            printed_page, phrase = SANITY_CHECKS[book_id]
            physical_page = printed_page + PAGE_OFFSET[book_id]
            
            if 0 <= physical_page < len(doc):
                text = normalize_text(doc[physical_page].get_text())
                if normalize_text(phrase) not in text:
                    print(f"❌ SANITY CHECK FAILED for {book_id}: '{phrase}' not found on printed page {printed_page}.")
                    print("   Check PDF edition or PAGE_OFFSET.")
                    sys.exit(1)
            else:
                print(f"❌ SANITY CHECK FAILED for {book_id}: physical page {physical_page} out of bounds.")
                sys.exit(1)
        print("✅ Sanity checks passed.")

        print("\nStarting contiguous span verification...")
        passes = 0
        review_queue = []
        failures = []

        for q in questions:
            q_id = q["id"]
            book = q["expected_book"]
            ranges = q["expected_page_ranges"]
            evidence = q.get("expected_evidence", "")
            
            if not evidence:
                failures.append(f"[{q_id}] Missing 'expected_evidence' string.")
                continue
                
            doc = docs.get(book)
            offset = PAGE_OFFSET[book]
            if not doc:
                continue
                
            full_text = ""
            out_of_bounds = False
            
            # Map printed page numbers to physical PDF indices and fetch text
            for start, end in ranges:
                for printed_page in range(start, end + 1):
                    physical_page = printed_page + offset
                    
                    if 0 <= physical_page < len(doc):
                        # Use cache to speed up repeated validations
                        cache_key = (book, physical_page)
                        if cache_key not in page_cache:
                            page_cache[cache_key] = normalize_text(doc[physical_page].get_text())
                        full_text += page_cache[cache_key]
                    else:
                        failures.append(f"[{q_id}] Physical page {physical_page} is out of bounds for {book} (max {len(doc)-1}).")
                        out_of_bounds = True
                        break
                if out_of_bounds:
                    break
                    
            if out_of_bounds:
                continue
                        
            # Contiguous span matching
            clean_evidence = normalize_text(evidence)
            score = fuzz.partial_ratio(clean_evidence, full_text)

            # Tiered Linting Thresholds
            if score >= 99:
                passes += 1
            elif score >= 97:
                # Get raw text for better human readability in the review queue
                raw_text = ""
                for start, end in ranges:
                    for printed_page in range(start, end + 1):
                        raw_text += doc[printed_page + offset].get_text()
                
                _, best_snippet = get_best_sentence_match(evidence, raw_text)
                review_queue.append({
                    "id": q_id,
                    "book": book,
                    "pages": ranges,
                    "expected": evidence,
                    "closest": best_snippet,
                    "score": score
                })
            else:
                raw_text = ""
                for start, end in ranges:
                    for printed_page in range(start, end + 1):
                        raw_text += doc[printed_page + offset].get_text()
                        
                _, best_snippet = get_best_sentence_match(evidence, raw_text)
                failures.append({
                    "id": q_id,
                    "book": book,
                    "pages": ranges,
                    "expected": evidence,
                    "closest": best_snippet,
                    "score": score
                })

        # Print Review Queue
        if review_queue:
            print(f"\n--- ⚠️ REVIEW NEEDED ({len(review_queue)} items) ---")
            for item in review_queue:
                print(f"\n{item['id']} (Score: {item['score']}%)")
                print(f"  Expected:    '{item['expected']}'")
                print(f"  PDF Snippet: '{item['closest']}'")

        # Print Failures
        if failures:
            print(f"\n--- ❌ GROUND TRUTH FAILURES ({len(failures)} items) ---")
            for item in failures:
                if isinstance(item, str):
                    print(f"  - {item}")
                else:
                    print(f"\n{item['id']} (Score: {item['score']}%)")
                    print(f"  Expected:    '{item['expected']}'")
                    print(f"  PDF Snippet: '{item['closest']}'")
            sys.exit(1)
        elif not review_queue:
            print(f"\n✅ GROUND TRUTH VERIFIED. {passes} items passed perfectly.")
        else:
            print(f"\n⚠️ {passes} items passed perfectly. {len(review_queue)} items require manual review before proceeding.")
            sys.exit(1)

    finally:
        for doc in docs.values():
            doc.close()

if __name__ == "__main__":
    validate_dataset()