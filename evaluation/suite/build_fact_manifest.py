"""Create a non-destructive fact-level manifest scaffold for books_v2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
PHASE_MANIFEST = ROOT / "evaluation" / "results" / "phase1_manifest_2026-09-23.json"
OUTPUT = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
COMPAT_OUTPUT = ROOT / "evaluation" / "datasets" / "books_v2_fact_manifest.json"
INDEX_FILES = [
    "chunks.pkl",
    "bm25_index.pkl",
    "faiss_index/index.faiss",
    "faiss_index/index.pkl",
    "chunks_alt.pkl",
    "bm25_index_alt.pkl",
    "faiss_index_alt/index.faiss",
    "faiss_index_alt/index.pkl",
    "evaluation/requirements-phase1.lock.txt",
    "evaluation/requirements-phase1.full.lock.txt",
    "requirements.txt",
    "books/book1.pdf",
    "books/book2.pdf",
    "books/book3.pdf",
]
PIPELINE_FILES = [
    "evaluation/suite/generate_books_v2.py",
    "evaluation/suite/enrich_chunk_ids_v2.py",
    "evaluation/suite/apply_case_adjudications.py",
    "evaluation/suite/promote_fact_anchors.py",
    "evaluation/suite/build_fact_anchor_candidates.py",
    "evaluation/suite/adjudicate_fact_candidates.py",
    "evaluation/suite/build_fact_manifest.py",
    "evaluation/suite/validate_fact_manifest.py",
    "evaluation/suite/chunk_continuity_audit.py",
    "evaluation/validate_dataset_v2.py",
    "evaluation/suite/verify_phase1_index.py",
]
CROSS_DOCUMENT_SOURCES = {
    "g057": ["book1", "book3"],
    "g058": ["book2", "book3"],
    "g059": ["book1"],
    "g060": ["book1", "book2", "book3"],
    "g062": ["book1", "book3"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(relative_paths: list[str]) -> dict[str, dict[str, Any]]:
    recorded: dict[str, dict[str, Any]] = {}
    for relative in relative_paths:
        path = ROOT / relative
        if not path.exists():
            recorded[relative] = {"missing": True}
            continue
        recorded[relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    return recorded


def label_projection(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": question["id"],
            "category": question["category"],
            "answerability": question["answerability"],
            "required_facts": question.get("required_facts") or [],
        }
        for question in data["questions"]
    ]


def label_fingerprint(data: dict[str, Any]) -> str:
    payload = json.dumps(label_projection(data), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_fields(question: dict[str, Any]) -> tuple[list[str], str]:
    qid = question["id"]
    if question.get("required_sources") is not None:
        return list(question.get("required_sources") or []), question.get("source_status", "legacy_single_book")
    if question["category"] == "unanswerable":
        return [], "negative_probe"
    if qid in CROSS_DOCUMENT_SOURCES:
        return CROSS_DOCUMENT_SOURCES[qid], "provisional_cross_document"
    return [question["expected_book"]], "legacy_single_book"


def main() -> None:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    cases = []
    fact_count = 0
    answerable_fact_count = 0
    unanswerable_fact_count = 0
    for question in data["questions"]:
        sources, source_status = source_fields(question)
        canonical_anchors = {
            group["fact_id"]: group.get("anchors", [])
            for group in question.get("fact_anchors", [])
        }
        facts = []
        for index, statement in enumerate(question.get("required_facts") or [], 1):
            fact_count += 1
            if question["answerability"] == "answerable":
                answerable_fact_count += 1
            else:
                unanswerable_fact_count += 1
            fact_id = f"{question['id']}-f{index:02d}"
            anchors = [
                {
                    "source": anchor["source"],
                    "page": anchor["page"],
                    "chunk_id": anchor["chunk_id"],
                    "chunk_position": anchor["chunk_position"],
                    "anchor_text": anchor.get("anchor_text", ""),
                    "role": anchor.get("role", "positive"),
                }
                for anchor in canonical_anchors.get(fact_id, [])
            ]
            facts.append({
                "fact_id": fact_id,
                "statement": statement,
                "gold_anchors": anchors,
                "adjudication_status": "adjudicated" if anchors else "pending",
                "legacy_anchor": {
                    "expected_book": question.get("expected_book"),
                    "evidence_pages_pdf": question.get("evidence_pages_pdf", []),
                    "expected_evidence": question.get("expected_evidence", ""),
                    "gold_chunk_ids": list(question.get("gold_chunk_ids") or []),
                    "gold_chunk_pos": list(question.get("gold_chunk_pos") or []),
                    "gold_chunk_status": question.get("gold_chunk_status"),
                    "gold_chunk_reason": question.get("gold_chunk_reason", ""),
                },
            })
        cases.append({
            "case_id": question["id"],
            "case_type": question["category"],
            "answerability": question["answerability"],
            "question": question["question"],
            "required_sources": sources,
            "source_status": source_status,
            "required_facts": facts,
        })
    output = {
        "version": "books_v2_fact_manifest",
        "canonical_filename": "evaluation/datasets/fact_manifest.json",
        "phase": "phase3_complete_adjudication",
        "status": "complete_fact_adjudication",
        "source_dataset": "evaluation/datasets/books_v2.json",
        "source_dataset_sha256": sha256(DATASET),
        "label_set": {
            "case_count": len(data["questions"]),
            "answerable_case_count": sum(q["answerability"] == "answerable" for q in data["questions"]),
            "unanswerable_case_count": sum(q["answerability"] == "unanswerable" for q in data["questions"]),
            "category_counts": {
                category: sum(q["category"] == category for q in data["questions"])
                for category in sorted({q["category"] for q in data["questions"]})
            },
        },
        "label_set_sha256": label_fingerprint(data),
        "index_fingerprint": fingerprint(["evaluation/datasets/books_v2.json"] + INDEX_FILES),
        "pipeline_fingerprint": fingerprint(PIPELINE_FILES),
        "case_count": len(cases),
        "fact_count": fact_count,
        "answerable_fact_count": answerable_fact_count,
        "unanswerable_fact_count": unanswerable_fact_count,
        "adjudicated_fact_count": sum(
            fact["adjudication_status"] == "adjudicated"
            for case in cases
            for fact in case["required_facts"]
        ),
        "populated_gold_anchor_count": sum(
            len(fact["gold_anchors"])
            for case in cases
            for fact in case["required_facts"]
        ),
        "cases": cases,
    }
    serialized = json.dumps(output, ensure_ascii=False, indent=1)
    OUTPUT.write_text(serialized, encoding="utf-8")
    COMPAT_OUTPUT.write_text(serialized, encoding="utf-8")
    print("Wrote", OUTPUT)
    print("Wrote compatibility mirror", COMPAT_OUTPUT)
    print("cases", len(cases), "facts", fact_count)


if __name__ == "__main__":
    main()
