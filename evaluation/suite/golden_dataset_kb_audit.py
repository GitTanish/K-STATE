"""Offline audit of books_v2 labels and persisted knowledge-base evidence."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
GENERATOR = ROOT / "evaluation" / "suite" / "generate_books_v2.py"
OUTPUT = ROOT / "evaluation" / "results" / "golden_dataset_kb_audit_2026-09-23.json"

from graph import all_chunks  # noqa: E402


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def generator_cases() -> dict[str, dict[str, Any]]:
    tree = ast.parse(GENERATOR.read_text(encoding="utf-8-sig"))
    cases: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "case":
            continue
        if len(node.args) < 8:
            continue
        values = [literal(arg) for arg in node.args[:8]]
        keywords = {kw.arg: literal(kw.value) for kw in node.keywords if kw.arg}
        cases[values[0]] = {
            "question": values[1],
            "category": values[2],
            "expected_book": values[3],
            "evidence_pages_pdf": values[4] if isinstance(values[4], list) else [values[4]],
            "expected_evidence": values[6],
            "required_facts": values[7],
            "answerability": keywords.get("answerability", "answerable"),
        }
    return cases


def chunk_rows() -> list[dict[str, Any]]:
    rows = []
    for pos, doc in enumerate(all_chunks):
        text = str(getattr(doc, "page_content", "") or "")
        rows.append({
            "position": pos,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text,
            "metadata": dict(getattr(doc, "metadata", {}) or {}),
        })
    return rows


def find_chunks(rows: list[dict[str, Any]], terms: list[str], limit: int = 12) -> list[dict[str, Any]]:
    normalized_terms = [norm(term) for term in terms]
    found = []
    for row in rows:
        text = norm(row["text"])
        if any(term and term in text for term in normalized_terms):
            found.append({
                "position": row["position"],
                "sha256": row["sha256"],
                "metadata": row["metadata"],
                "excerpt": row["text"][:900],
            })
            if len(found) >= limit:
                break
    return found


def main() -> None:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    records = data["questions"]
    authored = generator_cases()
    json_by_id = {record["id"]: record for record in records}
    mismatches = []
    for qid, authored_case in authored.items():
        shipped = json_by_id.get(qid)
        if shipped is None:
            mismatches.append({"id": qid, "field": "missing_from_json"})
            continue
        for field in ("question", "category", "expected_book", "evidence_pages_pdf", "expected_evidence", "required_facts", "answerability"):
            if authored_case.get(field) != shipped.get(field):
                mismatches.append({
                    "id": qid,
                    "field": field,
                    "generator": authored_case.get(field),
                    "json": shipped.get(field),
                })
    answerable = [record for record in records if record["answerability"] == "answerable"]
    category_counts = Counter(record["category"] for record in records)
    fact_counts = Counter(len(record.get("required_facts") or []) for record in answerable)
    page_counts = Counter(len(record.get("evidence_pages_pdf") or []) for record in answerable)
    rows = chunk_rows()
    page_values = Counter(str(row["metadata"].get("page")) for row in rows)
    page_end_values = Counter(str(row["metadata"].get("page_end")) for row in rows)
    source_counts = Counter(Path(str(row["metadata"].get("source", ""))).stem for row in rows)
    cross_document = [
        {
            "id": record["id"],
            "question": record["question"],
            "expected_book": record["expected_book"],
            "evidence_pages_pdf": record.get("evidence_pages_pdf"),
            "required_facts": record.get("required_facts"),
        }
        for record in records if record["category"] == "cross_document"
    ]
    focus = {
        "g063": find_chunks(rows, ["equivariant to translation", "equivariance to translation", "says that the function"]),
        "g069": find_chunks(rows, ["undercomplete", "denoising autoencoder", "corrupted data point"]),
        "g076": find_chunks(rows, ["context vector", "weighted average of feature vectors"]),
        "g083": find_chunks(rows, ["model compression", "posterior distribution over incorrect", "match the teacher", "teacher function"]),
    }
    result = {
        "meta": {
            "source": str(DATASET.relative_to(ROOT)),
            "generator": str(GENERATOR.relative_to(ROOT)),
            "new_llm_calls": 0,
            "new_generation_calls": 0,
            "index_chunks": len(rows),
        },
        "dataset": {
            "records": len(records),
            "answerable": len(answerable),
            "unanswerable": len(records) - len(answerable),
            "categories": dict(category_counts),
            "required_fact_total_answerable": sum(len(record.get("required_facts") or []) for record in answerable),
            "multi_fact_cases": sum(len(record.get("required_facts") or []) > 1 for record in answerable),
            "multi_page_cases": sum(len(record.get("evidence_pages_pdf") or []) > 1 for record in answerable),
            "expected_evidence_fields": len(answerable),
            "fact_count_distribution": {str(key): value for key, value in sorted(fact_counts.items())},
            "page_count_distribution": {str(key): value for key, value in sorted(page_counts.items())},
        },
        "generator_json_mismatches": mismatches,
        "cross_document_contract": cross_document,
        "index": {
            "page_values": dict(page_values),
            "page_end_values": dict(page_end_values),
            "source_counts": dict(source_counts),
        },
        "focus_chunk_search": focus,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)
    print("records", len(records), "answerable", len(answerable), "facts", result["dataset"]["required_fact_total_answerable"])
    print("generator/json mismatches", len(mismatches))
    print("index page values", dict(page_values), "page_end values", dict(page_end_values))
    for qid, hits in focus.items():
        print(qid, "chunk hits", len(hits), [hit["position"] for hit in hits[:8]])


if __name__ == "__main__":
    main()
