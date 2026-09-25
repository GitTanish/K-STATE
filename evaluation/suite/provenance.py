"""Shared provenance helpers so every metric artifact records what it was computed against."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
INDEX_FILES = {
    "chunks": ROOT / "chunks.pkl",
    "bm25": ROOT / "bm25_index.pkl",
    "faiss": ROOT / "faiss_index" / "index.faiss",
    "faiss_map": ROOT / "faiss_index" / "index.pkl",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_fingerprint() -> dict[str, str]:
    return {name: file_sha256(path) for name, path in INDEX_FILES.items() if path.exists()}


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


def label_fingerprint(dataset_path: Path = DATASET) -> dict[str, Any]:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8-sig"))
    payload = json.dumps(label_projection(data), ensure_ascii=False, sort_keys=True)
    categories: dict[str, int] = {}
    for question in data["questions"]:
        categories[question["category"]] = categories.get(question["category"], 0) + 1
    return {
        "dataset": str(Path(dataset_path).relative_to(ROOT)).replace("\\", "/"),
        "dataset_sha256": file_sha256(Path(dataset_path)),
        "label_set_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "case_count": len(data["questions"]),
        "answerable_case_count": sum(q["answerability"] == "answerable" for q in data["questions"]),
        "unanswerable_case_count": sum(q["answerability"] == "unanswerable" for q in data["questions"]),
        "category_counts": categories,
    }


def provenance(dataset_path: Path = DATASET) -> dict[str, Any]:
    return {
        "labels": label_fingerprint(dataset_path),
        "index_fingerprint": index_fingerprint(),
        "fact_manifest_label_set_sha256": (
            json.loads(MANIFEST.read_text(encoding="utf-8")).get("label_set_sha256")
            if MANIFEST.exists() else None
        ),
    }
