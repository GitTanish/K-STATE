"""Create a reproducible Phase 1 input and toolchain manifest."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "evaluation" / "results" / "phase1_manifest_2026-09-23.json"
FILES = [
    ROOT / "evaluation" / "requirements-phase1.lock.txt",
    ROOT / "evaluation" / "requirements-phase1.full.lock.txt",
    ROOT / "requirements.txt",
    ROOT / "evaluation" / "datasets" / "books_v2.json",
    ROOT / "evaluation" / "suite" / "generate_books_v2.py",
    ROOT / "evaluation" / "suite" / "enrich_chunk_ids_v2.py",
    ROOT / "evaluation" / "validate_dataset_v2.py",
    ROOT / "evaluation" / "suite" / "build_alt_index.py",
    ROOT / "evaluation" / "suite" / "build_alt_faiss_from_chunks.py",
    ROOT / "evaluation" / "suite" / "verify_phase1_index.py",
    ROOT / "tests" / "test_retrieval_unit.py",
    ROOT / "retrieval.py",
    ROOT / "chunks.pkl",
    ROOT / "bm25_index.pkl",
    ROOT / "faiss_index" / "index.faiss",
    ROOT / "faiss_index" / "index.pkl",
    ROOT / "chunks_alt.pkl",
    ROOT / "bm25_index_alt.pkl",
    ROOT / "faiss_index_alt" / "index.faiss",
    ROOT / "faiss_index_alt" / "index.pkl",
]
LOCK = ROOT / "evaluation" / "requirements-phase1.full.lock.txt"


def digest(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": h.hexdigest(), "bytes": path.stat().st_size}


def locked_versions() -> dict[str, str]:
    values = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, version = line.split("==", 1)
        values[name] = version
    return values


def main() -> None:
    files = [digest(path) for path in FILES if path.exists()]
    for pdf in sorted((ROOT / "books").glob("*.pdf")):
        files.append(digest(pdf))
    locked = locked_versions()
    packages = {}
    for name in locked:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    mismatches = {
        name: {"locked": version, "installed": packages.get(name)}
        for name, version in locked.items()
        if packages.get(name) != version
    }
    if mismatches:
        raise SystemExit(f"Phase 1 lock mismatch: {mismatches}")
    result = {
        "phase": "phase1_freeze_deterministic_corpus",
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "lock_matches_environment": True,
        "files": files,
    }
    OUTPUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)
    print("files", len(files), "packages", len(packages))


if __name__ == "__main__":
    main()
