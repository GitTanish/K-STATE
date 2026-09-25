"""Verify a clean Phase 1 environment against the full lock and PDF page contract."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
LOCK = ROOT / "evaluation" / "requirements-phase1.full.lock.txt"
BOOK = ROOT / "books" / "book1.pdf"


def locked() -> dict[str, str]:
    values = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, version = line.split("==", 1)
            values[name] = version
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "evaluation" / "results" / "phase1_fresh_env_verification_2026-09-23.json"))
    args = parser.parse_args()
    expected = locked()
    installed = {}
    mismatches = {}
    for name, version in expected.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        installed[name] = actual
        if actual != version:
            mismatches[name] = {"expected": version, "actual": actual}
    import pymupdf4llm
    pages = pymupdf4llm.to_markdown(str(BOOK), pages=[131], page_chunks=True)
    page_metadata = pages[0].get("metadata", {}) if pages else {}
    page_number = page_metadata.get("page_number")
    book_hash = hashlib.sha256(BOOK.read_bytes()).hexdigest()
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "lock_file": str(LOCK),
        "locked_package_count": len(expected),
        "package_mismatches": mismatches,
        "pymupdf4llm_version": importlib.metadata.version("pymupdf4llm"),
        "probe_page_index_zero_based": 131,
        "probe_metadata": page_metadata,
        "probe_page_number": page_number,
        "probe_page_number_passed": page_number == 132,
        "book1_sha256": book_hash,
        "passed": not mismatches and page_number == 132,
    }
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({
        "passed": result["passed"],
        "package_mismatches": len(mismatches),
        "probe_page_number": page_number,
        "locked_package_count": len(expected),
    }, indent=1))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
