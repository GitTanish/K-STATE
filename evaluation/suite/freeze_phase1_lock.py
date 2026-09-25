"""Freeze the complete current environment for the Phase 1 reproducibility gate."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "evaluation" / "requirements-phase1.full.lock.txt"


def main() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    lines = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip() and not line.startswith("WARNING:")
    ]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT, "packages", len(lines))


if __name__ == "__main__":
    main()
