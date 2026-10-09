"""Inspect what the SQLite checkpoint actually persists.

Per the audit guidance: don't purge blindly. Check whether the raw question is
in there at all, and in which table, before deciding anything.

Run: .venv/Scripts/python.exe evaluation/suite/inspect_checkpoint.py
"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    db_path = ROOT / "kstate_checkpoints.sqlite"
    if not db_path.exists():
        print("no checkpoint DB")
        return

    size_mb = db_path.stat().st_size / 1e6
    db = sqlite3.connect(db_path)
    tables = [r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    print(f"checkpoint DB: {size_mb:.1f} MB, tables={tables}")

    findings = []
    for t in tables:
        n = db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        cols = [c[1] for c in db.execute(f"PRAGMA table_info({t})").fetchall()]
        print(f"\n  {t}: {n} rows, columns={cols}")

        # Does any row contain the literal word 'question'?
        row = db.execute(f"SELECT * FROM {t} LIMIT 1").fetchone()
        if row is None:
            continue
        blob = " ".join(str(x) for x in row if x is not None)
        has_question = "question" in blob.lower()
        print(f"    sample row contains 'question': {has_question}")
        print(f"    sample size: {len(blob)} chars")

        if has_question:
            # Show the surrounding context so we know what is stored
            idx = blob.lower().find("question")
            print(f"    context: ...{blob[max(0,idx-40):idx+160]}...")
            findings.append({"table": t, "rows": n, "stores_question": True,
                             "sample_excerpt": blob[max(0, idx-40):idx+160]})
        else:
            findings.append({"table": t, "rows": n, "stores_question": False})

    db.close()

    out = ROOT / "evaluation" / "results" / "checkpoint_inspection_2026-10-07.json"
    out.write_text(json.dumps({"size_mb": round(size_mb, 1), "tables": findings}, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
