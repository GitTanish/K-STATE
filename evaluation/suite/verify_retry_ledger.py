"""Verify the retry accounting from the raw attempt ledger before quoting it.

The draft says 39 slots and 79 attempts implies 40 retries. That is only true if
every extra attempt was an operational re-attempt. Check the raw log: count records
per slot, attempts per record, and classify why each extra attempt happened.

Run: .venv/Scripts/python.exe verify_retry_ledger.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
R = ROOT / "evaluation" / "results"
rows = [json.loads(l) for l in (R / "citation_probe_gen_2026-10-12.calls.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()]

by_slot: dict = {}
for r in rows:
    by_slot.setdefault(r["slot"], []).append(r)

total_attempts = 0
first_attempts = 0
internal_retries = 0
resume_rerun_records = 0
resume_attempts = 0
slots_with_internal_retry = 0
slots_with_resume = 0
per_slot = {}

for slot, recs in by_slot.items():
    # records are appended in time order; the LAST valid one is the scored answer
    a = sum(r.get("attempts", 1) for r in recs)
    total_attempts += a
    first_attempts += 1                      # one first attempt per slot
    internal = sum(r.get("attempts", 1) - 1 for r in recs)
    internal_retries += internal
    if any(r.get("attempts", 1) > 1 for r in recs):
        slots_with_internal_retry += 1
    reruns = [r for r in recs if r.get("is_rerun")]
    if reruns:
        slots_with_resume += 1
        resume_rerun_records += len(reruns)
        resume_attempts += sum(r.get("attempts", 1) for r in reruns)
    per_slot[slot] = {"records": len(recs), "attempts": a,
                      "invalid_records": sum(1 for r in recs if not r["answer_valid"])}

print("=" * 78)
print("RETRY LEDGER VERIFICATION")
print("=" * 78)
print(f"  slots                        : {len(by_slot)}")
print(f"  records (incl. invalid)      : {len(rows)}")
print(f"  total API attempts           : {total_attempts}")
print(f"  one first attempt per slot   : {first_attempts}")
print(f"  extra attempts (total)       : {total_attempts - first_attempts}")
print()
print(f"  of which INTERNAL retries within a record: {internal_retries}")
print(f"     (a record's own loop runs up to 3 attempts)")
print(f"  of which RESUME re-run records            : {resume_rerun_records} "
      f"records carrying {resume_attempts} attempts")
print(f"     slots needing a resume re-run: {slots_with_resume}")
print(f"     slots with an internal retry : {slots_with_internal_retry}")
print()
print(f"  invalid records (answer_valid=False): "
      f"{sum(1 for r in rows if not r['answer_valid'])}")
print(f"  invalid records consumed attempts    : "
      f"{sum(r.get('attempts', 1) for r in rows if not r['answer_valid'])}")
print()
# is every extra attempt attributable to an operational failure?
invalid_attempts = sum(r.get("attempts", 1) for r in rows if not r["answer_valid"])
resume_first = resume_attempts  # first attempt of each resume record is an operational retry
attributable = invalid_attempts + resume_first
print(f"  attempts attributable to operational failure: {attributable}")
print(f"     = invalid records' attempts ({invalid_attempts})")
print(f"     + first attempt of each resume record ({resume_first})")
print(f"  remaining unexplained extra attempts       : {total_attempts - first_attempts - attributable}")
print()
print("  per-slot detail (records > 1 or attempts > 1):")
for s, v in sorted(per_slot.items()):
    if v["records"] > 1 or v["attempts"] > 1:
        print(f"     {s:<24} records={v['records']} attempts={v['attempts']} "
              f"invalid={v['invalid_records']}")

(R / "citation_probe_retry_ledger_2026-10-12.json").write_text(json.dumps({
    "slots": len(by_slot), "records": len(rows), "total_attempts": total_attempts,
    "first_attempts_per_slot": first_attempts,
    "extra_attempts": total_attempts - first_attempts,
    "internal_retries": internal_retries,
    "resume_rerun_records": resume_rerun_records,
    "resume_rerun_attempts": resume_attempts,
    "slots_needing_resume": slots_with_resume,
    "invalid_records": sum(1 for r in rows if not r["answer_valid"]),
    "invalid_records_attempts": invalid_attempts,
    "operationally_attributable": attributable,
    "per_slot": per_slot,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'citation_probe_retry_ledger_2026-10-12.json'}")
