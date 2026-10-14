"""Retry ledger: a MUTUALLY EXCLUSIVE partition that sums to the corner.

Previous version printed overlapping rows (invalid-record attempts + resume-record
attempts are not disjoint: a resume record's own attempts and the invalid record's
attempts describe the same failed slot). The rows summed to 48 over a corner of 40.

This version partitions every one of the 79 attempts into exactly one bucket:

    FINAL records (the scored answer, one per slot)
      - first attempt
      - in-loop retry (attempts 2..n inside the same record)
    SUPERSEDED records (written to the log, later replaced by a resume)
      - all their attempts

    sum(corner) == 79 == FINAL first + FINAL in-loop + SUPERSEDED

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

final_first = final_inloop = superseded = 0
final_slots = 0
slots_multirecord = 0
superseded_records = 0
detail = []

for slot, recs in by_slot.items():
    # the FINAL record is the last valid one, or the last record if none is valid
    valid_idx = [i for i, r in enumerate(recs) if r.get("answer_valid")]
    fi = valid_idx[-1] if valid_idx else len(recs) - 1
    fin = recs[fi]
    final_first += 1
    final_inloop += fin.get("attempts", 1) - 1
    final_slots += 1
    sup = recs[:fi]
    if sup:
        slots_multirecord += 1
        superseded_records += len(sup)
    for r in sup:
        superseded += r.get("attempts", 1)
    if len(recs) > 1 or fin.get("attempts", 1) > 1:
        detail.append((slot, len(recs), fin.get("attempts", 1),
                       [r.get("attempts", 1) for r in sup]))

total = final_first + final_inloop + superseded
corner = sum(r.get("attempts", 1) for r in rows)

print("=" * 84)
print("RETRY LEDGER - MUTUALLY EXCLUSIVE PARTITION")
print("=" * 84)
print(f"  slots                              : {len(by_slot)}")
print(f"  records written to the log         : {len(rows)}")
print(f"  corner (sum of all attempts)       : {corner}")
print()
print(f"  {'bucket':<44}{'attempts':>9}")
print("  " + "-" * 53)
print(f"  {'FINAL records - first attempt per slot':<44}{final_first:>9}")
print(f"  {'FINAL records - in-loop retry (same record)':<44}{final_inloop:>9}")
print(f"  {'SUPERSEDED records - all their attempts':<44}{superseded:>9}")
print("  " + "-" * 53)
print(f"  {'TOTAL':<44}{total:>9}")
print()
assert total == corner, f"partition {total} != corner {corner}"
print(f"  partition sums to the corner: {total} == {corner}  OK")
print()
print(f"  slots whose scored answer is a resume record : {slots_multirecord}")
print(f"  superseded records (all invalid)             : {superseded_records}")
print()
print(f"  of the {superseded} superseded attempts, "
      f"{sum(r.get('attempts',1) for r in rows if not r.get('answer_valid'))} "
      f"were inside records flagged answer_valid=False,")
print(f"  so every superseded record was an invalid one: "
      f"{all(not r.get('answer_valid') for recs in by_slot.values() for r in recs[:-1])}")
print()
print(f"  'Operational retries' in the strict sense (attempts that only ran because")
print(f"   an earlier attempt failed) = in-loop {final_inloop} + superseded {superseded}")
print(f"   = {final_inloop + superseded}")
print(f"  'Retries' loosely = corner - slots = {corner - len(by_slot)}  "
      f"<- this is the number that must NOT be called operational retries")

(R / "citation_probe_retry_ledger_2026-10-12.json").write_text(json.dumps({
    "corner_attempts": corner, "slots": len(by_slot), "records": len(rows),
    "partition": {
        "final_first_attempt_per_slot": final_first,
        "final_inloop_retries": final_inloop,
        "superseded_attempts": superseded,
        "sum": total,
    },
    "partition_is_mutually_exclusive": total == corner,
    "strict_operational_retries": final_inloop + superseded,
    "corner_minus_slots": corner - len(by_slot),
    "slots_scored_from_a_resume_record": slots_multirecord,
    "superseded_records": superseded_records,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\nwrote {R / 'citation_probe_retry_ledger_2026-10-12.json'}")
