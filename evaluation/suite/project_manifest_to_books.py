"""Project the canonical manifest anchors into books_v2.json.

verify_dataset_pipeline.py replays the pipeline and compares anchor counts. It found
141 anchors in the replay against 137 in the shipped books_v2.json. The 4-anchor gap is
in the four adjudicated cases whose fact_anchors were repaired in fact_manifest.json but
never projected into books_v2.json - the same split-brain pattern as the R3 corrections.

fact_manifest.json is the authority (validate_fact_manifest.py enforces it). This is the
one-way projection the task calls for: manifest -> books_v2, never the reverse.

Run: .venv/Scripts/python.exe project_manifest_to_books.py --apply
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(r"C:\Users\Admin\Downloads\K-STATE")
D = ROOT / "evaluation" / "datasets"
MAN = D / "fact_manifest.json"
BV2 = D / "books_v2.json"

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
args = ap.parse_args()

man = json.loads(MAN.read_text(encoding="utf-8"))
bv2 = json.loads(BV2.read_text(encoding="utf-8-sig"))
by_id = {q["id"]: q for q in bv2["questions"]}


def count_anchors(questions):
    return sum(len(fa.get("anchors") or [])
              for q in questions for fa in (q.get("fact_anchors") or []))


before = count_anchors(bv2["questions"])
changed = []
for case in man["cases"]:
    q = by_id.get(case["case_id"])
    if not q:
        continue
    facts = case.get("required_facts") or []
    fa = [{"fact_id": f["fact_id"], "anchors": f.get("gold_anchors") or []}
          for f in facts]
    pos = sorted({a.get("chunk_position") for f in facts
                  for a in (f.get("gold_anchors") or []) if a.get("chunk_position") is not None})
    old = q.get("fact_anchors")
    if old != fa or q.get("gold_chunk_pos") != pos:
        changed.append(case["case_id"])
        q["fact_anchors"] = fa
        q["gold_chunk_pos"] = pos
        q["gold_chunk_ids"] = []
        q["gold_chunk_status"] = ""
        q["gold_chunk_reason"] = ""
        q["required_sources"] = case.get("required_sources") or q.get("required_sources")

after = count_anchors(bv2["questions"])
print(f"anchors in books_v2: {before} -> {after}")
print(f"cases whose fact_anchors were projected: {changed}")
print(f"question_count: {len(bv2['questions'])}")
print(f"answerable: {sum(1 for q in bv2['questions'] if q.get('answerability')=='answerable')} "
      f"unanswerable: {sum(1 for q in bv2['questions'] if q.get('answerability')=='unanswerable')}")

if not args.apply:
    print("\nDRY RUN - nothing written")
    raise SystemExit(0)

bak = D / "books_v2.json.bak_projection"
if not bak.exists():  # ponytail: first apply wins; reconcile_cohorts reads this as the 137-anchor pre-projection baseline
    shutil.copy2(BV2, bak)
BV2.write_text(json.dumps(bv2, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nwrote books_v2.json (backup: .bak_projection)")
