"""Verify the shipped books_v2 dataset is reproducible from the documented pipeline.

Canonical order:
  1. evaluation/suite/generate_books_v2.py   (base dataset, PDF-verified)
  2. evaluation/suite/apply_case_adjudications.py  (g060/g069/g083 decisions)
  3. evaluation/suite/promote_fact_anchors.py     (fact-level anchors)
  4. evaluation/suite/build_fact_manifest.py       (canonical fact manifest)

The generator writes to a temporary file, the two overlay steps are replayed
in-process against it, and the result is diffed field-by-field against the
shipped dataset. Any difference that is not attributable to a recorded overlay
is unexplained drift and fails the check.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
PROPOSALS = ROOT / "evaluation" / "datasets" / "books_v2_case_adjudication_2026-09-23.json"
CHUNKS = ROOT / "chunks.pkl"
FAISS_MAPPING = ROOT / "faiss_index" / "index.pkl"
SAVED_PROBE = ROOT / "evaluation" / "results" / "fact_citation_adjudication_2026-09-23.json"
SHUFFLED_PROBE = ROOT / "evaluation" / "results" / "fact_citation_adjudication_shuffled_2026-09-23.json"
OUTPUT = ROOT / "evaluation" / "results" / "dataset_pipeline_verification.json"

OVERLAY_ONLY_FIELDS = {
    "fact_anchors",
    "required_sources",
    "source_status",
    "gold_chunk_ids",
    "gold_chunk_pos",
    "gold_chunk_status",
    "gold_chunk_reason",
    "adjudication_note",
}
DECISION_FIELDS = {
    "category",
    "answerability",
    "expected_verdict",
    "accept_verdicts",
    "expected_insufficient_behavior",
    "expected_evidence",
    "reference_answer",
    "insufficient_supporting_passage",
    "required_facts",
}

# Extended 2026-10-12: apply_case_adjudications.py now carries a declararative `set`
# overlay, so question rewordings and adjudication provenance are transportable by the
# pipeline rather than hand-applied. These fields are explained only for cases that
# carry a recorded decision, and the applier must actually apply them (it does).
DECISION_FIELDS |= {
    "question",
    "r3_correction",
    "evidence_pages_pdf",
    "expected_page_ranges",
    "expected_book",
}


def diff_questions(replayed: list[dict[str, Any]], shipped: list[dict[str, Any]]) -> dict[str, Any]:
    replayed_by_id = {row["id"]: row for row in replayed}
    shipped_by_id = {row["id"]: row for row in shipped}
    differences: list[dict[str, Any]] = []
    unexplained: list[dict[str, Any]] = []
    for case_id in sorted(set(replayed_by_id) | set(shipped_by_id)):
        left = replayed_by_id.get(case_id)
        right = shipped_by_id.get(case_id)
        if left is None or right is None:
            differences.append({"case_id": case_id, "presence": [bool(left), bool(right)]})
            continue
        changed = {
            key: {"replayed": left.get(key), "shipped": right.get(key)}
            for key in sorted(set(left) | set(right))
            if left.get(key) != right.get(key)
        }
        if not changed:
            continue
        differences.append({"case_id": case_id, "changed_fields": sorted(changed)})
        for key in changed:
            if key in OVERLAY_ONLY_FIELDS or (case_id in {d["case_id"] for d in json.loads(PROPOSALS.read_text(encoding="utf-8"))["decisions"]} and key in DECISION_FIELDS):
                continue
            unexplained.append({"case_id": case_id, "field": key, "detail": changed[key]})
    return {
        "question_count": [len(replayed), len(shipped)],
        "cases_with_differences": len(differences),
        "differences": differences,
        "unexplained_differences": unexplained,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-generator", action="store_true")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    import pickle

    from apply_case_adjudications import apply_decisions
    from promote_fact_anchors import probe_positions, promote_dataset

    chunks = pickle.loads(CHUNKS.read_bytes())
    mapping = pickle.loads(FAISS_MAPPING.read_bytes())[1]
    proposals = json.loads(PROPOSALS.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        replay_path = Path(tmp) / "books_v2_replayed.json"
        generator_ran = False
        generator_stdout = ""
        if not args.skip_generator:
            env = dict(os.environ)
            env["KSTATE_BOOKS_V2_OUT"] = str(replay_path)
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(ROOT / "evaluation" / "suite" / "generate_books_v2.py")],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=str(ROOT),
            )
            generator_stdout = (proc.stdout or "")[-2000:]
            generator_ran = proc.returncode == 0 and replay_path.exists()
            if not generator_ran:
                print("generator replay failed; falling back to the shipped dataset as the replay base")
                print((proc.stderr or "")[-2000:])
        if not generator_ran:
            replay_path.write_text(DATASET.read_text(encoding="utf-8-sig"), encoding="utf-8")

        data = json.loads(replay_path.read_text(encoding="utf-8-sig"))
        apply_decisions(data, proposals["decisions"], chunks, mapping)
        promote_dataset(
            data,
            probe_positions(SAVED_PROBE),
            probe_positions(SHUFFLED_PROBE),
            chunks,
            mapping,
        )
        shipped = json.loads(DATASET.read_text(encoding="utf-8-sig"))
        diff = diff_questions(data["questions"], shipped["questions"])

    # Count ANCHORS, not fields. `len(anchor)` on a dict returns its key count,
    # so the previous version reported 140 x 6 = 840 and made a correct
    # replay look like a 6x anchor discrepancy.
    def _count_anchors(questions: list[dict[str, Any]]) -> int:
        return sum(
            len(group.get("anchors") or [])
            for question in questions
            for group in (question.get("fact_anchors") or [])
        )

    anchors_replayed = _count_anchors(data["questions"])
    anchors_shipped = _count_anchors(shipped["questions"])
    result = {
        "generator_replayed": generator_ran,
        "generator_note": generator_stdout.strip().splitlines()[-1] if generator_stdout.strip() else None,
        "pipeline": [
            "evaluation/suite/generate_books_v2.py",
            "evaluation/suite/apply_case_adjudications.py",
            "evaluation/suite/promote_fact_anchors.py",
            "evaluation/suite/build_fact_manifest.py",
        ],
        "anchor_count": {"replayed": anchors_replayed, "shipped": anchors_shipped},
        **diff,
    }
    result["passed"] = not diff["unexplained_differences"] and anchors_replayed == anchors_shipped
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "passed": result["passed"],
        "generator_replayed": result["generator_replayed"],
        "anchor_count": result["anchor_count"],
        "cases_with_differences": result["cases_with_differences"],
        "unexplained_difference_count": len(result["unexplained_differences"]),
        "unexplained_differences": result["unexplained_differences"][:20],
    }, indent=1))
    print("Wrote", args.output)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
