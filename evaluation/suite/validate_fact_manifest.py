"""Validate the fact-level manifest scaffold against books_v2."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
SCHEMA = ROOT / "evaluation" / "datasets" / "books_v2_fact_manifest.schema.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
COMPAT_MANIFEST = ROOT / "evaluation" / "datasets" / "books_v2_fact_manifest.json"
OUTPUT = ROOT / "evaluation" / "results" / "fact_manifest_validation_2026-09-23.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    from jsonschema import Draft202012Validator

    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--check-index", action="store_true",
                        help="Also resolve every gold chunk_id against the live "
                             "FAISS docstore (content-hash -> UUID). Slow: loads the index.")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--dataset", default=str(DATASET))
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    dataset_path = Path(args.dataset)
    output_path = Path(args.output)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    errors = []
    for error in Draft202012Validator(schema).iter_errors(manifest):
        errors.append({"path": list(error.path), "message": error.message})
    source_by_id = {row["id"]: row for row in dataset["questions"]}
    manifest_by_id = {row["case_id"]: row for row in manifest["cases"]}
    if set(source_by_id) != set(manifest_by_id):
        errors.append({"case_id_sets_differ": True})
    fact_ids = []
    anchor_count = 0
    positive_anchor_count = 0
    negative_anchor_count = 0
    unadjudicated_answerable: list[str] = []
    unadjudicated_unanswerable: list[str] = []
    answerable_facts_without_anchor: list[str] = []
    unanswerable_facts_without_probe: list[str] = []
    anchor_role_errors: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        source = source_by_id.get(case["case_id"])
        if source is None:
            continue
        for fact in case["required_facts"]:
            fact_ids.append(fact["fact_id"])
            anchor_count += len(fact["gold_anchors"])
            positive_anchor_count += sum(anchor["role"] == "positive" for anchor in fact["gold_anchors"])
            negative_anchor_count += sum(anchor["role"] == "negative_probe" for anchor in fact["gold_anchors"])
            legacy = fact["legacy_anchor"]
            if legacy.get("expected_evidence") != source.get("expected_evidence"):
                errors.append({"id": fact["fact_id"], "field": "legacy_anchor.expected_evidence"})
            if case["answerability"] == "answerable":
                expected_roles = {"positive"}
            else:
                expected_roles = {"negative_probe"}
            for anchor in fact["gold_anchors"]:
                if anchor["role"] not in expected_roles:
                    anchor_role_errors.append({"id": fact["fact_id"], "role": anchor["role"]})
            if fact["adjudication_status"] == "adjudicated":
                if case["answerability"] == "answerable" and not fact["gold_anchors"]:
                    answerable_facts_without_anchor.append(fact["fact_id"])
                if case["answerability"] == "unanswerable" and not fact["gold_anchors"]:
                    unanswerable_facts_without_probe.append(fact["fact_id"])
            elif case["answerability"] == "answerable":
                unadjudicated_answerable.append(fact["fact_id"])
            else:
                unadjudicated_unanswerable.append(fact["fact_id"])
    if anchor_role_errors:
        errors.append({"anchor_role_errors": anchor_role_errors})
    if len(fact_ids) != len(set(fact_ids)):
        errors.append({"duplicate_fact_ids": True})
    uuid_re = re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
    )
    gold_ids: list[dict[str, Any]] = []
    for q in dataset["questions"]:
        for cid in q.get("gold_chunk_ids") or []:
            gold_ids.append({"case_id": q["id"], "source": "dataset.gold_chunk_ids", "chunk_id": cid})
        for fact in q.get("fact_anchors") or []:
            for anchor in fact.get("anchors") or []:
                if anchor.get("chunk_id"):
                    gold_ids.append({"case_id": q["id"], "source": "dataset.fact_anchors",
                                     "fact_id": fact.get("fact_id"), "chunk_id": anchor["chunk_id"]})
    for case in manifest["cases"]:
        for fact in case["required_facts"]:
            for anchor in fact["gold_anchors"]:
                if anchor.get("chunk_id"):
                    gold_ids.append({"case_id": case["case_id"], "source": "manifest.gold_anchors",
                                     "fact_id": fact["fact_id"], "chunk_id": anchor["chunk_id"]})
    format_bad = [g for g in gold_ids if not uuid_re.match(g["chunk_id"])]
    if format_bad:
        errors.append({"gold_id_format_invalid": format_bad})
    unresolved: list[dict[str, Any]] = []
    if args.check_index:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from books_claim_benchmark import build_chunk_id_map

        universe = set(build_chunk_id_map().values())
        unresolved = [g for g in gold_ids if g["chunk_id"] not in universe]
        if unresolved:
            errors.append({"gold_ids_unresolved_in_index": unresolved})
    if manifest.get("source_dataset_sha256") != digest(dataset_path):
        errors.append({"source_dataset_hash_mismatch": True})
    stale_dataset = manifest.get("index_fingerprint", {}).get("evaluation/datasets/books_v2.json", {})
    if stale_dataset.get("sha256") != digest(dataset_path):
        errors.append({"stale_dataset_fingerprint_in_index_fingerprint": True})
    for relative, recorded in (manifest.get("pipeline_fingerprint") or {}).items():
        path = ROOT / relative
        if not path.exists():
            errors.append({"pipeline_file_missing": relative})
        elif recorded.get("sha256") != digest(path):
            errors.append({"pipeline_fingerprint_stale": relative})
    for relative, recorded in (manifest.get("index_fingerprint") or {}).items():
        if relative == "evaluation/datasets/books_v2.json" or recorded.get("missing"):
            continue
        path = ROOT / relative
        if path.exists() and recorded.get("sha256") != digest(path):
            errors.append({"index_fingerprint_stale": relative})
    if not COMPAT_MANIFEST.exists() or digest(COMPAT_MANIFEST) != digest(manifest_path):
        errors.append({"compatibility_manifest_mismatch": True})
    answerable_facts = sum(
        len(case["required_facts"])
        for case in manifest["cases"]
        if case["answerability"] == "answerable"
    )
    unanswerable_facts = sum(
        len(case["required_facts"])
        for case in manifest["cases"]
        if case["answerability"] == "unanswerable"
    )
    pending_count = sum(
        fact["adjudication_status"] == "pending"
        for case in manifest["cases"]
        for fact in case["required_facts"]
    )
    expected_answerable_facts = sum(
        len(source.get("required_facts") or [])
        for source in dataset["questions"]
        if source["answerability"] == "answerable"
    )
    expected_unanswerable_facts = sum(
        len(source.get("required_facts") or [])
        for source in dataset["questions"]
        if source["answerability"] == "unanswerable"
    )
    if answerable_facts != expected_answerable_facts:
        errors.append({"answerable_fact_count_mismatch": [answerable_facts, expected_answerable_facts]})
    if unanswerable_facts != expected_unanswerable_facts:
        errors.append({"unanswerable_fact_count_mismatch": [unanswerable_facts, expected_unanswerable_facts]})
    result = {
        "schema_valid": not errors,
        "label_set": manifest.get("label_set"),
        "label_set_sha256": manifest.get("label_set_sha256"),
        "case_count": len(manifest["cases"]),
        "answerable_case_count": sum(case["answerability"] == "answerable" for case in manifest["cases"]),
        "unanswerable_case_count": sum(case["answerability"] == "unanswerable" for case in manifest["cases"]),
        "answerable_fact_count": answerable_facts,
        "unanswerable_fact_count": unanswerable_facts,
        "total_fact_count": len(fact_ids),
        "populated_gold_anchor_count": anchor_count,
        "positive_anchor_count": positive_anchor_count,
        "negative_probe_anchor_count": negative_anchor_count,
        "pending_fact_count": pending_count,
        "gold_chunk_id_count": len(gold_ids),
        "gold_id_format_errors": format_bad,
        "gold_ids_checked_against_index": args.check_index,
        "gold_ids_unresolved_in_index": unresolved,
        "require_complete": args.require_complete,
        "unadjudicated_answerable_fact_ids": unadjudicated_answerable,
        "unadjudicated_unanswerable_fact_ids": unadjudicated_unanswerable,
        "answerable_facts_without_anchor": answerable_facts_without_anchor,
        "unanswerable_facts_without_probe": unanswerable_facts_without_probe,
        "errors": errors,
    }
    complete = (
        pending_count == 0
        and not unadjudicated_answerable
        and not unadjudicated_unanswerable
        and not answerable_facts_without_anchor
        and not unanswerable_facts_without_probe
        and positive_anchor_count == anchor_count - negative_anchor_count
    )
    result["complete"] = complete
    result["passed"] = not errors and (complete if args.require_complete else True)
    output_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
