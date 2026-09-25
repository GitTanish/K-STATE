"""Run citation-level Jev adjudication over pending answerable fact candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"
CANDIDATES = ROOT / "evaluation" / "datasets" / "books_v2_fact_anchor_candidates_2026-09-23.json"
CHUNKS = ROOT / "chunks.pkl"
OUTPUT_DIR = ROOT / "evaluation" / "results"

from jev_adapter import JevClient  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_output(args: argparse.Namespace) -> Path:
    if args.output:
        return Path(args.output)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    order = "shuffled" if args.shuffle else "saved"
    return OUTPUT_DIR / f"fact_citation_adjudication_{order}_{stamp}.json"


def main() -> None:
    import pickle

    parser = argparse.ArgumentParser()
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output_path = resolve_output(args)
    if output_path.exists() and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing artifact {output_path}; pass --overwrite to replace it"
        )
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    candidate_data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    candidates_by_fact = {row["fact_id"]: row for row in candidate_data["cases"]}
    chunks = pickle.loads(CHUNKS.read_bytes())
    client = JevClient()
    case_results = []
    for case in manifest["cases"]:
        pending = [
            fact for fact in case["required_facts"]
            if fact["adjudication_status"] == "pending" and case["answerability"] == "answerable"
        ]
        if not pending:
            continue
        positions = []
        fact_positions = {}
        for fact in pending:
            row = candidates_by_fact.get(fact["fact_id"], {})
            selected = []
            for candidate in row.get("candidates", [])[:10]:
                position = candidate["chunk_position"]
                selected.append(position)
            if args.shuffle:
                random.Random(f"{case['case_id']}:{fact['fact_id']}:2026-09-23").shuffle(selected)
            for position in selected:
                if position not in positions:
                    positions.append(position)
            fact_positions[fact["fact_id"]] = selected
        lines = [
            f"Question: {case['question']}",
            "Candidate evidence chunks:",
        ]
        labels = {}
        for index, position in enumerate(positions):
            label = f"C{index:02d}"
            labels[position] = label
            lines.append(f"--- {label} chunk_position={position} ---")
            lines.append(str(chunks[position].page_content)[:1600])
        questions = {}
        for index, fact in enumerate(pending):
            criteria = {
                labels[position]: "This chunk explicitly states or clearly entails the required fact."
                for position in fact_positions[fact["fact_id"]]
            }
            criteria["NONE"] = "No candidate chunk explicitly states or entails the required fact."
            questions[f"f{index}_citation"] = {
                "type": "choice",
                "instructions": (
                    "Select the single chunk that directly establishes the required fact. "
                    "Select NONE when no candidate does so. Do not infer support from topic similarity."
                ),
                "criteria": criteria,
            }
        result = client.call(state="\n".join(lines), questions=questions)
        answers = result.response_json.get("answers", {}) if result.response_json else {}
        fact_results = []
        for index, fact in enumerate(pending):
            answer = answers.get(f"f{index}_citation", {})
            choice = answer.get("choice")
            position = None
            if choice and choice != "NONE":
                position = next((p for p, label in labels.items() if label == choice), None)
            probabilities = answer.get("probabilities") or {}
            choice_probability = probabilities.get(choice) if choice else None
            reported_confidence = answer.get("confidence")
            divergence = None
            if isinstance(choice_probability, (int, float)) and isinstance(reported_confidence, (int, float)):
                divergence = round(reported_confidence - choice_probability, 4)
            fact_results.append({
                "fact_id": fact["fact_id"],
                "statement": fact["statement"],
                "selected_chunk_position": position,
                "citation_found": position is not None,
                "choice": choice,
                "probability_of_choice": choice_probability,
                "reported_confidence": reported_confidence,
                "confidence_minus_choice_probability": divergence,
                "probabilities": probabilities,
            })
        case_results.append({
            "case_id": case["case_id"],
            "question": case["question"],
            "facts": fact_results,
            "api_failure": result.api_failure,
            "parsing_failure": result.parsing_failure,
            "meta": result.meta.to_dict(),
        })
    client.close()
    divergences = [
        row["confidence_minus_choice_probability"]
        for case in case_results
        for row in case["facts"]
        if row["confidence_minus_choice_probability"] is not None
        and abs(row["confidence_minus_choice_probability"]) > 0.01
    ]
    output = {
        "meta": {
            "run_id": uuid.uuid4().hex,
            "source_manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "source_candidates": str(CANDIDATES.relative_to(ROOT)).replace("\\", "/"),
            "input_fingerprints": {
                "evaluation/datasets/fact_manifest.json": digest(MANIFEST),
                "evaluation/datasets/books_v2_fact_anchor_candidates_2026-09-23.json": digest(CANDIDATES),
                "chunks.pkl": digest(CHUNKS),
            },
            "pending_answerable_fact_count": sum(len(row["facts"]) for row in case_results),
            "case_count": len(case_results),
            "new_llm_calls": len(case_results),
            "new_generation_calls": 0,
            "method": "Jev typed chunk citation adjudication; results require deterministic/source verification before promotion",
            "confidence_is_promotion_gate": False,
            "confidence_caveat": (
                "reported_confidence is not the probability of the selected option and is "
                "order-sensitive; promotion requires two-order agreement plus source verification"
            ),
            "confidence_divergence_count": len(divergences),
            "shuffled": args.shuffle,
        },
        "cases": case_results,
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", output_path)
    print("cases", len(case_results), "facts", output["meta"]["pending_answerable_fact_count"])


if __name__ == "__main__":
    main()
