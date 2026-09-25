"""Citation-level Jev probe for g060 and g069; no retrieval or generation changes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

DEEP_DIVE = ROOT / "evaluation" / "results" / "failure_deep_dive_2026-09-23.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUTPUT = ROOT / "evaluation" / "results" / "citation_level_probe_2026-09-23.json"
TARGETS = ("g060", "g069")
ARMS = ("union10", "union20")

from graph import all_chunks  # noqa: E402
from jev_adapter import JevClient  # noqa: E402


def chunk_map() -> Dict[str, Dict[str, Any]]:
    output = {}
    for doc in all_chunks:
        text = str(getattr(doc, "page_content", "") or "")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        output[digest] = {
            "text": text,
            "metadata": dict(getattr(doc, "metadata", {}) or {}),
        }
    return output


def state(question: str, facet: str, candidates: List[Dict[str, Any]], texts: Dict[str, Dict[str, Any]]) -> str:
    lines = [f"Question: {question}", f"Required fact: {facet}", "Retrieved evidence chunks:"]
    for index, candidate in enumerate(candidates):
        text = texts.get(candidate["content_sha256"], {}).get("text", "")[:1800]
        lines.append(f"--- C{index:02d} chunk_id={candidate['chunk_id']} ---\n{text}")
    return "\n".join(lines)


def probe(case: Dict[str, Any], arm: str, client: JevClient, texts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    question = case["question"]
    candidates = case["arms"][arm]["candidate_excerpts"]
    rows = []
    for facet in case["required_facts"]:
        criteria = {
            f"C{index:02d}": (
                f"Chunk {candidate['chunk_id']} directly states or clearly entails "
                f"the required fact: {facet}."
            )
            for index, candidate in enumerate(candidates)
        }
        criteria["NONE"] = "No supplied chunk explicitly states or clearly entails the required fact."
        result = client.call(
            state=state(question, facet, candidates, texts),
            questions={
                "citation": {
                    "type": "choice",
                    "instructions": (
                        "Select the single supplied chunk that directly cites or clearly "
                        "establishes the required fact. Select NONE if no chunk does so. "
                        "Do not infer a citation from topical similarity alone."
                    ),
                    "criteria": criteria,
                }
            },
        )
        answer = result.response_json.get("answers", {}).get("citation", {}) if result.response_json else {}
        choice = answer.get("choice")
        selected = None
        if choice and choice != "NONE":
            try:
                selected = candidates[int(str(choice)[1:])]["chunk_id"]
            except (ValueError, IndexError, KeyError):
                selected = None
        rows.append({
            "facet": facet,
            "selected_chunk_id": selected,
            "citation_found": bool(choice and choice != "NONE"),
            "raw_answer": answer,
            "jev_meta": result.meta.to_dict(),
            "api_failure": result.api_failure,
            "parsing_failure": result.parsing_failure,
        })
    grade = case["arms"][arm]["grade"]
    return {
        "cid": case["cid"],
        "arm": arm,
        "global_classification": grade.get("classification"),
        "global_answerable": grade.get("answerable_label"),
        "global_route": grade.get("decision"),
        "facets": rows,
    }


def main() -> None:
    deep = json.loads(DEEP_DIVE.read_text(encoding="utf-8"))
    questions = json.loads(DATASET.read_text(encoding="utf-8"))
    question_map = {row["id"]: row for row in questions["questions"]}
    texts = chunk_map()
    cases = []
    for saved in deep["cases"]:
        if saved["cid"] not in TARGETS:
            continue
        case = dict(saved)
        case["question"] = question_map[saved["cid"]]["question"]
        case["required_facts"] = list(question_map[saved["cid"]].get("required_facts") or [])
        cases.append(case)
    try:
        client = JevClient()
    except Exception as exc:
        OUTPUT.write_text(json.dumps({"status": "blocked", "error": str(exc), "new_llm_calls": 0}, indent=1), encoding="utf-8")
        print("Jev unavailable:", exc)
        return
    results = []
    for case in cases:
        results.extend(probe(case, arm, client, texts) for arm in ARMS)
    client.close()
    OUTPUT.write_text(json.dumps({
        "meta": {
            "source": DEEP_DIVE.name,
            "targets": list(TARGETS),
            "arms": list(ARMS),
            "new_llm_calls": len(results) * 3,
            "new_generation_calls": 0,
            "purpose": "citation-level evaluator consistency probe; retrieval and generation unchanged",
        },
        "cases": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)
    for row in results:
        print(row["cid"], row["arm"], row["global_classification"], row["global_route"])
        for facet in row["facets"]:
            print(" ", facet["citation_found"], facet["selected_chunk_id"], facet["facet"])


if __name__ == "__main__":
    main()
