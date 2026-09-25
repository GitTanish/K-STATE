"""Order-shuffled citation repeat for g060/g069."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

from citation_level_probe import chunk_map, state  # noqa: E402
from graph import all_chunks  # noqa: E402
from jev_adapter import JevClient  # noqa: E402

DEEP_DIVE = ROOT / "evaluation" / "results" / "failure_deep_dive_2026-09-23.json"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
ORIGINAL = ROOT / "evaluation" / "results" / "citation_level_probe_2026-09-23.json"
OUTPUT = ROOT / "evaluation" / "results" / "citation_level_probe_shuffled_2026-09-23.json"
TARGETS = ("g060", "g069")
ARMS = ("union10", "union20")


def main() -> None:
    deep = json.loads(DEEP_DIVE.read_text(encoding="utf-8"))
    questions = json.loads(DATASET.read_text(encoding="utf-8"))
    question_map = {row["id"]: row for row in questions["questions"]}
    texts = chunk_map()
    original_data = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    original = {(row["cid"], row["arm"], facet["facet"]): facet for row in original_data["cases"] for facet in row["facets"]}
    try:
        client = JevClient()
    except Exception as exc:
        OUTPUT.write_text(json.dumps({"status": "blocked", "error": str(exc), "new_llm_calls": 0}, indent=1), encoding="utf-8")
        print("Jev unavailable:", exc)
        return
    results = []
    for saved in deep["cases"]:
        if saved["cid"] not in TARGETS:
            continue
        question = question_map[saved["cid"]]["question"]
        facts = list(question_map[saved["cid"]].get("required_facts") or [])
        for arm in ARMS:
            candidates = list(saved["arms"][arm]["candidate_excerpts"])
            for facet_index, facet in enumerate(facts):
                seed = f"{saved['cid']}:{arm}:{facet_index}:2026-09-23"
                rng = random.Random(seed)
                shuffled = list(candidates)
                rng.shuffle(shuffled)
                criteria = {
                    f"C{index:02d}": (
                        f"Chunk {candidate['chunk_id']} directly states or clearly entails "
                        f"the required fact: {facet}."
                    )
                    for index, candidate in enumerate(shuffled)
                }
                criteria["NONE"] = "No supplied chunk explicitly states or clearly entails the required fact."
                result = client.call(
                    state=state(question, facet, shuffled, texts),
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
                        selected = shuffled[int(str(choice)[1:])]["chunk_id"]
                    except (ValueError, IndexError, KeyError):
                        selected = None
                key = (saved["cid"], arm, facet)
                prior = original.get(key, {})
                results.append({
                    "cid": saved["cid"],
                    "arm": arm,
                    "facet": facet,
                    "shuffle_seed": seed,
                    "selected_chunk_id": selected,
                    "citation_found": bool(choice and choice != "NONE"),
                    "raw_answer": answer,
                    "original_selected_chunk_id": prior.get("selected_chunk_id"),
                    "original_citation_found": prior.get("citation_found"),
                    "citation_agrees": selected == prior.get("selected_chunk_id") and bool(choice and choice != "NONE") == prior.get("citation_found"),
                    "jev_meta": result.meta.to_dict(),
                    "api_failure": result.api_failure,
                    "parsing_failure": result.parsing_failure,
                })
    client.close()
    OUTPUT.write_text(json.dumps({
        "meta": {
            "source": DEEP_DIVE.name,
            "targets": list(TARGETS),
            "arms": list(ARMS),
            "new_llm_calls": len(results),
            "new_generation_calls": 0,
            "purpose": "order-shuffled repeat of citation-level probe; retrieval and generation unchanged",
        },
        "cases": results,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)
    for row in results:
        print(row["cid"], row["arm"], row["citation_found"], row["selected_chunk_id"], "agrees", row["citation_agrees"])


if __name__ == "__main__":
    main()
