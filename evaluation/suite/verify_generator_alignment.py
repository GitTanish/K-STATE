"""Read-only generator-to-books_v2 alignment gate."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "evaluation" / "suite" / "generate_books_v2.py"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"


def main() -> None:
    tree = ast.parse(GENERATOR.read_text(encoding="utf-8-sig"))
    generated = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "case" or len(node.args) < 10:
            continue
        values = [ast.literal_eval(arg) for arg in node.args[:10]]
        keywords = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
        verdict = keywords.get("verdict", "CORRECT")
        generated[values[0]] = {
            "question": values[1],
            "category": values[2],
            "expected_book": values[3],
            "evidence_pages_pdf": values[4] if isinstance(values[4], list) else [values[4]],
            "chapter": values[5][0],
            "topic": values[5][1],
            "expected_evidence": values[6],
            "required_facts": values[7],
            "reference_answer": values[8],
            "difficulty": values[9],
            "expected_verdict": verdict,
            "accept_verdicts": keywords.get("accept", [verdict]),
            "expected_insufficient_behavior": keywords.get(
                "behavior",
                "evaluator scores low -> corrective web merge; refusal if gate blocks",
            ),
            "answerability": keywords.get("answerability", "answerable"),
            "leakage_risk": keywords.get("leakage", "low"),
            "insufficient_supporting_passage": keywords.get("support", ""),
        }
    shipped = {q["id"]: q for q in json.loads(DATASET.read_text(encoding="utf-8-sig"))["questions"]}
    evidence_mismatches = []
    other_mismatches = []
    for qid in sorted(set(generated) | set(shipped)):
        if qid not in generated or qid not in shipped:
            other_mismatches.append({"id": qid, "field": "id_presence"})
            continue
        for field in (
            "question", "category", "expected_book", "evidence_pages_pdf",
            "chapter", "topic", "required_facts", "reference_answer", "difficulty",
            "expected_verdict", "accept_verdicts", "expected_insufficient_behavior",
            "answerability", "leakage_risk", "insufficient_supporting_passage",
        ):
            if generated[qid].get(field) != shipped[qid].get(field):
                other_mismatches.append({
                    "id": qid,
                    "field": field,
                    "generator": generated[qid].get(field),
                    "json": shipped[qid].get(field),
                })
        if generated[qid]["expected_evidence"] != shipped[qid].get("expected_evidence"):
            evidence_mismatches.append(qid)
    result = {
        "generator_cases": len(generated),
        "shipped_cases": len(shipped),
        "expected_evidence_mismatches": evidence_mismatches,
        "other_field_mismatches": other_mismatches,
        "evidence_gate_passed": not evidence_mismatches,
    }
    print(json.dumps(result, indent=1))
    if evidence_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
