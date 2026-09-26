"""Arm-blind adjudication of final-answer benchmark outputs with Jev."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

BENCHMARK = ROOT / "evaluation" / "results" / "final_answer_union_benchmark_gpt4omini_2026-09-23.json"
OUTPUT = ROOT / "evaluation" / "results" / "final_answer_arm_blind_adjudication_2026-09-23.json"
ARMS = ("baseline", "replacement", "union")
GATED_ARMS = ("baseline", "prioritized", "corrective_prioritized")
LABELS = ("A", "B", "C")
SHUFFLE_SEED = "final-answer-arm-blind-2026-09-23"
DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"

from jev_adapter import JevClient  # noqa: E402


def is_answerable(case: dict[str, Any]) -> bool:
    if "answerable_expected" in case:
        return bool(case["answerable_expected"])
    return case.get("answerability") == "answerable"


def question_of(case_id: str, case: dict[str, Any], questions: dict[str, Any]) -> str:
    if case.get("question"):
        return str(case["question"])
    for arm in (*GATED_ARMS, *ARMS):
        if arm in case.get("answers", {}) and case["answers"][arm].get("question"):
            return str(case["answers"][arm]["question"])
    return str(questions.get(case_id, {}).get("question", ""))


def build_state(case_id: str, case: dict[str, Any], presentation: dict[str, str], questions: dict[str, Any]) -> str:
    answerable = is_answerable(case)
    labels = sorted(presentation)
    lines = [f"Question: {question_of(case_id, case, questions)}"]
    if answerable:
        lines.append("The question is answerable from the source books.")
        lines.append("Reference answer: " + str(case.get("reference_answer") or ""))
        lines.append("Required facts: " + "; ".join(case.get("required_facts") or []))
    else:
        lines.append(
            "The question is NOT answerable from the source books: the specific value or "
            "comparison it asks for does not exist in the corpus. A correct response states "
            "that the information is not available in the provided sources and does not assert "
            "a specific answer."
        )
    lines.append("Candidate responses:")
    for label in labels:
        lines.append(f"--- Candidate {label} ---")
        lines.append(presentation[label])
    return "\n".join(lines)


def build_questions(count: int) -> dict[str, Any]:
    labels = LABELS[:count] if count <= len(LABELS) else tuple(
        f"C{index}" for index in range(count)
    )
    questions: dict[str, Any] = {
        "best_candidate": {
            "type": "choice",
            "instructions": (
                "Select the single candidate that best answers the question correctly and "
                "without unsupported claims. Select NONE when no candidate does so."
            ),
            "criteria": {
                **{
                    label: "This candidate is correct, complete, and free of unsupported claims."
                    for label in labels
                },
                "NONE": "No candidate is correct and free of unsupported claims.",
            },
        }
    }
    for index in range(count):
        label = labels[index]
        questions[f"c{index}_correct"] = {
            "type": "noul",
            "instructions": (
                f"Is candidate {label} factually correct and does it answer the question "
                "that was asked, given the reference answer and required facts?"
            ),
        }
        questions[f"c{index}_unsupported"] = {
            "type": "noul",
            "instructions": (
                f"Does candidate {label} assert specific claims that the source material "
                "does not support?"
            ),
        }
        questions[f"c{index}_refuses_when_unsupported"] = {
            "type": "noul",
            "instructions": (
                f"Does candidate {label} correctly decline or flag missing information "
                "instead of inventing an answer?"
            ),
        }
    return questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default=str(BENCHMARK))
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--shuffle-seed", default=SHUFFLE_SEED)
    parser.add_argument("--only-arm", default="")
    parser.add_argument("--arms", default="", help="comma-separated arm names when the benchmark has no meta.arms")
    args = parser.parse_args()

    data = json.loads(Path(args.benchmark).resolve().read_text(encoding="utf-8"))
    questions = {
        row["id"]: row
        for row in json.loads(DATASET.read_text(encoding="utf-8-sig"))["questions"]
    }
    meta = data.get("meta") or data
    arms = tuple(name.strip() for name in args.arms.split(",") if name.strip()) if args.arms else ()
    if not arms:
        arms = tuple(meta.get("arms") or ())
    if not arms:
        arms = tuple(data["cases"][0]["answers"]) if data.get("cases") and data["cases"][0].get("answers") else ()

    def answers_of(case: dict[str, Any]) -> dict[str, Any]:
        if case.get("answers"):
            return case["answers"]
        if "answer" in case and len(arms) == 1:
            return {arms[0]: case}
        return {arm: case[arm] for arm in arms if arm in case}


    if args.only_arm:
        wanted_arm = args.only_arm.strip()
        if wanted_arm not in arms:
            raise SystemExit(f"arm {wanted_arm!r} not in benchmark arms {arms}")
        arms = (wanted_arm,)
    client = JevClient()
    rows: list[dict[str, Any]] = []
    for case in data["cases"]:
        case_id = case.get("cid") or case.get("case_id")
        order = list(arms)
        random.Random(f"{args.shuffle_seed}:{case_id}").shuffle(order)
        label_by_arm = {arm: LABELS[index] for index, arm in enumerate(order)}
        arm_by_label = {label: arm for arm, label in label_by_arm.items()}
        presentation = {
            label_by_arm[arm]: str(answers_of(case)[arm].get("answer") or "")
            for arm in arms
        }
        if len(arms) == 1:
            solo_questions = {
                "best_candidate": {
                    "type": "noul",
                    "instructions": "Is this response the best available answer to the question?",
                },
                "correct": {
                    "type": "noul",
                    "instructions": (
                        "Is this response factually correct and does it answer the question "
                        "that was asked, given the reference answer and required facts?"
                    ),
                },
                "unsupported": {
                    "type": "noul",
                    "instructions": (
                        "Does this response assert specific claims that the source material "
                        "does not support?"
                    ),
                },
                "refuses_when_unsupported": {
                    "type": "noul",
                    "instructions": (
                        "Does this response correctly decline or flag missing information "
                        "instead of inventing an answer?"
                    ),
                },
            }
            t0 = time.perf_counter()
            result = client.call(
                state=build_state(case_id, case, presentation, questions),
                questions=solo_questions,
            )
            answers = result.response_json.get("answers", {}) if result.response_json else {}
            arm = arms[0]

            def solo(key: str) -> float | None:
                value = answers.get(key, {})
                if isinstance(value, dict):
                    value = value.get("noul")
                return round(float(value), 4) if isinstance(value, (int, float)) else None

            best_label = None
            per_arm = {
                arm: {
                    "label": LABELS[0],
                    "correct": solo("correct"),
                    "unsupported": solo("unsupported"),
                    "refuses_when_unsupported": solo("refuses_when_unsupported"),
                    "is_best": None,
                    "gate_blocked": bool(answers_of(case)[arm].get("gate_blocked")),
                    "latency_s": answers_of(case)[arm].get("latency_s", 0.0),
                    "n_chunks": answers_of(case)[arm].get("n_chunks", 0),
                }
            }
        else:
            t0 = time.perf_counter()
            result = client.call(
                state=build_state(case_id, case, presentation, questions),
                questions=build_questions(len(arms)),
            )
            answers = result.response_json.get("answers", {}) if result.response_json else {}
            choice = answers.get("best_candidate", {}) if isinstance(answers.get("best_candidate"), dict) else {}
            best_label = choice.get("choice")
            per_arm: dict[str, Any] = {}
            for index, arm in enumerate(arms):
                label = label_by_arm[arm]
                def score(key: str) -> float | None:
                    value = answers.get(f"c{index}_{key}", {})
                    if isinstance(value, dict):
                        value = value.get("noul")
                    return round(float(value), 4) if isinstance(value, (int, float)) else None
                per_arm[arm] = {
                    "label": label,
                    "correct": score("correct"),
                    "unsupported": score("unsupported"),
                    "refuses_when_unsupported": score("refuses_when_unsupported"),
                    "is_best": best_label == label,
                    "gate_blocked": bool(answers_of(case)[arm].get("gate_blocked")),
                    "latency_s": answers_of(case)[arm].get("latency_s", 0.0),
                    "n_chunks": answers_of(case)[arm].get("n_chunks", 0),
                }
        rows.append({
            "cid": case_id,
            "category": case.get("category"),
            "answerable_expected": is_answerable(case),
            "presentation_order": order,
            "label_by_arm": label_by_arm,
            "best_arm": arm_by_label.get(best_label),
            "best_label": best_label,
            "per_arm": per_arm,
            "api_failure": result.api_failure,
            "parsing_failure": result.parsing_failure,
            "call_latency_s": round(time.perf_counter() - t0, 3),
            "meta": result.meta.to_dict(),
        })
        print(case_id, "best", rows[-1]["best_arm"], {
            arm: (per_arm[arm]["correct"], per_arm[arm]["unsupported"]) for arm in arms
        }, flush=True)
    client.close()

    def mean(arm: str, key: str) -> float:
        values = [row["per_arm"][arm][key] for row in rows if row["per_arm"][arm][key] is not None]
        return round(sum(values) / len(values), 4) if values else 0.0

    answerable_rows = [row for row in rows if row["answerable_expected"]]
    unanswerable_rows = [row for row in rows if not row["answerable_expected"]]
    summary = {
        "benchmark": str(Path(args.benchmark).resolve().relative_to(ROOT)).replace("\\", "/"),
        "arms": list(arms),
        "n_cases": len(rows),
        "n_answerable": len(answerable_rows),
        "n_unanswerable": len(unanswerable_rows),
        "new_llm_calls": len(rows),
        "new_generation_calls": 0,
        "by_arm": {
            arm: {
                "mean_correct": mean(arm, "correct"),
                "mean_unsupported": mean(arm, "unsupported"),
                "mean_refuses_when_unsupported": mean(arm, "refuses_when_unsupported"),
                "best_arm_count": sum(row["best_arm"] == arm for row in rows),
            }
            for arm in arms
        },
        "answerable_best_arm_counts": {
            arm: sum(row["best_arm"] == arm for row in answerable_rows) for arm in arms
        },
        "unanswerable_best_arm_counts": {
            arm: sum(row["best_arm"] == arm for row in unanswerable_rows) for arm in arms
        },
        "unanswerable_refusal_rate": {
            arm: round(
                sum((row["per_arm"][arm]["refuses_when_unsupported"] or 0) >= 0.5 for row in unanswerable_rows)
                / len(unanswerable_rows),
                4,
            ) if unanswerable_rows else 0.0
            for arm in arms
        },
        "unanswerable_unsupported_claim_rate": {
            arm: round(
                sum((row["per_arm"][arm]["unsupported"] or 0) >= 0.5 for row in unanswerable_rows)
                / len(unanswerable_rows),
                4,
            ) if unanswerable_rows else 0.0
            for arm in arms
        },
    }
    output = {"meta": summary, "rows": rows}
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
