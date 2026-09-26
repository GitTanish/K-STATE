"""Offline gate for inference-time required-fact extraction.

The abstention rules (router TR8/TR11) operate on required facts, but the
production graph only ever sees a question. So the facts have to be derived at
inference, and their quality bounds how well the production path can abstain.

This scores the extractor against the 123 adjudicated dataset facts. It is a
label-based DIAGNOSTIC: the dataset is the yardstick, never an input to the
extractor. The extractor sees only the question text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
OUTPUT = ROOT / "evaluation" / "results" / "fact_extraction_gate_2026-09-26.json"

STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "with",
    "what", "which", "how", "why", "does", "do", "did", "not", "no", "but", "can",
}


def normalize_math(text: str) -> str:
    result = str(text or "").lower()
    for symbol, replacement in {
        ">=": " ge ", "<=": " le ", "!=": " ne ", "->": " to ", "⩾": " ge ", "≥": " ge ",
        "≤": " le ", "×": " times ", "|": " ", "^": " ",
    }.items():
        result = result.replace(symbol, replacement)
    return result


def tokens(text: str) -> set[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", normalize_math(text))
    return {token for token in normalized.split() if len(token) >= 3 and token not in STOP}


def similarity(left: str, right: str) -> float:
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


META_PATTERNS = re.compile(
    r"^(what|which|who|whose|when|where|why|how)\b|\bthe question\b|\bbeing (asked|compared|considered)\b"
    r"|\bpresupposes\b|\bframing\b",
    re.I,
)


def is_declarative(statement: str) -> bool:
    return not META_PATTERNS.search(str(statement or "").strip())


def match_facts(predicted: list[str], gold: list[str], threshold: float) -> dict[str, Any]:
    """Coverage-based matching.

    Jaccard against an authored paraphrase is the wrong yardstick: it punishes a
    correct restatement in different words. Score the fraction of each gold
    statement's content words that the prediction carries, so a prediction that
    says the same thing in textbook vocabulary still matches.
    """
    pairs: list[tuple[float, int, int]] = []
    for pi, pred in enumerate(predicted):
        for gi, gold_fact in enumerate(gold):
            gold_tokens = tokens(gold_fact)
            if not gold_tokens:
                continue
            score = len(gold_tokens & tokens(pred)) / len(gold_tokens)
            if score >= threshold:
                pairs.append((score, pi, gi))
    pairs.sort(reverse=True)
    used_pred: set[int] = set()
    used_gold: set[int] = set()
    matched: list[dict[str, Any]] = []
    for score, pi, gi in pairs:
        if pi in used_pred or gi in used_gold:
            continue
        used_pred.add(pi)
        used_gold.add(gi)
        matched.append({
            "predicted": predicted[pi],
            "gold": gold[gi],
            "coverage": round(score, 4),
        })
    return {
        "matched": matched,
        "precision": round(len(matched) / len(predicted), 4) if predicted else 0.0,
        "recall": round(len(matched) / len(gold), 4) if gold else 0.0,
        "missed_gold": [gold[i] for i in range(len(gold)) if i not in used_gold],
        "spurious": [predicted[i] for i in range(len(predicted)) if i not in used_pred],
    }


async def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="aicredits:openai/gpt-4o-mini")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--only", default="")
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args()

    # policy.WORKFLOW_POLICY reads these at IMPORT time, so they must be set
    # before policy is imported or the stage silently falls back to Groq.
    import os

    os.environ["STAGE_DOC_GRADING_MODEL"] = args.model
    os.environ["KSTATE_STAGE_CACHE"] = "0"

    from langchain_core.prompts import ChatPromptTemplate

    from fact_recall_decomposed import fact_query
    from models import RequiredFacts
    from model_router import ModelRouter
    from policy import Stage

    router = ModelRouter()

    from graph import all_chunks, hybrid_retriever
    from retrieval import get_doc_hash

    manifest_facts = {
        row["case_id"]: row["required_facts"]
        for row in json.loads(
            (ROOT / "evaluation" / "datasets" / "fact_manifest.json").read_text(encoding="utf-8")
        )["cases"]
    }
    pos_by_hash = {get_doc_hash(doc): index for index, doc in enumerate(all_chunks)}
    per_fact_k = 10

    def retrieval_check(question: dict[str, Any], predicted: list[str]) -> dict[str, Any]:
        """Does each extracted fact retrieve a gold anchor?

        This, not similarity to the authored gold phrasing, is what the
        abstention gate depends on: the facts are used to build retrieval
        queries and to grade support, so a fact that cannot find its own evidence
        is useless to the gate however well it reads.
        """
        gold_positions = {
            anchor["chunk_position"]
            for fact in manifest_facts.get(question["id"], [])
            for anchor in fact.get("gold_anchors") or []
        }
        if not predicted or not gold_positions:
            return {"fact_retrieval_hits": None, "gold_anchor_coverage": None}
        hits = 0
        covered: set[int] = set()
        for fact in predicted:
            docs = hybrid_retriever.hybrid_search(
                fact_query(question, {"statement": fact, "gold_anchors": []}), k=per_fact_k
            )[:per_fact_k]
            positions = {pos_by_hash.get(get_doc_hash(doc)) for doc in docs}
            found = positions & gold_positions
            covered |= found
            if found:
                hits += 1
        return {
            "fact_retrieval_hits": hits,
            "fact_retrieval_total": len(predicted),
            "gold_anchor_coverage": len(covered),
            "gold_anchor_total": len(gold_positions),
        }

    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    questions = data["questions"]
    wanted = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "State the atomic propositions that a correct answer to the question must assert.\n"
            "Write each as a short DECLARATIVE statement of content, not a question and not a "
            "description of the question.\n\n"
            "Rules:\n"
            "- 2 to 4 statements. Split distinct sources, hops, or quantities; merge trivia.\n"
            "- State the CONTENT that must be established. Never restate the question, never "
            "say what is being asked, and never speculate about the question's framing "
            "(e.g. do not write 'the identity of the books being compared').\n"
            "- Use the terminology a textbook would use for that content, not the asker's "
            "phrasing, so each statement is searchable against source text.\n"
            "- If the question asks for a specific number, score, date, named record, or "
            "comparison, include a statement naming that exact quantity as a requirement.\n"
            "- If the question presupposes something the sources may not contain, state that "
            "as a requirement rather than assuming it.\n"
            "- Output JSON conforming strictly to schema properties."
        )),
        ("human", "Question: {question}"),
    ])

    rows: list[dict[str, Any]] = []
    for question in questions:
        if wanted and question["id"] not in wanted:
            continue
        gold = list(question.get("required_facts") or [])
        predicted: list[str] = []
        error = ""
        try:
            result = await router.ainvoke_prompt(
                Stage.DOC_GRADING, prompt, {"question": question["question"]}, RequiredFacts
            )
            predicted = [str(item).strip() for item in (result.facts or []) if str(item).strip()]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        scored = match_facts(predicted, gold, args.threshold)
        retrieval = retrieval_check(question, predicted)
        rows.append({
            "case_id": question["id"],
            "answerability": question["answerability"],
            "category": question["category"],
            "question": question["question"],
            "gold_facts": gold,
            "predicted_facts": predicted,
            "error": error,
            "declarative": [is_declarative(fact) for fact in predicted],
            **scored,
            **retrieval,
        })
        print(
            f"{question['id']} pred={len(predicted)} gold={len(gold)} "
            f"P={scored['precision']:.2f} R={scored['recall']:.2f} {error}",
            flush=True,
        )

    def mean(key: str, subset: list[dict[str, Any]]) -> float:
        values = [row[key] for row in subset if row[key] is not None]
        return round(sum(values) / len(values), 4) if values else 0.0

    answerable = [row for row in rows if row["answerability"] == "answerable"]
    unanswerable = [row for row in rows if row["answerability"] == "unanswerable"]
    thresholds = {}
    for threshold in (0.3, 0.4, 0.5, 0.6):
        rescored = [match_facts(row["predicted_facts"], row["gold_facts"], threshold) for row in rows]
        thresholds[str(threshold)] = {
            "micro_precision": round(
                sum(r["precision"] * len(r["matched"]) for r in rescored)
                / max(1, sum(len(row["predicted_facts"]) for row in rows)),
                4,
            ),
            "micro_recall": round(
                sum(len(r["matched"]) for r in rescored)
                / max(1, sum(len(row["gold_facts"]) for row in rows)),
                4,
            ),
        }
    result = {
        "run_id": uuid.uuid4().hex,
        "model": args.model,
        "label_use": "diagnostic only; the extractor receives only the question text",
        "threshold": args.threshold,
        "n_cases": len(rows),
        "errors": sum(1 for row in rows if row["error"]),
        "mean_predicted_facts": round(sum(len(row["predicted_facts"]) for row in rows) / len(rows), 2) if rows else 0,
        "mean_gold_facts": round(sum(len(row["gold_facts"]) for row in rows) / len(rows), 2) if rows else 0,
        "answerable": {
            "cases": len(answerable),
            "mean_precision": mean("precision", answerable),
            "mean_recall": mean("recall", answerable),
            "cases_full_recall": sum(1 for row in answerable if row["recall"] == 1.0),
        },
        "unanswerable": {
            "cases": len(unanswerable),
            "mean_precision": mean("precision", unanswerable),
            "mean_recall": mean("recall", unanswerable),
        },
        "shape": {
            "declarative_rate": round(
                sum(is_declarative(fact) for row in rows for fact in row["predicted_facts"])
                / max(1, sum(len(row["predicted_facts"]) for row in rows)),
                4,
            ),
            "cases_all_declarative": sum(
                1 for row in rows if row["predicted_facts"] and all(is_declarative(f) for f in row["predicted_facts"])
            ),
        },
        "retrieval_usefulness": {
            "note": "the property the gate depends on: can each extracted fact find its own evidence",
            "facts_retrieving_a_gold_anchor": sum(
                row["fact_retrieval_hits"] or 0 for row in rows
            ),
            "facts_total": sum(row["fact_retrieval_total"] or 0 for row in rows),
            "cases_covering_all_gold_anchors": sum(
                1 for row in rows
                if row["gold_anchor_coverage"] is not None
                and row["gold_anchor_coverage"] == row["gold_anchor_total"]
            ),
            "cases_with_any_gold_anchor_covered": sum(
                1 for row in rows if (row["gold_anchor_coverage"] or 0) > 0
            ),
            "cases_scored": sum(1 for row in rows if row["gold_anchor_coverage"] is not None),
        },
        "threshold_sweep": thresholds,
        "worst_cases": [
            {"case_id": row["case_id"], "recall": row["recall"], "missed": row["missed_gold"][:3]}
            for row in sorted(rows, key=lambda r: r["recall"])[:10]
        ],
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=1))
    print("Wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
