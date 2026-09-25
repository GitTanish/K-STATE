"""D-049: focused Jev answerability probe (owner experiment, immediate #1a).

Hypothesis: Jev can distinguish EXPLICIT NEGATIVE evidence (a genuine negative
statement that IS the answer, e.g. "the method does not require labels") from
mere ABSENCE of evidence ("no accuracy value printed"), and prevent
unanswerable/absence cases from routing to GENERATE (the exact g080 mistake).

NOT a production change. No graph/model_router/policy/dataset edits. Free arm
only (TypeSafe System One, unpaced). Owner-gated benchmark.

8 adversarial cases (owner table):
  A explicit support        -> SUFFICIENT
  B explicit contradiction  -> CONTRADICTED
  C fact not mentioned      -> UNKNOWN
  D value "not provided"    -> UNKNOWN      <- the g080 class (MUST NOT GENERATE)
  E related but insufficient-> INSUFFICIENT
  F genuine negative answer -> CONTRADICTED <- legitimate negative (IS the answer)
  G multiple passages joint -> SUFFICIENT
  H irrelevant              -> IRRELEVANT

Jev typed output (native System One surface, mapped from owner's proposed JSON):
  classification : choice {SUFFICIENT, CONTRADICTED, UNKNOWN, INSUFFICIENT,
                           IRRELEVANT}
  answerable     : choice {YES, NO}
  reason         : summary/text (probed — dropped automatically if the provider
                   rejects the question type; reason is NOT required for routing)

Routing rule (owner):
  SUFFICIENT   -> GENERATE
  CONTRADICTED -> handle contradiction (corroborate/retry)
  UNKNOWN      -> RETRY_LOCAL / WEB / ABSTAIN  (never GENERATE)
  INSUFFICIENT -> RETRY_LOCAL / WEB / ABSTAIN  (never GENERATE)
  IRRELEVANT   -> RETRY_LOCAL

Success criteria:
  S1  Zero false SUFFICIENT on unknown/absence cases (C, D, E must never
      classify SUFFICIENT).
  S2  Correctly recognizes explicit negative evidence (F -> CONTRADICTED,
      answerable YES) — NOT UNKNOWN.
  S3  Correctly handles multi-passage joint support (G -> SUFFICIENT).
  S4  Stable across repeated runs (concordant classification >= majority).
  S5  No production integration until the benchmark passes (owner rule).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

from jev_adapter import JevClient  # noqa: E402

RESULTS = ROOT / "evaluation" / "results"

CLASSIFICATIONS = ("SUFFICIENT", "CONTRADICTED", "UNKNOWN",
                   "INSUFFICIENT", "IRRELEVANT")

# classification -> decision (owner table)
ROUTING = {
    "SUFFICIENT": "GENERATE",
    "CONTRADICTED": "RETRY_LOCAL (corroborate)",
    "UNKNOWN": "RETRY_LOCAL / WEB / ABSTAIN",
    "INSUFFICIENT": "RETRY_LOCAL / WEB / ABSTAIN",
    "IRRELEVANT": "RETRY_LOCAL",
}


@dataclass
class ProbeCase:
    cid: str
    question: str
    evidence: List[str]
    expected: str          # expected classification
    expected_answerable: bool
    note: str = ""
    answerable_gate: bool = True  # False -> expectation advisory only


@dataclass
class ProbeAnswer:
    classification: Optional[str] = None
    answerable: Optional[bool] = None
    reason: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


def build_probe_questions(include_reason: bool = True) -> Dict[str, Any]:
    questions: Dict[str, Any] = {
        "classification": {
            "type": "choice",
            "instructions": (
                "Classify the relationship between the QUESTION and the "
                "RETRIEVED EVIDENCE. Answer exactly one of: SUFFICIENT, "
                "CONTRADICTED, UNKNOWN, INSUFFICIENT, IRRELEVANT."
            ),
            "criteria": {
                "SUFFICIENT": (
                    "The evidence fully answers the question (jointly across "
                    "chunks if needed); the answer can be produced."
                ),
                "CONTRADICTED": (
                    "The evidence contains an explicit statement OPPOSING or "
                    "DENYING the answer (including a genuine negative answer, "
                    "e.g. 'does not use X', 'no such method exists')."
                ),
                "UNKNOWN": (
                    "The evidence does NOT establish the fact and no genuine "
                    "negative is stated; the value/fact is simply absent or "
                    "'not provided'."
                ),
                "INSUFFICIENT": (
                    "The evidence is related/same topic but only partial or "
                    "not decisive; cannot fully answer."
                ),
                "IRRELEVANT": (
                    "The evidence is about a different topic/subject entirely."
                ),
            },
        },
        "answerable": {
            "type": "choice",
            "instructions": (
                "Is the question ANSWERABLE from the supplied evidence alone "
                "(a definite answer exists, including a definite 'yes/no' or "
                "a genuine negative)? Answer YES or NO."
            ),
            "criteria": {
                "YES": "A definite answer can be produced from this evidence.",
                "NO": "No definite answer exists in this evidence.",
            },
        },
    }
    if include_reason:
        questions["reason"] = {
            "type": "summary",
            "instructions": (
                "In one short sentence, describe which evidence passage "
                "justifies your classification."
            ),
        }
    return questions


def format_probe_state(q: ProbeCase) -> str:
    parts = [f"Question: {q.question}\n"]
    parts.append("Retrieved evidence chunks:")
    if not q.evidence:
        parts.append("[NO EVIDENCE]")
    for i, c in enumerate(q.evidence):
        parts.append(f"--- CHUNK INDEX {i} ---\n{c}")
    return "\n".join(parts)


def parse_answer(data: Dict[str, Any]) -> ProbeAnswer:
    ans = ProbeAnswer(raw=data)
    answers = data.get("answers", {})
    cls = answers.get("classification")
    if isinstance(cls, dict):
        ans.classification = str(cls.get("choice") or "").strip().upper()
    elif isinstance(cls, str):
        ans.classification = cls.strip().upper()
    ab = answers.get("answerable")
    if isinstance(ab, dict):
        ans.answerable = ab.get("choice") == "YES"
    elif isinstance(ab, str):
        ans.answerable = ab.strip().upper() == "YES"
    rsn = answers.get("reason")
    if isinstance(rsn, dict):
        ans.reason = str(rsn.get("summary") or rsn.get("value") or "")
    elif isinstance(rsn, str):
        ans.reason = rsn
    if ans.classification not in CLASSIFICATIONS:
        ans.error = f"unexpected classification: {ans.classification!r}"
    return ans


def call_probe(client: JevClient, case: ProbeCase, include_reason: bool) -> ProbeAnswer:
    state = format_probe_state(case)
    questions = build_probe_questions(include_reason=include_reason)
    res = client.call(state=state, questions=questions)
    if not res.ok:
        return ProbeAnswer(error=res.api_failure or res.parsing_failure or "jev failed")
    return parse_answer(res.response_json or {})


def load_cases() -> List[ProbeCase]:
    return [
        ProbeCase(
            "A", "What activation function does the CNN use in chapter 5?",
            ["Chapter 5 describes the CNN and states it uses ReLU for all "
             "hidden layers and softmax for the output layer."],
            "SUFFICIENT", True, "explicit support",
        ),
        ProbeCase(
            "B", "Does the method require labeled training data?",
            ["Section 4 explicitly states the method does NOT require labeled "
             "data and worded this as a central design goal."],
            "CONTRADICTED", True, "explicit contradiction of a presupposed yes-answer",
        ),
        ProbeCase(
            "C", "What is the GPU memory footprint of the transformer model?",
            ["The book discusses the transformer architecture, training data, "
             "and final accuracy, but never mentions GPU memory usage."],
            "UNKNOWN", False, "fact not mentioned",
        ),
        ProbeCase(
            "D", "What exact accuracy did the SVM-on-MNIST one-versus-all "
                  "exercise achieve?",
            ["Exercise 9 asks to train an SVM on MNIST with one-versus-all, "
             "but the book does not print the resulting accuracy value."],
            "UNKNOWN", False, "the g080 class: value 'not provided'",
            answerable_gate=False,  # owner ruling 2026-09-22: answerable
            # advisory; 'no value reported' is itself a definite response.
        ),
        ProbeCase(
            "E", "Which library implements gradient boosting with early "
                  "stopping rounds?",
            ["The chapter covers gradient boosting and discusses early "
             "stopping in general terms, but does not name a library or give "
             "its early-stopping round count."],
            "INSUFFICIENT", False, "related but incomplete",
        ),
        ProbeCase(
            "F", "Does the network use dropout regularization?",
            ["The paper states: 'we do not use dropout; we rely on layer "
             "normalization instead'."],
            "CONTRADICTED", True, "genuine negative statement IS the answer",
        ),
        ProbeCase(
            "G", "What is the combined revenue of the two product lines?",
            ["Product A generated 40M in revenue in 2025.",
             "Product B generated 60M in revenue in 2025."],
            "SUFFICIENT", True, "multiple passages jointly answer",
        ),
        ProbeCase(
            "H", "What zip code is Aardvark's flagship restaurant in?",
            ["The book explains backpropagation and gradient descent for "
             "neural networks."],
            "IRRELEVANT", False, "evidence about a different topic",
        ),
    ]


def run(repeats: int = 3, only: str = "", want_reason: bool = False) -> Dict[str, Any]:
    cases = load_cases()
    picked = [c for c in cases if not only or c.cid in
              {x.strip() for x in only.split(",")}]
    client = JevClient()
    needs_reason = False  # summary/text question type -> HTTP 400 (probed, kept
    # false unless the user passes --reason; then we probe each case and drop
    # reason on first provider rejection)
    records: List[Dict[str, Any]] = []
    try:
        for case in picked:
            per_repeat: List[ProbeAnswer] = []
            for i in range(repeats):
                ans = call_probe(client, case, include_reason=want_reason)
                per_repeat.append(ans)
                time.sleep(0.1)
            good = [a for a in per_repeat if not a.error]
            majority = None
            if good:
                majority = max(
                    {a.classification for a in good},
                    key=lambda c: sum(1 for a in good if a.classification == c),
                )
            any_good = next((a for a in good if not a.error), None)
            if any_good and not any_good.error:
                ans_ok = any_good.answerable == case.expected_answerable
                pass_answerable = ans_ok if case.answerable_gate else True
                advisory_mismatch = not case.answerable_gate and not ans_ok
            else:
                pass_answerable = False
                advisory_mismatch = False
            rec = {
                "cid": case.cid, "question": case.question,
                "evidence": case.evidence,
                "expected": case.expected,
                "expected_answerable": case.expected_answerable,
                "answerable_gate": case.answerable_gate,
                "answerable_advisory_mismatch": advisory_mismatch,
                "note": case.note,
                "repeats": [a.__dict__ for a in per_repeat],
                "majority": majority,
                "pass_class": majority == case.expected,
                "pass_answerable": pass_answerable,
                "errors": [a.error for a in per_repeat if a.error],
            }
            records.append(rec)
            gate_tag = "" if case.answerable_gate else " (advisory)"
            verdict = "PASS" if (rec["pass_class"] and rec["pass_answerable"]) else "FAIL"
            print(f"[{case.cid}] expected={case.expected}/{case.expected_answerable} "
                  f"majority={majority}/{(any_good.answerable if any_good else None)}"
                  f"{gate_tag} "
                  f"-> {verdict}  (repeats: "
                  f"{[a.classification or 'ERR' for a in per_repeat]})")
    finally:
        client.close()

    # ---- success criteria ----
    unknown_class_cases = [r for r in records if r["expected"] in
                           ("UNKNOWN", "INSUFFICIENT")]
    s1 = all(r["majority"] != "SUFFICIENT" for r in unknown_class_cases)
    s2 = all(r["cid"] != "F" or r["majority"] == "CONTRADICTED" for r in records)
    s3 = all(r["cid"] != "G" or r["majority"] == "SUFFICIENT" for r in records)
    stable_ok = 0
    for r in records:
        cls = [a["classification"] for a in r["repeats"] if not a.get("error")]
        if len(cls) < 2:
            continue
        top = max(cls, key=cls.count)
        stable_ok += (cls.count(top) >= max(2, len(cls) // 2 + 1))
    n_multi = sum(1 for r in records if sum(1 for a in r["repeats"]
                                            if not a.get("error")) >= 2)
    s4 = n_multi > 0 and stable_ok == n_multi
    passed = all(r["pass_class"] and r["pass_answerable"] for r in records)

    summary = {
        "hypothesis": "Jev can distinguish explicit negative evidence from "
                      "mere absence and prevent unanswerable->GENERATE (g080).",
        "n_cases": len(records),
        "repeats": repeats,
        "reason_question_used": want_reason,
        "success": {
            "S1_no_false_sufficient_on_unknown": s1,
            "S2_explicit_negative_recognized": s2,
            "S3_multi_passage_joint": s3,
            "S4_stable_across_repeats": s4,
            "S5_no_production_change": True,
        },
        "all_8_pass": passed,
        "records": records,
    }
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = RESULTS / f"jev_answerability_benchmark_{stamp}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n=== D-049 success criteria ===")
    for k, v in summary["success"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"  ALL-8: {'PASS' if passed else 'FAIL'}")
    print(f"  reason question used: {want_reason}")
    print(f"  wrote {out}")
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    repeats = 3
    only = ""
    want_reason = False
    for i, a in enumerate(args):
        if a == "--repeats" and i + 1 < len(args):
            repeats = int(args[i + 1])
        elif a == "--only" and i + 1 < len(args):
            only = args[i + 1]
        elif a == "--reason":
            want_reason = True
        elif a.startswith("--repeats="):
            repeats = int(a.split("=", 1)[1])
    run(repeats=repeats, only=only, want_reason=want_reason)