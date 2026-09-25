import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

from abstention_gate import facet_asserts_absence, terminal_refusal  # noqa: E402

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"


def unanswerable_facets() -> list[str]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return [
        fact
        for question in data["questions"]
        if question["answerability"] == "unanswerable"
        for fact in question.get("required_facts") or []
    ]


def unanswerable_cases() -> list[dict]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return [question for question in data["questions"] if question["answerability"] == "unanswerable"]


def answerable_facts() -> list[str]:
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return [
        fact
        for question in data["questions"]
        if question["answerability"] == "answerable"
        for fact in question.get("required_facts") or []
    ]


@pytest.mark.parametrize("case", unanswerable_cases(), ids=lambda case: case["id"])
def test_every_negative_probe_case_has_an_absence_asserting_fact(case):
    facts = case.get("required_facts") or []
    flagged = [fact for fact in facts if facet_asserts_absence(fact)]
    assert flagged, f"{case['id']} has no absence-asserting facet: {facts}"


def test_descriptive_near_miss_facts_are_not_flagged_as_absence():
    descriptive = [
        "corpus states only 4.9% top-5 / 4.8% test from the 2015 BN paper",
        "batch normalization IS covered",
        "exercise 9 asks to train SVM on MNIST with one-versus-all",
        "chapter reports RMSE/cross-val scores",
    ]
    for fact in descriptive:
        assert not facet_asserts_absence(fact), fact


@pytest.mark.parametrize("fact", [
    "attention exists only as Bahdanau-style weighted averages over RNNs",
    "'layer normalization' absent from all three books (0 hits)",
    "'xgboost' absent from all three books (0 hits)",
    "'transformer' never used for the architecture (only sklearn transformers)",
    "gradient boosting covered, but not that library or early stopping rounds",
    "no 2018 ImageNet results exist in the books",
])
def test_limiting_and_absence_statements_are_flagged(fact):
    assert facet_asserts_absence(fact), fact


@pytest.mark.parametrize("fact", answerable_facts())
def test_no_answerable_fact_is_mistaken_for_absence(fact):
    assert not facet_asserts_absence(fact), fact


def test_terminal_refusal_on_abstain():
    for rule, expected in (("TR8", "router_TR8"), ("TR11", "router_TR11"), ("TR9a", "triage_abstain")):
        refuse, reason = terminal_refusal({"decision": "ABSTAIN", "rule": rule})
        assert refuse, rule
        assert reason.startswith(expected), (rule, reason)


def test_terminal_refusal_on_generate_is_false():
    refuse, reason = terminal_refusal({"decision": "GENERATE", "coverage": 1.0})
    assert not refuse and reason == "triage_generate"


def test_terminal_refusal_on_absence_facet():
    refuse, reason = terminal_refusal({
        "decision": "RETRY_LOCAL",
        "coverage": 0.5,
        "missing_facets": ["no resulting accuracy value printed in the books"],
    })
    assert refuse and reason.startswith("absence_asserting_facet")


def test_zero_coverage_is_report_only_by_default():
    row = {"decision": "RETRY_LOCAL", "coverage": 0.0, "missing_facets": ["the exact top-5 error beyond 4.9%"]}
    refuse, reason = terminal_refusal(row)
    assert not refuse
    assert reason == "zero_coverage_report_only"


def test_zero_coverage_can_be_enforced_explicitly():
    row = {"decision": "RETRY_LOCAL", "coverage": 0.0, "missing_facets": ["the exact top-5 error beyond 4.9%"]}
    refuse, reason = terminal_refusal(row, enforce_zero_coverage=True)
    assert refuse and reason == "zero_coverage_after_corrective_retrieval"


def test_partial_coverage_retry_still_generates():
    refuse, reason = terminal_refusal({
        "decision": "RETRY_LOCAL",
        "coverage": 0.5,
        "missing_facets": ["NFL: no universal best algorithm"],
    })
    assert not refuse
    assert reason.startswith("retry_local_coverage")


def test_missing_triage_row_refuses_closed():
    refuse, reason = terminal_refusal(None)
    assert refuse and reason == "no_triage_row"
