import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "evaluation" / "suite"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from triage_router import (  # noqa: E402
    aggregate_triage,
    compute_deterministic_signals,
    facet_asserts_absence,
)

DATASET = ROOT / "evaluation" / "datasets" / "books_v2.json"
CHUNKS = [
    "BatchNorm with batch_size=1 produces wildly unstable statistics during training.",
    "During inference, BatchNorm uses running statistics accumulated during training.",
    "Using an ensemble of batch-normalized networks, the 2015 paper reached 4.9% top-5 "
    "validation error. No later ImageNet result is reported in this corpus.",
]
SIGNALS = compute_deterministic_signals(
    CHUNKS, "What top-5 error did the batch-normalized ImageNet ensemble reach?"
)


def chat_for(supported: dict[int, float], sufficient: dict[int, float] | None = None) -> dict:
    out: dict = {"question_relevance": {"noul": 0.93}}
    for index in supported:
        out[f"f{index}_supported"] = {"noul": supported[index]}
        out[f"f{index}_contradicted"] = {"noul": 0.02}
        out[f"f{index}_sufficient"] = {"noul": (sufficient or {}).get(index, 0.9)}
        out[f"f{index}_support_type"] = {"choice": "DIRECT"}
    out["answerability_classification"] = {"choice": "INSUFFICIENT"}
    out["answerability_answerable"] = {"choice": "NO"}
    return out


def test_tr11_abstains_when_absence_facet_is_unsupported():
    facets = ["no 2018 ImageNet results exist in the books"]
    diag = aggregate_triage(chat_for({0: 0.10}, {0: 0.10}), facets, SIGNALS)
    assert diag.decision == "ABSTAIN"
    assert diag.rule == "TR11"
    assert diag.answerable is False
    assert diag.absence_unsupported == facets


def test_tr8_still_handles_supported_absence():
    facets = ["no resulting accuracy value printed in the books"]
    diag = aggregate_triage(chat_for({0: 0.95}), facets, SIGNALS)
    assert diag.decision == "ABSTAIN"
    assert diag.rule == "TR8"
    assert diag.absence_facets == facets


def test_tr11_does_not_fire_on_ordinary_partial_coverage():
    facets = ["batch normalization applies to the residual branch"]
    diag = aggregate_triage(chat_for({0: 0.30}, {0: 0.30}), facets, SIGNALS)
    assert diag.decision == "RETRY_LOCAL"
    assert diag.rule != "TR11"


def test_absence_patterns_do_not_fire_on_any_answerable_fact():
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    offenders = [
        fact
        for question in data["questions"]
        if question["answerability"] == "answerable"
        for fact in question.get("required_facts") or []
        if facet_asserts_absence(fact)
    ]
    assert offenders == []


def test_every_unanswerable_case_has_an_absence_asserting_fact():
    data = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    cases = [q for q in data["questions"] if q["answerability"] == "unanswerable"]
    assert cases
    for question in cases:
        facts = question.get("required_facts") or []
        assert any(facet_asserts_absence(fact) for fact in facts), question["id"]
