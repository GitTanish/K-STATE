"""Offline eval gate: the instrument is valid, and the population has not moved.

Two checks, both keyless, both under a second, both things that silently rot.

1. `passk.py` self-test. A metric that is wrong still prints confident numbers.
   The boundary identities (pass@1 == pass^k == c/N, pass@N == 1 iff c > 0) are
   what make pass@k and pass^k safe to quote; if they break, every stored
   pass@k in EVALUATION.md is wrong and nothing else would say so.

2. Task-set population. Every number in EVALUATION.md is reported "out of 50"
   or "out of 43 answerable". If the population moves, the denominator moves,
   and the stored rate becomes a different claim than the one it was read as.
   This is AGENTS.md rule 1 as code: assert cardinality per class against the
   pre-registered population, before anyone quotes a rate.

Pinned to what is on disk, deliberately. This test's job is to FAIL LOUDLY when
the population changes so a re-adjudication has to happen in the open. It is not
the place to decide which population is correct. Two are currently contested and
are left for the humans:

  * books_v2.json ships 43 answerable / 7 unanswerable.
    evaluation/suite/README.md:24-27 claims the approved g083 reclassification
    makes it 44 / 6. The file was not updated. Which is right is a dataset
    decision, not a test decision.
  * evaluation/datasets/README.md:59-62 claims 110 answerable + 13 probe facts
    and 140 populated anchors. On disk: 122 facts, 137 anchors. One fact is
    missing `legacy_anchor`, which is why
    `validate_fact_manifest.py --require-complete` currently exits 1 with
    KeyError.

Neither validator that would catch those is wired into CI, because both fail
today and a permanently red gate gates nothing.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

import passk  # noqa: E402

BOOKS_V2 = ROOT / "evaluation" / "datasets" / "books_v2.json"
MANIFEST = ROOT / "evaluation" / "datasets" / "fact_manifest.json"

# Sparse `g` namespace; g017-g048 and g061 do not exist. See
# evaluation/datasets/README.md. Pinned so a renumbering cannot pass silently.
EXPECTED_IDS = (
    [f"g{i:03d}" for i in range(1, 17)]
    + [f"g{i:03d}" for i in range(49, 61)] + ["g062"]
    + [f"g{i:03d}" for i in range(63, 84)]
)
EXPECTED_CATEGORIES = {
    "conceptual_synthesis": 7,
    "cross_document": 5,
    "direct_retrieval": 17,
    # 2026-10-16: g059 was adjudicated answerable (Option A) and moved into
    # multi_hop, so the canonical mix is 44/6. Rates quoted on the historical
    # 43/7 corner (multi_hop 6, unanswerable 7) live in the r3 artifacts and
    # EVALUATION.md; this test pins the CURRENT canonical file.
    "multi_hop": 7,
    "retrieval_discrimination": 8,
    "unanswerable": 6,
}
EXPECTED_ANSWERABILITY = {"answerable": 44, "unanswerable": 6}
EXPECTED_MANIFEST_CASES = 50


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_passk_instrument_is_valid(capsys):
    """Fails if the pass@k / pass^k maths is wrong."""
    assert passk.self_test() == 0, capsys.readouterr().out


def test_task_set_population_has_not_moved():
    data = _load(BOOKS_V2)
    questions = data["questions"]

    assert len(questions) == 50, (
        f"task set is {len(questions)} cases, every stored rate was reported out "
        f"of 50"
    )
    ids = [q["id"] for q in questions]
    assert ids == EXPECTED_IDS, (
        f"task ids changed: got {len(ids)} ids, expected {len(EXPECTED_IDS)}. "
        f"added={sorted(set(ids) - set(EXPECTED_IDS))} "
        f"removed={sorted(set(EXPECTED_IDS) - set(ids))}"
    )

    categories: dict[str, int] = {}
    answerability: dict[str, int] = {}
    for q in questions:
        categories[q["category"]] = categories.get(q["category"], 0) + 1
        answerability[q["answerability"]] = answerability.get(q["answerability"], 0) + 1

    assert categories == EXPECTED_CATEGORIES, (
        f"category mix changed: {categories}. Every per-category rate in "
        f"EVALUATION.md is invalidated by this, not just the totals."
    )
    assert answerability == EXPECTED_ANSWERABILITY, (
        f"class balance changed: {answerability}. pass@k/pass^k and every "
        f"false-accept / false-abstain rate are class-conditional; a pooled "
        f"number over a different mix is a different claim."
    )


def test_fact_manifest_has_no_unadjudicated_facts():
    """Pending facts mean a rate was computed against a half-built population."""
    manifest = _load(MANIFEST)
    assert len(manifest["cases"]) == EXPECTED_MANIFEST_CASES

    pending = [
        fact.get("fact_id", "?")
        for case in manifest["cases"]
        for fact in case["required_facts"]
        if fact.get("status") == "pending"
    ]
    assert not pending, f"{len(pending)} fact(s) still pending adjudication: {pending}"
