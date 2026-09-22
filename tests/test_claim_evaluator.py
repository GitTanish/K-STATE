"""Unit tests for the claim-level evaluator (evaluation/suite/claim_evaluator.py).

Covers: deterministic evidence signals, token/coverage heuristics, quote and
identity consistency constraints on LLM output, the deterministic aggregation
rules (R1-R7), fail-closed behavior, and phantom/malformed output handling.
"""
import os
import sys
from unittest.mock import AsyncMock

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evaluation.suite.claim_evaluator import (  # noqa: E402
    RELATED_COVERAGE_THRESHOLD,
    BatchedClaimVerification,
    ClaimVerification,
    aggregate_claims,
    compute_deterministic_signals,
    constrain_claim_results,
    evaluate_claims,
    info_tokens,
    squash,
    token_coverage,
    whitespace_norm,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------------------
# Normalization + token heuristics
# ---------------------------------------------------------------------------

def test_squash_fuses_damage():
    assert squash("Evi-\ndence  lower bound") == "evidence lower bound"
    assert squash("(bias)^2 + variance") == "bias 2 variance"


def test_whitespace_norm_is_case_and_space_insensitive():
    assert whitespace_norm("  Student's  T-Distribution ") == "student's t-distribution"


def test_info_tokens_numbers_acronyms_and_long_words():
    toks = set(info_tokens("dropout is an ML method with O(k x n) cost = 12"))
    assert "12" in toks
    assert "dropout" in toks


def test_info_tokens_keeps_acronyms_and_numbers():
    low = set(info_tokens("BN reduces covariate shift; cost O(k x n) per 12 samples"))
    assert "bn" in low
    assert "12" in low


def test_info_tokens_drops_function_words_and_short_words():
    low = set(info_tokens("the cat and dog"))
    assert not ({"the", "cat", "dog"} & low)


def test_token_coverage_ratio():
    cov = token_coverage("gradient descent minimizes loss", "gradient descent is the loss minimizer")
    assert 0.0 < cov <= 1.0
    assert token_coverage("pooling invariant", "preheat the oven") == 0.0


# ---------------------------------------------------------------------------
# Deterministic evidence signals
# ---------------------------------------------------------------------------

def test_signals_empty_evidence():
    sig = compute_deterministic_signals([], ["some claim"])
    assert sig.has_evidence is False
    assert sig.chunk_count == 0


def test_signals_related_threshold():
    claims = ["batch normalization differs from layer normalization"]
    chunks = ["Batch normalization applies a normalization step that re-centers and re-scales activations."]
    sig = compute_deterministic_signals(chunks, claims, question="")
    assert sig.related is True
    assert sig.related_value >= RELATED_COVERAGE_THRESHOLD


def test_signals_not_related_on_topic_mismatch():
    claims = ["preheat the oven and sift the flour into the batter"]
    chunks = ["Gradient descent updates parameters toward the negative gradient."]
    sig = compute_deterministic_signals(chunks, claims)
    assert sig.related is False


def test_signals_gold_chunk_present_and_rank():
    chunks = ["a", "b", "gold text here"]
    sig = compute_deterministic_signals(
        chunks, ["claim"], gold_chunk_ids=["gold-1"], chunk_ids=["x", "y", "gold-1"]
    )
    assert sig.gold_chunk_present is True
    assert sig.gold_chunk_rank == 2


def test_signals_gold_chunk_absent():
    sig = compute_deterministic_signals(
        ["a"], ["claim"], gold_chunk_ids=["gold-1"], chunk_ids=["x"]
    )
    assert sig.gold_chunk_present is False
    assert sig.gold_chunk_rank is None


# ---------------------------------------------------------------------------
# Consistency constraints on LLM output
# ---------------------------------------------------------------------------

def make_batch(specs):
    return [ClaimVerification(**s) for s in specs]


def test_constraint_rejects_invalid_status():
    chunks = ["Gradient descent is iterative."]
    raw = make_batch([{"claim_id": "c0", "claim_text": "gradient descent is iterative",
                       "status": "MAYBE"}])
    res, notes = constrain_claim_results(chunks, ["gradient descent is iterative"], raw)
    assert res[0].status == "MISSING"
    assert any("status out of enum" in n for n in res[0].notes)


def test_constraint_rejects_claim_rewrite():
    chunks = ["Gradient descent is iterative."]
    raw = make_batch([{"claim_id": "c0", "claim_text": "completely different claim text",
                       "status": "SUPPORTED", "evidence_chunk_ids": [0],
                       "evidence_quote": "Gradient descent is iterative."}])
    res, _ = constrain_claim_results(chunks, ["gradient descent is iterative"], raw)
    assert res[0].status == "MISSING"
    assert any("echo mismatch" in n for n in res[0].notes)


def test_constraint_downgrades_unverifiable_quote():
    chunks = ["One piece of evidence text."]
    raw = make_batch([{"claim_id": "c0", "claim_text": "ev says a thing",
                       "status": "SUPPORTED", "evidence_chunk_ids": [0],
                       "evidence_quote": "This sentence is not in the chunk."}])
    res, notes = constrain_claim_results(chunks, ["ev says a thing"], raw)
    assert res[0].status == "PARTIAL"
    assert res[0].quote_verified is False


def test_constraint_downgrades_partial_without_quote():
    chunks = ["Evidence about the topic, close but not exact."]
    raw = make_batch([{"claim_id": "c0", "claim_text": "claim about the topic",
                       "status": "PARTIAL", "evidence_chunk_ids": [0],
                       "evidence_quote": ""}])
    res, _ = constrain_claim_results(chunks, ["claim about the topic"], raw)
    assert res[0].status == "MISSING"


def test_constraint_accepts_verified_quote():
    chunks = ["The learning rate controls step size."]
    raw = make_batch([{"claim_id": "c0", "claim_text": "learning rate controls step",
                       "status": "SUPPORTED", "evidence_chunk_ids": [0],
                       "evidence_quote": "learning rate controls step size"}])
    res, _ = constrain_claim_results(chunks, ["learning rate controls step"], raw)
    assert res[0].status == "SUPPORTED"
    assert res[0].quote_verified is True


def test_constraint_drops_phantom_claims():
    chunks = ["a"]
    raw = make_batch([{"claim_id": "c9", "claim_text": "phantom", "status": "SUPPORTED"}])
    res, notes = constrain_claim_results(chunks, ["real claim"], raw)
    assert any("phantom" in n for n in notes)
    assert res[0].status == "MISSING"  # real claim not returned


def test_constraint_drops_out_of_range_chunk_ids():
    chunks = ["real chunk text."]
    raw = make_batch([{"claim_id": "c0", "claim_text": "real claim",
                       "status": "SUPPORTED", "evidence_chunk_ids": [3], "evidence_quote": "real chunk text."}])
    res, notes = constrain_claim_results(chunks, ["real claim"], raw)
    assert any("out-of-range" in n for n in notes)
    assert res[0].status == "SUPPORTED"  # quote still verifiable against all chunks
    assert res[0].evidence_chunk_ids == []


def test_constraint_ignores_duplicate_claim_results():
    chunks = ["a"]
    raw = make_batch([{"claim_id": "c0", "claim_text": "claim a", "status": "SUPPORTED"},
                      {"claim_id": "c0", "claim_text": "claim a", "status": "MISSING"}])
    res, notes = constrain_claim_results(chunks, ["claim a"], raw)
    assert any("duplicate" in n for n in notes)


# ---------------------------------------------------------------------------
# Deterministic aggregation
# ---------------------------------------------------------------------------

def agg(chunks, claims, statuses, answerable=True, related=False, signal_over=None):
    sig = signal_over or compute_deterministic_signals(chunks, claims)
    results = [
        type("CR", (), {"claim_index": i, "status": s, "evidence_chunk_ids": [],
                        "evidence_quote": "", "quote_verified": True, "confidence": 0.5,
                        "reason": "", "notes": []})
        for i, s in enumerate(statuses)
    ]
    return aggregate_claims(chunks, claims, results, sig, answerable=answerable)


def test_aggregate_R1_no_evidence_incorrect():
    ev = agg([], ["c"], ["SUPPORTED"])
    assert ev.verdict == "INCORRECT"
    assert ev.rule == "R1"


def test_aggregate_R2_all_supported_correct():
    ev = agg(["evidence"], ["c0", "c1"], ["SUPPORTED", "SUPPORTED"])
    assert ev.verdict == "CORRECT"
    assert ev.rule == "R2"


def test_aggregate_R3_partial_support_ambiguous():
    ev = agg(["evidence"], ["c0", "c1"], ["SUPPORTED", "MISSING"])
    assert ev.verdict == "AMBIGUOUS"
    assert ev.rule == "R3"


def test_aggregate_R4_related_but_unsupported_ambiguous():
    chunks = ["Batch normalization re-centers and re-scales hidden unit activations."]
    claims = ["layer normalization differs from batch normalization"]
    sig = compute_deterministic_signals(chunks, claims)
    assert sig.related is True
    ev = agg(chunks, claims, ["MISSING"], signal_over=sig)
    assert ev.verdict == "AMBIGUOUS"
    assert ev.rule == "R4"


def test_aggregate_R5_contradiction_blocks_correct():
    ev = agg(["evidence"], ["c"], ["CONTRADICTED"])
    assert ev.verdict == "AMBIGUOUS"
    assert ev.rule == "R5"
    ev2 = agg(["evidence"], ["c0", "c1"], ["SUPPORTED", "CONTRADICTED"])
    assert ev2.verdict == "AMBIGUOUS"
    assert ev2.rule == "R5"


def test_aggregate_R6_nothing_incorrect():
    chunks = ["preheat the oven"]
    claims = ["gradient descent minimizes loss"]
    sig = compute_deterministic_signals(chunks, claims)
    assert sig.related is False
    ev = agg(chunks, claims, ["MISSING"], signal_over=sig)
    assert ev.verdict == "INCORRECT"
    assert ev.rule == "R6"


def test_aggregate_R7_unanswerable_unsupported():
    ev = agg(["evidence"], ["c"], ["MISSING"], answerable=False)
    assert ev.verdict == "UNSUPPORTED"
    assert ev.rule == "R7"


def test_aggregate_no_claims_incorrect():
    ev = agg(["evidence"], [], [])
    assert ev.verdict == "INCORRECT"
    assert ev.rule == "R0"


def test_aggregate_support_scores():
    ev = agg(["evidence"], ["c0", "c1", "c2", "c3"],
             ["SUPPORTED", "PARTIAL", "MISSING", "MISSING"])
    assert abs(ev.support - 0.375) < 1e-9


# ---------------------------------------------------------------------------
# End-to-end orchestration (stubbed router)
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_evaluate_claims_end_to_end():
    class StubRouter:
        def __init__(self, resp):
            self._resp = resp
        async def ainvoke_prompt(self, stage, prompt, payload, schema, config=None):
            self.stage = stage
            return self._resp

    chunks = ["The learning rate controls step size."]
    claims = ["learning rate controls step size"]
    resp = BatchedClaimVerification(claims=[
        ClaimVerification(claim_id="c0", claim_text=claims[0], status="SUPPORTED",
                          evidence_chunk_ids=[0], evidence_quote="learning rate controls step size",
                          confidence=0.95, reason="direct statement"),
    ])
    ev = await evaluate_claims(StubRouter(resp), "what controls step size", chunks, claims)
    assert ev.verdict == "CORRECT"
    assert ev.rule == "R2"
    assert ev.claim_results[0].quote_verified is True
    assert ev.claim_results[0].confidence == 0.95


@pytest.mark.anyio
async def test_evaluate_claims_fail_closed_on_llm_error():
    class BoomRouter:
        async def ainvoke_prompt(self, *a, **k):
            raise RuntimeError("provider exploded")

    ev = await evaluate_claims(BoomRouter(), "q", ["evidence text"], ["a claim"])
    assert ev.verdict == "INCORRECT"
    assert ev.rule == "R6"
    assert any("fail-closed" in n for n in ev.notes)


@pytest.mark.anyio
async def test_evaluate_claims_empty_evidence_short_circuits():
    ev = await evaluate_claims(object(), "q", [], ["a claim"])
    assert ev.verdict == "INCORRECT"
    assert ev.rule == "R1"


@pytest.mark.anyio
async def test_evaluate_claims_surrounded_by_distractors_still_correct():
    """Deterministic quote verification must recover the correct chunk even
    when four distractors surround it - the legacy blended score could not."""
    good = "Pooling helps to make the representation become approximately invariant to small translations of the input, while convolution itself is equivariant rather than invariant."
    distractors = [
        "Preheat the oven to 180 degrees Celsius and sift the flour.",
        "The championship final ended in a dramatic penalty shootout.",
        "Gradient descent is iterative and controlled by the learning rate.",
        "Batch normalization re-centers activations to zero mean.",
    ]
    chunks = distractors + [good]
    claims = ["pooling provides approximate translation invariance while convolution is equivariant"]

    class StubRouter:
        async def ainvoke_prompt(self, *a, **k):
            return BatchedClaimVerification(claims=[
                ClaimVerification(claim_id="c0", claim_text=claims[0], status="SUPPORTED",
                                  evidence_chunk_ids=[4],
                                  evidence_quote="the representation become approximately invariant to small translations",
                                  confidence=0.9, reason="pooling span quoted"),
            ])

    ev = await evaluate_claims(StubRouter(), "what does pooling add to a cnn", chunks, claims)
    assert ev.verdict == "CORRECT"
    assert ev.rule == "R2"
    assert ev.claim_results[0].evidence_chunk_ids == [4]