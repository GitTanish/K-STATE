import asyncio
import sys
from pathlib import Path

from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evidence_gate  # noqa: E402


class _StubJev:
    """Stand-in for jev_adapter.JevClient. No network."""

    def __init__(self, response=None, raise_exc=None):
        self._response = response
        self._raise = raise_exc
        self.calls = 0

    def call(self, state, questions):
        self.calls += 1
        if self._raise:
            raise self._raise
        ok = self._response is not None

        class R:
            pass

        r = R()
        r.ok = ok
        r.api_failure = None if ok else "simulated HTTP 500"
        r.parsing_failure = None
        r.response_json = self._response
        r.meta = type("M", (), {"cost_usd": 0.0, "input_tokens": 0,
                                "attempts": 1, "raw_status": 200})()
        return r

    def close(self):
        pass


def _answerable(noul=0.9, choice="YES"):
    return {"answers": {"answerable": {"choice": choice, "confidence": 0.9},
                        "sufficiency_noul": {"noul": noul}}}


def _docs():
    return [Document(page_content="[book1 | section: **X** | pp.1-2]\nevidence")]


# --- default flipped ON 2026-10-04, opt OUT ---------------------------------
#
# This test previously asserted the gate was OFF by default, which was the correct
# contract while the gate was measured but unwired. It is now wired into the request
# path between `refine` and `generate`, so the default flipped to on and the opt-out
# direction reversed. Flipping a default SHOULD break the test that pinned it - that
# is the test doing its job, not a regression to be silenced.

def test_jev_gate_is_off_by_default(monkeypatch):
    # Flipped ON on 2026-10-04, then flipped BACK OFF the same day after measuring
    # 40.9% false refusal (18 of 44 answerable) at the wired placement - 83% of
    # multi_hop and 80% of cross_document cases refused. See the docstring on
    # _answerability_enabled. Both flips broke this test, which is the test working.
    monkeypatch.delenv("KSTATE_JEV_GATE", raising=False)
    assert evidence_gate._answerability_enabled() is False


def test_jev_gate_can_be_opted_in(monkeypatch):
    monkeypatch.setenv("KSTATE_JEV_GATE", "1")
    assert evidence_gate._answerability_enabled() is True


def test_jev_gate_enabled_by_env(monkeypatch):
    monkeypatch.setenv("KSTATE_JEV_GATE", "1")
    assert evidence_gate._answerability_enabled() is True


# --- it must fail OPEN on every error path ----------------------------------
# A gate that silently stops refusing because its judge was unreachable is
# worse than the rule ladder it replaces.

def test_precheck_no_docs_returns_none():
    assert asyncio.run(evidence_gate.answerability_precheck("q", [])) is None


def test_precheck_fails_open_on_outage(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(raise_exc=RuntimeError("outage")))
    assert asyncio.run(evidence_gate.answerability_precheck("q", _docs())) is None


def test_precheck_fails_open_on_api_error(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client", lambda: _StubJev(response=None))
    assert asyncio.run(evidence_gate.answerability_precheck("q", _docs())) is None


def test_precheck_fails_open_on_missing_choice(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response={"answers": {}}))
    assert asyncio.run(evidence_gate.answerability_precheck("q", _docs())) is None


# --- the decision ------------------------------------------------------------

def test_precheck_passes_on_yes(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_answerable(0.9, "YES")))
    out = asyncio.run(evidence_gate.answerability_precheck("q", _docs()))
    assert out["decision"] == "PASS"
    assert out["rule"] == "JEV_ANSWERABLE"
    assert out["jev_noul"] == 0.9


def test_precheck_abstains_on_no(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_answerable(0.07, "NO")))
    out = asyncio.run(evidence_gate.answerability_precheck("q", _docs()))
    assert out["decision"] == "ABSTAIN"


def test_precheck_abstains_on_low_noul_even_if_yes(monkeypatch):
    """choice=YES with noul 0.19 is self-contradictory; the floor must win.
    Measured window: answerable min 0.35, unanswerable max 0.17."""
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_answerable(0.19, "YES")))
    out = asyncio.run(evidence_gate.answerability_precheck("q", _docs()))
    assert out["decision"] == "ABSTAIN"


def test_precheck_passes_on_yes_when_floor_allows(monkeypatch):
    monkeypatch.setattr(evidence_gate, "ANSWERABILITY_NOUL_FLOOR", 0.0)
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_answerable(0.05, "YES")))
    out = asyncio.run(evidence_gate.answerability_precheck("q", _docs()))
    assert out["decision"] == "PASS"


# --- Stage 3: the collective-noul screen (the composed gate's judge) ---------
#
# The threshold is RELATIVE TO THIS RENDERER: it was measured on the frozen Step 2
# state string ("Question: ...\n\nRetrieved evidence chunks:\n<stitched context>").
# Re-rendering the context through a different shape (e.g. per-chunk index
# headers) would move the input under the threshold without any test failing.

def _collective(noul):
    return {"answers": {"collective_noul": {"noul": noul}}}


def test_collective_state_is_the_measured_renderer():
    state = evidence_gate._collective_state("q?", "alpha\n\nbeta")
    assert state == "Question: q?\n\nRetrieved evidence chunks:\nalpha\n\nbeta"


def test_collective_noul_passes_at_threshold(monkeypatch):
    """noul == tau passes: the sweep used >=, and 0.20 must not flip the arm."""
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_collective(0.20)))
    out = asyncio.run(evidence_gate.collective_noul_precheck("q", "ctx"))
    assert out["decision"] == "PASS"
    assert out["jev_noul"] == 0.20
    assert out["rule"] == "JEV_COLLECTIVE_NOUL"
    assert out["jev_attempts"] == 1, "retries must travel with the decision, not stay silent"
    assert out["jev_status"] == 200


def test_collective_noul_abstains_below_threshold(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_collective(0.19)))
    out = asyncio.run(evidence_gate.collective_noul_precheck("q", "ctx"))
    assert out["decision"] == "ABSTAIN"


def test_collective_noul_threshold_is_configurable(monkeypatch):
    monkeypatch.setattr(evidence_gate, "JEV_NOUL_THRESHOLD", 0.5)
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_collective(0.4)))
    out = asyncio.run(evidence_gate.collective_noul_precheck("q", "ctx"))
    assert out["decision"] == "ABSTAIN"
    assert out["threshold"] == 0.5


def test_collective_noul_none_on_outage(monkeypatch):
    """None is the operational-failure signal; the caller must never read it
    as an abstention (see graph.answerability_gate)."""
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(raise_exc=RuntimeError("outage")))
    assert asyncio.run(evidence_gate.collective_noul_precheck("q", "ctx")) is None


def test_collective_noul_none_on_api_error(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client", lambda: _StubJev(response=None))
    assert asyncio.run(evidence_gate.collective_noul_precheck("q", "ctx")) is None


def test_collective_noul_none_on_missing_noul(monkeypatch):
    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response={"answers": {}}))
    assert asyncio.run(evidence_gate.collective_noul_precheck("q", "ctx")) is None


def test_collective_noul_none_on_empty_context():
    assert asyncio.run(evidence_gate.collective_noul_precheck("q", "  ")) is None


# --- it must run BEFORE fact derivation -------------------------------------

def test_gate_short_circuits_before_fact_derivation(monkeypatch):
    """The design point: Jev needs no derived facts, which is what made the
    rule ladder fragile. A Jev ABSTAIN must short-circuit derivation."""
    monkeypatch.setenv("KSTATE_JEV_GATE", "1")
    called = {"derive": False}

    async def _boom(*a, **k):
        called["derive"] = True
        raise AssertionError("fact derivation must not run when Jev abstains")

    monkeypatch.setattr(evidence_gate, "_jev_client",
                        lambda: _StubJev(response=_answerable(0.05, "NO")))
    monkeypatch.setattr(evidence_gate, "derive_required_facts", _boom)

    out = asyncio.run(evidence_gate.gate("q", _docs(), router=None))
    assert out["decision"] == "ABSTAIN"
    assert called["derive"] is False
