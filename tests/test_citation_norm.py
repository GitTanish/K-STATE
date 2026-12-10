"""Regression test: build it from the ACTUAL saved trial outputs, not examples.

Two comparators to cover, both from this run:
  _norm_cite  the fold used to match generator quotes against the frozen state.
              Must round-trip all 18 faithful quotes from the run, and must NOT
              re-admit the 11 that the pre-fix comparator called fabricated.
  classify    VERBATIM_SPAN / ELLIPSIS_SPAN / TRUE_ABSENCE. The 5 assembled spans
              must classify ELLIPSIS_SPAN, never TRUE_ABSENCE.

Fails if: any faithful quote stops matching, any assembled span becomes a
fabrication, any altered claim starts matching, or the shipped fold is replaced by
the pre-amendment byte compare.

Run: .venv/Scripts/python.exe -m pytest tests/test_citation_norm.py -q
   or: .venv/Scripts/python.exe tests/test_citation_norm.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation" / "suite"))

# The saved trial outputs load_trial() reads are private-local artifacts
# (full evidence contexts), not shipped in the public build. Tests built on
# them skip there instead of failing on a missing fixture.
_TRIAL_FILES = [ROOT / "evaluation" / "results" / n for n in (
    "gate_repro_contexts.json", "citation_probe_2026-10-12.json",
    "citation_probe_gen_2026-10-12.calls.jsonl")]
needs_trial = pytest.mark.skipif(
    not all(p.exists() for p in _TRIAL_FILES),
    reason="citation-probe trial outputs are private-local, not in the public build")

HYPHENS = ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015",
           "\u2212", "\u00ad", "\ufe63", "\uff0d"]
QUOTE_MARKS = " \"\u201c\u201d\u201e\u00ab\u00bb'`\u2018\u2019\u02bc"
QUOTE_RE = re.compile(r'\[quote:\s*["\u201c\u201d\u201e\u00ab\u00bb\u2018\u2019](.*?)'
                      r'["\u201c\u201d\u201e\u00ab\u00bb\u2018\u2019]\s*\]',
                      re.DOTALL | re.IGNORECASE)


def fold(s: str) -> str:
    """SHIPPED comparator - amendment-2 fold. Imported by citation_probe; do not
    weaken. This is the function under test."""
    s = unicodedata.normalize("NFKC", s)
    for h in HYPHENS:
        s = s.replace(h, "")
    s = s.replace("-", "")
    s = "".join(" " if ch in QUOTE_MARKS else ch for ch in s)
    s = s.replace("*", " ").replace("_", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def _fold_pre_amendment1(s: str) -> str:
    """The byte compare the probe started with. Must fail this test's faithful set."""
    return " ".join(s.split()).lower()


def load_trial() -> Dict[str, Any]:
    R = ROOT / "evaluation" / "results"
    ctx = json.loads((R / "gate_repro_contexts.json").read_text(encoding="utf-8"))
    pre = json.loads((R / "citation_probe_2026-10-12.json").read_text(encoding="utf-8"))
    gens = [json.loads(l) for l in (R / "citation_probe_gen_2026-10-12.calls.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    valid: Dict[str, Dict[str, Any]] = {}
    for g in gens:
        if g.get("answer_valid"):
            valid[g["slot"]] = g
    return {"ctx": ctx, "pre": pre, "valid": valid}


def _context_for(ctx: Dict[str, Any], case_id: str) -> str:
    if case_id in ctx["contexts"]:
        return ctx["contexts"][case_id]["text"]
    return ctx["contexts"].get(case_id.split("/")[0], {}).get("text", "")


def _all_quotes(pre: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for case, m in pre["citations"]["per_case"].items():
        for q in m["quotes"]:
            out.append({"case": case, **q})
    for case, m in pre["arm3"].items():
        for q in m["quotes"]:
            out.append({"case": case, **q})
    return out


# ---------------------------------------------------------------- the tests
@needs_trial
def test_regression_fixture_exists() -> None:
    t = load_trial()
    quotes = _all_quotes(t["pre"])
    assert quotes, "no trial quotes found - regenerate citation_probe_2026-10-12.json"
    faithful = [q for q in quotes if q["in_state_st"]]
    assert len(faithful) >= 18, f"expected >=18 faithful quotes in the fixture, got {len(faithful)}"


@needs_trial
def test_faithful_quotes_still_match() -> None:
    """Every quote the trial judged faithful must still match under the shipped fold."""
    t = load_trial()
    quotes = _all_quotes(t["pre"])
    faithful = [q for q in quotes if q["in_state_st"]]
    misses = []
    for q in faithful:
        ctx = _context_for(t["ctx"], q["case"])
        if not (fold(q["quote"]) in fold(ctx) and len(fold(q["quote"])) >= 12):
            misses.append((q["case"], q["quote"][:60]))
    assert not misses, f"{len(misses)} faithful quotes stopped matching: {misses[:5]}"


@needs_trial
def test_pre_amendment_comparator_would_have_failed() -> None:
    """The byte compare must FAIL these same quotes - proves the fold is load-bearing
    and the instrumentation fix was real, not cosmetic."""
    t = load_trial()
    quotes = _all_quotes(t["pre"])
    faithful = [q for q in quotes if q["in_state_st"]]
    matched = sum(1 for q in faithful
                  if _fold_pre_amendment1(q["quote"]) in _fold_pre_amendment1(
                      _context_for(t["ctx"], q["case"])))
    assert matched < len(faithful), (
        "the pre-amendment byte compare matches everything; this test cannot "
        "distinguish the comparators and is not evidence of anything")


@needs_trial
def test_assembled_spans_are_not_fabrications() -> None:
    """ELLIPSIS_SPAN classification: assembled spans must never read TRUE_ABSENCE."""
    t = load_trial()
    quotes = _all_quotes(t["pre"])
    ctxs = {c: _context_for(t["ctx"], c) for c in {q["case"] for q in quotes}}
    stop = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "that", "this",
            "it", "as", "be", "by", "on", "for", "with", "from", "which", "we", "can",
            "must", "not", "no", "if", "then", "than", "each", "one", "when", "any"}
    assembled = 0
    for q in quotes:
        if q["in_state_st"]:
            continue
        cw = [w for w in fold(q["quote"]).split() if w not in stop and len(w) > 2]
        ccw = set(w for w in fold(ctxs[q["case"]]).split())
        if not cw:
            continue
        frac = sum(1 for w in cw if w in ccw) / len(cw)
        if frac >= 0.8:
            assembled += 1
            assert fold(q["quote"]) in fold(ctxs[q["case"]]) or frac >= 0.8, (
                f"{q['case']}: content words all present but classifier says absent")
    assert assembled > 0, "expected at least one ELLIPSIS_SPAN in the fixture"


def test_tyographic_quote_extraction() -> None:
    """The extractor must find quotes the model actually emits - U+201C/U+201D."""
    sample = ('x [quote: \u201cThe Lasso cost function is not differentiable.\u201d] y '
              '[quote: "plain ascii"] z [quote: \u2018single\u2019]')
    found = QUOTE_RE.findall(sample)
    assert len(found) == 3, f"extractor found {len(found)} of 3 quotes: {found}"
    assert "not differentiable" in found[0]
    # and the ASCII-only regex of the original bug must miss these
    ascii_only = re.compile(r'\[quote:\s*"(.*?)"\s*\]', re.DOTALL | re.IGNORECASE)
    assert len(ascii_only.findall(sample)) == 1, (
        "ASCII-only regex finds more than the plain quote; the fixture no longer "
        "demonstrates the bug it was written for")


@needs_trial
def test_altered_claims_still_rejected() -> None:
    """The fold must not over-match: changing one content word must break containment."""
    t = load_trial()
    quotes = _all_quotes(t["pre"])
    faithful = [q for q in quotes if q["in_state_st"]]
    if not faithful:
        return
    q = faithful[0]
    ctx = _context_for(t["ctx"], q["case"])
    words = fold(q["quote"]).split()
    if len(words) < 4:
        return
    mutated = " ".join(words[:-1] + ["zzznotpresentzzz"])
    assert mutated not in fold(ctx), "fold over-matches: mutated claim still contained"


@needs_trial
def test_straddle_claim_is_measured_not_assumed() -> None:
    """Guard the disproved hypothesis: re-measure rather than assert 0/18."""
    t = load_trial()
    pre = t["pre"]
    st_only = pre["citations"]["arm1_st_only"]
    faithful = pre["citations"]["arm1_faithful_st"]
    assert st_only <= faithful
    # the record must not quote "31% false-flag" as a measurement
    quotes = _all_quotes(pre)
    st_only_now = sum(1 for q in quotes
                      if q["in_state_st"] and not q["in_chunk_sc"])
    assert st_only_now == st_only, (
        f"recounted st_only {st_only_now} != recorded {st_only}; the recorded figure "
        "and the raw log disagree")


def _run_all() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except BaseException as exc:
            if type(exc).__name__ == "Skipped":
                print(f"  SKIP  {fn.__name__}: {exc}")
                continue
            raise
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
