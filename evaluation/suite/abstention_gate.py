"""Terminal abstention rule for the final-answer path.

The triage router can emit ABSTAIN, RETRY_LOCAL, or GENERATE. RETRY_LOCAL means
"the evidence set does not establish the required facts, retrieve more", which
is correct for a fact that exists in the corpus and wrong for a fact that does
not: for those, retrying loops straight back into generation and the model
fabricates the missing value.

Two label-free signals make the refusal terminal:

  1. absence-asserting facets  - a required fact that itself states the sought
     value is not in the corpus, and the evidence supports that absence (router
     TR8) or does not (router TR11)
  2. zero-coverage retry       - RETRY_LOCAL with no facet supported at all,
     even after targeted corrective retrieval

Neither uses dataset labels, so this is safe to evaluate on cases whose
answerability is unknown at inference time. Both are now implemented in
triage_router (TR8/TR11); this module is the thin evaluation-side wrapper so the
harness and the router cannot drift apart.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parents[2] / "evaluation" / "suite") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "suite"))

from triage_router import facet_asserts_absence  # noqa: E402,F401

__all__ = ["facet_asserts_absence", "terminal_refusal"]


def terminal_refusal(
    triage_row: dict[str, Any] | None,
    enforce_zero_coverage: bool = False,
) -> tuple[bool, str]:
    """Return (refuse, reason) for one triage row, mirroring the router rules.

    Zero-coverage is report-only by default: on books_v2 it fires on exactly one
    answerable case (g083) whose anchors are a retrieval miss rather than a
    missing-fact case, and it catches no unanswerable case that TR8/TR11 do not
    already catch. Enforcing it trades a 0/44 false-refusal rate for no
    additional refusals.
    """
    if not triage_row:
        return True, "no_triage_row"
    decision = triage_row.get("decision")
    rule = triage_row.get("rule")
    if decision == "ABSTAIN":
        if rule in ("TR8", "TR11"):
            return True, f"router_{rule}"
        return True, f"triage_abstain:{rule}"
    if decision == "GENERATE":
        return False, "triage_generate"
    facets = list(triage_row.get("missing_facets") or [])
    if rule == "TR11":
        return True, "router_TR11"
    absence = [facet for facet in facets if facet_asserts_absence(facet)]
    if absence:
        return True, f"absence_asserting_facet:{absence[0][:80]}"
    try:
        coverage = float(triage_row.get("coverage") or 0.0)
    except (TypeError, ValueError):
        coverage = 0.0
    if coverage <= 0.0:
        if enforce_zero_coverage:
            return True, "zero_coverage_after_corrective_retrieval"
        return False, "zero_coverage_report_only"
    return False, f"retry_local_coverage_{coverage:.2f}"
