"""Terminal abstention rule for the final-answer path.

The triage router can emit ABSTAIN, RETRY_LOCAL, or GENERATE. RETRY_LOCAL means
"the evidence set does not establish the required facts, retrieve more", which
is correct for a fact that exists in the corpus and wrong for a fact that does
not: for those, retrying loops straight back into generation and the model
fabricates the missing value.

Two label-free signals make the refusal terminal:

  1. absence-asserting facets  - a required fact that itself states the sought
     value is not in the corpus, and the evidence supports that absence
  2. zero-coverage retry       - RETRY_LOCAL with no facet supported at all,
     even after targeted corrective retrieval

Neither uses dataset labels, so this is safe to evaluate on cases whose
answerability is unknown at inference time. The router itself is unchanged;
porting this rule into triage_router requires owner sign-off.
"""
from __future__ import annotations

import re
from typing import Any

FUNCTION_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "what", "which", "when",
    "where", "why", "how", "does", "do", "did", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "will", "would", "can", "could",
    "should", "shall", "may", "might", "must", "in", "on", "at", "by", "for",
    "from", "with", "to", "of", "and", "or", "but", "not", "no", "its", "it",
    "they", "them", "their", "we", "you", "your", "our", "us", "then", "than",
    "such", "so", "as", "about", "into", "over", "under", "between", "during",
    "through", "across", "only",
}

ABSENCE_PATTERNS = [
    re.compile(r"\bno\b.+(value|score|accuracy|number|result|answer|data|figure|example|metric)"),
    re.compile(r"\bnot\b.+(printed|reported|given|stated|available|published|in the books|cannot be)\b", re.I),
    re.compile(r"\b(does not|don't|no such|never)\b.{0,40}\b(exist|appear|occur|reachable|found)\b", re.I),
    re.compile(r"\b(no|not any|absent)\b.{0,20}\b(data|record|entry|information)\b", re.I),
    re.compile(r"['\"\`]?[\w\- ]{2,40}['\"\`]?\s+(is\s+)?absent\b", re.I),
    re.compile(r"\babsent\b", re.I),
    re.compile(r"\bnever\b\s+(used|mentioned|discussed|covered|reported|printed|given|stated)\b", re.I),
    re.compile(r"\bexists?\s+only\b", re.I),
    re.compile(r"\bcovered\b.*\bbut not\b", re.I),
    re.compile(r"\bbut not\b.*\b(library|rounds|parameter|section|chapter)\b", re.I),
    re.compile(r"\(0 hits\)", re.I),
    re.compile(r"\bno\b.{0,30}\b\d{4}\b", re.I),
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def facet_asserts_absence(facet: str) -> bool:
    return bool(facet) and any(pattern.search(normalize(facet)) for pattern in ABSENCE_PATTERNS)


def terminal_refusal(
    triage_row: dict[str, Any] | None,
    enforce_zero_coverage: bool = False,
) -> tuple[bool, str]:
    """Return (refuse, reason) for one triage row.

    Zero-coverage is report-only by default: on books_v2 it fires on exactly one
    answerable case (g083) whose anchors are a retrieval miss rather than a
    missing-fact case, and it catches no unanswerable case that the absence test
    does not already catch. Enforcing it trades a 0/44 false-refusal rate for
    no additional refusals.
    """
    if not triage_row:
        return True, "no_triage_row"
    decision = triage_row.get("decision")
    if decision == "ABSTAIN":
        return True, f"triage_abstain:{triage_row.get('rule')}"
    if decision == "GENERATE":
        return False, "triage_generate"
    facets = list(triage_row.get("missing_facets") or [])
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
