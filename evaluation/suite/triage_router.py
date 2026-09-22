"""Triage router (D-045) — three-axis evidence SUFFICIENCY diagnosis.

Splits the single collapsed CORRECT/AMBIGUOUS/INCORRECT verdict (D-044 lesson)
into THREE ORTHOGONAL typed questions, each one its own diagnosable contract:

    Q1  RELEVANCE     — is the retrieved evidence about the question at all?
    Q2  FACET SUPPORT — does the evidence establish each required facet of the
                        question, SEMANTICALLY (paraphrase / multi-hop / cross-
                        source tolerant)? NOT verbatim-quote containment, which
                        D-044 proved systematically unsatisfiable (multi_hop 0/6,
                        cross_document 0/5).
    Q3  GROUNDING     — is each facet sufficiently GROUNDED in the supplied
                        evidence (sufficient coverage, no material
                        contradiction)?

Routing is DETERMINISTIC and runs on the typed answers. The LLM only fills
typed slots; it never decides the verdict and never chooses the route. All
thresholds + decision rules are explicit, tested, deterministic.

Decision contract (mirrors claim_evaluator.derive_claim_status + the D-044
tripwire, but keeps relevance / support / grounding SEPARATE so a caller can
recover WHICH axis failed, not just that something failed):

    GENERATE     evidence relevant + every required facet SUPPORTED
                 + grounded (no contradiction). Answerable.
    RETRY_LOCAL  relevant evidence exists but one or more facets are MISSING
                 or NOT fully supported -> targeted corrective local retrieval
                 (rewrite + retry on the missing facets).
    WEB          evidence is relevant/related but insufficient OR the answer
                 needs current/temporal/external corroboration -> route to web.
    ABSTAIN      fail-closed: no relevant, non-contradicted, sufficient
                 evidence to answer reliably.

TWO ARMS, same typed slot contract:
    arm-jev  TypeSafe Jev (System One)     — typed noul + choice questions,
             ~1150ms/case, no pacing needed, cheap System One.
    arm-gpt  Groq gpt-oss-120b structured  — same typed slot contract via
             ModelRouter structured output; paced (--pace 45) for Groq TPM.

Production note: evaluation-side only. graph.py / models.py / model_router.py
are NOT modified. New production routing is gated on a later decision; this
module exists to VALIDATE the 3-axis diagnosis + measure the decision contract
against the books_v2 baselines (gold top-10, tripwire, facet coverage).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants (explicit, recorded thresholds — tuned from D-044 calibration)
# ---------------------------------------------------------------------------
RELATED_THRESHOLD = 0.30        # lexical tripwire: question token coverage
SUPPORT_THRESHOLD = 0.55        # noul: semantic support prob for SUPPORTED
CONTRA_THRESHOLD = 0.50         # noul: contradiction prob
GROUNDING_THRESHOLD = 0.55      # noul: sufficient/grounded prob
COVERAGE_GENERATE = 1.0         # all facets supported => GENERATE
COVERAGE_RETRY = 0.5            # below this => RETRY_LOCAL / WEB
RELATED_COVERAGE_THRESHOLD = 0.30

VERDICT = {"GENERATE", "RETRY_LOCAL", "WEB", "ABSTAIN"}
FACET_STATUSES = {"SUPPORTED", "PARTIAL", "MISSING", "CONTRADICTED"}
FUNCTION_WORDS = set("""
a an the this that these those what which when where why how does do did is
are was were be been being have has had will would can could should shall may
might must in on at by for from with to of and or but not no nor its it it's
they them their we you your our us then than such so as about into over under
between during through across
""".split())

# ---------------------------------------------------------------------------
# Typed slot contract — the only thing the (typed) model fills
# ---------------------------------------------------------------------------

def whitespace_norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).strip().lower()


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def info_tokens(text: str) -> List[str]:
    """Information-bearing tokens: numbers, original-case tokens (acronyms /
    proper nouns), and long content words — mirrors claim_evaluator."""
    out = set()
    for raw in re.findall(r"[A-Za-z0-9]+(?:[-']?[A-Za-z0-9]+)*", text):
        if re.search(r"\d", raw):
            out.add(raw.lower())
            continue
        if any(ch.isupper() for ch in raw):
            out.add(raw.lower())
            continue
        w = raw.lower()
        if len(w) >= 5 and w not in FUNCTION_WORDS:
            out.add(w)
    return sorted(out)


def token_relatedness(needle: str, haystack: str) -> float:
    """Fraction of the needle's info tokens present in the haystack. 0.0 if the
    needle carries no information-bearing tokens."""
    ni = info_tokens(needle)
    if not ni:
        return 0.0
    hi = set(info_tokens(haystack))
    return len([t for t in ni if t in hi]) / len(ni)


@dataclass
class TriageSlot:
    """One typed answer: question -> typed (noul or choice) response from the
    System One / System One-typed model. `noul` is the probability."""
    value: Optional[float] = None        # noul / score
    choice: Optional[str] = None         # typed choice (e.g. DIRECT/PARTIAL)
    probabilities: Dict[str, float] = field(default_factory=dict)
    confidence: Optional[float] = None
    reason: str = ""
    chunk_support: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "value": self.value, "choice": self.choice,
            "probabilities": self.probabilities, "confidence": self.confidence,
            "reason": self.reason, "chunk_support": self.chunk_support,
        }
        return {k: v for k, v in out.items() if v}


def _noul(ans: Dict[str, Any], key: str) -> Optional[float]:
    v = ans.get(key)
    if isinstance(v, dict):
        if isinstance(v.get("noul"), (int, float)):
            return v["noul"]
        if "probabilities" in v:
            return v.get("confidence") if isinstance(v.get("confidence"), (int, float)) else None
        # openai structured nested: {"question":..., "answer": {"value": n}}
        inner = v.get("answer")
        if isinstance(inner, dict):
            val = inner.get("value")
            if isinstance(val, (int, float)):
                return val
    elif isinstance(v, (int, float)):
        return v
    return None


def _choice_str(ans: Dict[str, Any], key: str) -> str:
    v = ans.get(key)
    if isinstance(v, dict):
        c = v.get("choice") or (v.get("answer") or {}).get("choice") \
            or (v.get("answer") or {}).get("value")
        if isinstance(c, str):
            return c
        if isinstance(c, (int, float)):
            return str(c)
    elif isinstance(v, str):
        return v
    return ""


# ---------------------------------------------------------------------------
# Deterministic, OFF-LLM signals used only as tripwire/recall anchors
# (gold chunk present / rank, emptiness) — never as the definition of "valid"
# ---------------------------------------------------------------------------
@dataclass
class DeterministicSignals:
    chunk_count: int = 0
    has_evidence: bool = False
    empty_chunk_indexes: List[int] = field(default_factory=list)
    best_question_coverage: float = 0.0
    question_coverage_chunk: int = -1
    related: bool = False
    related_value: float = 0.0
    gold_chunk_present: Optional[bool] = None
    gold_chunk_rank: Optional[int] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_count": self.chunk_count, "has_evidence": self.has_evidence,
            "empty_chunk_indexes": self.empty_chunk_indexes,
            "best_question_coverage": round(self.best_question_coverage, 3),
            "related": self.related, "related_value": round(self.related_value, 3),
            "gold_chunk_present": self.gold_chunk_present,
            "gold_chunk_rank": self.gold_chunk_rank, "notes": self.notes,
        }


def compute_deterministic_signals(
    chunks: Sequence[str],
    question: str = "",
    gold_chunk_ids: Optional[Sequence[str]] = None,
    chunk_ids: Optional[Sequence[str]] = None,
) -> DeterministicSignals:
    sig = DeterministicSignals(
        chunk_count=len(chunks), has_evidence=bool(chunks),
    )
    sig.empty_chunk_indexes = [i for i, c in enumerate(chunks) if not c.strip()]
    cov = 0.0
    for i, c in enumerate(chunks):
        rc = token_relatedness(question, c)
        if rc > cov:
            cov = rc
            sig.question_coverage_chunk = i
    sig.best_question_coverage = cov
    sig.related = cov >= RELATED_COVERAGE_THRESHOLD
    sig.related_value = cov
    if gold_chunk_ids is not None and chunk_ids is not None:
        gold = set(gold_chunk_ids)
        sig.gold_chunk_present = False
        for rank, cid in enumerate(chunk_ids):
            if cid in gold:
                sig.gold_chunk_present = True
                sig.gold_chunk_rank = rank
                break
        if not sig.gold_chunk_present:
            sig.notes.append("no gold chunk among retrieved evidence")
    return sig


# ---------------------------------------------------------------------------
# Per-facet typed questions (SHARED contract for both arms)
# ---------------------------------------------------------------------------

def build_facet_questions(facets: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Per-facet typed questions. Semantics is paraphrase-tolerant support;
    there is NO verbatim-quote containment requirement (D-044's unsatisfiable
    guard). Each facet gets: supported (noul), contradicted (noul),
    grounded/sufficient (noul), support_type (choice)."""
    questions: Dict[str, Dict[str, Any]] = {}
    for fi, facet in enumerate(facets):
        p = f"f{fi}"
        questions[f"{p}_supported"] = {
            "type": "noul",
            "instructions": (
                "Does the supplied evidence SEMANTICALLY support the required "
                f"facet: {facet}"
            ),
        }
        questions[f"{p}_contradicted"] = {
            "type": "noul",
            "instructions": (
                "Does the supplied evidence contradict the required facet "
                f"(state the opposite of): {facet}"
            ),
        }
        questions[f"{p}_sufficient"] = {
            "type": "noul",
            "instructions": (
                "Is the supplied evidence SUFFICIENT to fully establish the "
                f"required facet without outside knowledge: {facet}"
            ),
        }
        questions[f"{p}_support_type"] = {
            "type": "choice",
            "instructions": (
                "Which type of support does the evidence provide for the "
                f"required facet: {facet}"
            ),
            "criteria": {
                "DIRECT": (
                    "Evidence states the facet directly or clearly implies it."
                ),
                "PARTIAL": (
                    "Evidence is about the same topic but does not fully "
                    "establish the facet."
                ),
                "NONE": "Evidence is unrelated or absent.",
            },
        }
    questions["question_relevance"] = {
        "type": "noul",
        "instructions": (
            "Is the supplied evidence relevant / related to the question at "
            "all (same topic, same entities)?"
        ),
    }
    return questions


def format_state(question: str, chunks: Sequence[str]) -> str:
    parts: List[str] = [f"Question: {question}\n"]
    parts.append("Retrieved evidence chunks:")
    for i, c in enumerate(chunks):
        parts.append(f"--- CHUNK INDEX {i} ---\n{c}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Deterministic per-facet status + aggregation (no LLM in the rules)
# ---------------------------------------------------------------------------

@dataclass
class FacetDiagnosis:
    facet_index: int
    facet_text: str
    status: str                 # SUPPORTED/PARTIAL/MISSING/CONTRADICTED
    supported_value: float = 0.0
    contradicted_value: float = 0.0
    sufficient_value: float = 0.0
    support_type: str = ""
    evidence_ids: List[int] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "facet_index": self.facet_index, "facet_text": self.facet_text,
            "status": self.status,
            "supported_value": round(self.supported_value, 3),
            "contradicted_value": round(self.contradicted_value, 3),
            "sufficient_value": round(self.sufficient_value, 3),
            "support_type": self.support_type,
            "evidence_ids": self.evidence_ids, "reasons": self.reasons,
        }


@dataclass
class TriageDiagnosis:
    relevance_value: float = 0.0
    relevance_related: bool = False
    per_facet: List[FacetDiagnosis] = field(default_factory=list)
    coverage: float = 0.0           # fraction of facets SUPPORTED
    contradicted: bool = False
    contradicted_value: float = 0.0
    missing_facets: List[str] = field(default_factory=list)
    decision: str = "ABSTAIN"
    rule: str = ""
    answerable: bool = False
    signals: Optional[DeterministicSignals] = None
    notes: List[str] = field(default_factory=list)
    explain: List[str] = field(default_factory=list)
    related: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relevance_value": round(self.relevance_value, 3),
            "relevance_related": self.relevance_related,
            "per_facet": [f.to_dict() for f in self.per_facet],
            "coverage": round(self.coverage, 3),
            "contradicted": self.contradicted,
            "contradicted_value": round(self.contradicted_value, 3),
            "missing_facets": self.missing_facets,
            "decision": self.decision, "rule": self.rule,
            "answerable": self.answerable,
            "signals": self.signals.to_dict() if self.signals else None,
            "notes": self.notes, "explain": self.explain, "related": self.related,
        }


def derive_facet_status(
    supported: Optional[float],
    contradicted: Optional[float],
    sufficient: Optional[float],
    support_type: str = "",
) -> str:
    """SUPPORTED / PARTIAL / MISSING / CONTRADICTED — semantic, NOT verbatim
    quote containment (D-044 fix). Mirrors claim_evaluator.derive_claim_status
    slot semantics without the quote guard."""
    if contradicted is not None and contradicted >= CONTRA_THRESHOLD:
        return "CONTRADICTED"
    if supported is not None and supported >= SUPPORT_THRESHOLD:
        if sufficient is not None and sufficient < GROUNDING_THRESHOLD:
            return "PARTIAL"
        return "SUPPORTED"
    if supported is not None and supported > 0.0:
        return "PARTIAL"
    return "MISSING"


def aggregate_triage(
    chat: Dict[str, Any],              # typed answer map
    facets: Sequence[str],
    signals: DeterministicSignals,
    user_args: object = None,
) -> TriageDiagnosis:
    """Deterministic 3-axis diagnosis + routing decision. No LLM confidence
    value takes part in the decision; all thresholds are here."""
    notes: List[str] = list(signals.notes)
    explain: List[str] = []
    per_facet: List[FacetDiagnosis] = []
    relev = _noul(chat, "question_relevance")
    relevance_value = relev if isinstance(relev, (int, float)) else 0.0

    supported_total = 0
    for fi, facet in enumerate(facets):
        p = f"f{fi}"
        sup = _noul(chat, f"{p}_supported")
        contra = _noul(chat, f"{p}_contradicted")
        suff = _noul(chat, f"{p}_sufficient")
        stype = _choice_str(chat, f"{p}_support_type")
        status = derive_facet_status(sup, contra, suff, stype)
        if status == "SUPPORTED":
            supported_total += 1
        fd = FacetDiagnosis(
            facet_index=fi, facet_text=facet, status=status,
            supported_value=sup or 0.0, contradicted_value=contra or 0.0,
            sufficient_value=suff or 0.0, support_type=stype,
        )
        per_facet.append(fd)

    n = len(facets) or 1
    coverage = supported_total / n
    contradicted = any(f.status == "CONTRADICTED" for f in per_facet)
    contra_value = max((f.contradicted_value for f in per_facet), default=0.0)
    missing = [f.facet_text for f in per_facet
               if f.status in ("MISSING", "CONTRADICTED")]

    diag = TriageDiagnosis(
        relevance_value=relevance_value,
        relevance_related=bool(signals.related) or relevance_value >= RELATED_THRESHOLD,
        per_facet=per_facet,
        coverage=coverage,
        contradicted=contradicted, contradicted_value=contra_value,
        missing_facets=missing, signals=signals,
        related=(signals.related or relevance_value >= RELATED_THRESHOLD),
    )

    # ---- decision contract (deterministic rules TR1..TR7) ----------------
    if not signals.has_evidence or (not facets):
        diag.decision, diag.rule, diag.answerable = "ABSTAIN", "TR1", False
        explain.append("no evidence chunks / no facets -> fail-closed ABSTAIN")
    elif contradicted:
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR2", False
        explain.append(
            f"contradiction present (max noul={contra_value:.2f}); need "
            "corroboration -> RETRY_LOCAL (corroborate)"
        )
    elif coverage == COVERAGE_GENERATE and diag.relevance_related:
        diag.decision, diag.rule, diag.answerable = "GENERATE", "TR3", True
        explain.append(
            f"coverage={coverage:.2f} (all {len(facets)} facets SUPPORTED) "
            "and evidence relevant -> GENERATE"
        )
    elif coverage >= COVERAGE_RETRY and diag.relevance_related:
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR4", False
        explain.append(
            f"coverage={coverage:.2f} (<{COVERAGE_GENERATE}); missing facets: "
            f"{missing or 'none'} -> RETRY_LOCAL (targeted facet-corrective)"
        )
    elif diag.relevance_related:
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR5", False
        explain.append(
            f"evidence related (relevance_value={relevance_value:.2f}) but "
            f"coverage={coverage:.2f} (missing: {missing or 'none'}) -> "
            "RETRY_LOCAL (query rewrite)"
        )
    elif signals.related:
        diag.decision, diag.rule, diag.answerable = "WEB", "TR6", False
        explain.append(
            "evidence weakly related but not sufficient and no facet support; "
            "current/temporal/outside info may be needed -> WEB"
        )
    else:
        diag.decision, diag.rule, diag.answerable = "ABSTAIN", "TR7", False
        explain.append("no relevant or supporting evidence -> fail-closed ABSTAIN")

    diag.explain = explain
    diag.notes = notes
    return diag


# ---------------------------------------------------------------------------
# CLI smoke test (both arms use the SAME typed slot contract)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("triage_router module contract (D-045)")
    print(f"  verdicts  = {sorted(VERDICT)}")
    print(f"  statuses  = {sorted(FACET_STATUSES)}")
    print(f"  thresholds: support={SUPPORT_THRESHOLD} contra={CONTRA_THRESHOLD} "
          f"grounding={GROUNDING_THRESHOLD} coverage_generate={COVERAGE_GENERATE}")
    test_chunks = [
        "BatchNorm with batch_size=1 produces wildly unstable statistics and is "
        "not recommended during training.",
        "During inference, BatchNorm uses running statistics accumulated during "
        "training rather than the current batch.",
    ]
    test_facets = [
        "BatchNorm uses batch statistics during training.",
        "BatchNorm uses running statistics during inference.",
    ]
    sig = compute_deterministic_signals(
        test_chunks, "How does BatchNorm differ between training and inference?",
    )
    print(f"  signals: related={sig.related} cov={sig.best_question_coverage:.2f}")
    # deterministic-only path: statuses derived from nouls the model would fill
    chat = {
        "question_relevance": {"value": 0.92},
        "f0_supported": {"value": 0.88}, "f0_contradicted": {"value": 0.05},
        "f0_sufficient": {"value": 0.90}, "f0_support_type": {"choice": "DIRECT"},
        "f1_supported": {"value": 0.80}, "f1_contradicted": {"value": 0.10},
        "f1_sufficient": {"value": 0.80}, "f1_support_type": {"choice": "DIRECT"},
    }
    diag = aggregate_triage(chat, test_facets, sig)
    print(f"  diag=> decision={diag.decision} rule={diag.rule} "
          f"coverage={diag.coverage:.2f} answerable={diag.answerable}")
