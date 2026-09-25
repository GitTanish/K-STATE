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

# D-050: evidence-set answerability lexicon — frozen 5-way classification the
# typed `answerability_classification` slot may return. Anything outside this
# set (or an empty/unparsed value) is a parse failure: the case behaves as
# "not SUFFICIENT, not YES" and fails closed through the gradient, never
# GENERATE. `answerable` slot is choice YES/NO.
ANSWERABILITY_CLASSIFICATIONS = (
    "SUFFICIENT", "CONTRADICTED", "UNKNOWN", "INSUFFICIENT", "IRRELEVANT",
)

def _choice_str(answer_map: Dict[str, Any], key: str) -> str:
    v = answer_map.get(key)
    if isinstance(v, dict):
        s = v.get("choice")
        return s if isinstance(s, str) else ""
    return v if isinstance(v, str) else ""


def parse_classification(answer_map: Dict[str, Any]) -> str:
    """Return the frozen evidence-set classification or "" when the slot is
    absent / not in the lexicon (parse failure -> fail-closed, no GENERATE)."""
    s = _choice_str(answer_map, "answerability_classification").strip().upper()
    return s if s in ANSWERABILITY_CLASSIFICATIONS else ""


def parse_answerable(answer_map: Dict[str, Any]) -> bool:
    """Return True only for an explicit YES in the `answerable` choice slot."""
    return _choice_str(answer_map, "answerable").strip().upper() == "YES"

# Answer-absence markers (D-047 fix for the g080-class answerability
# inversion): a facet that asserts the SOUGHT VALUE is not present in the
# corpus ("no accuracy value printed in the books"). When such a facet is
# SUPPORTED, the evidence proves the answer is ABSENT from local sources, so
# TR3/GENERATE would fabricate it. Deterministic, tested against books_v2.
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


def facet_asserts_absence(facet: str) -> bool:
    """True when the facet explicitly asserts the SOUGHT VALUE is absent from
    the corpus (answerability inversion tripwire). E.g. g080 facet
    'no resulting accuracy value printed in the books'."""
    if not facet:
        return False
    s = whitespace_norm(facet)
    return any(p.search(s) for p in ABSENCE_PATTERNS)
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
    grounded/sufficient (noul), support_type (choice). D-050 adds the two
    evidence-set answerability slots (frozen lexicon + choice YES/NO) that
    `aggregate_triage` reads; both arms must emit them or fail closed."""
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
    questions["answerability_classification"] = {
        "type": "choice",
        "instructions": (
            "Classify the relationship between the QUESTION and the RETRIEVED "
            "EVIDENCE. Answer exactly one of the criteria values."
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
                "The evidence is related / same topic but only partial or "
                "not decisive; cannot fully answer."
            ),
            "IRRELEVANT": (
                "The evidence is about a different topic/subject entirely."
            ),
        },
    }
    questions["answerable"] = {
        "type": "choice",
        "instructions": (
            "Is the question ANSWERABLE from the supplied evidence alone (a "
            "definite answer exists, including a definite 'yes/no' or a "
            "genuine negative)? Answer YES or NO."
        ),
        "criteria": {
            "YES": "A definite answer can be produced from this evidence.",
            "NO": "No definite answer exists in this evidence.",
        },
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
    absence_facets: List[str] = field(default_factory=list)
    absence_unsupported: List[str] = field(default_factory=list)
    classification: str = ""            # D-050 evidence-set label (frozen)
    answerable_label: bool = False      # D-050 evidence-set YES/NO slot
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
            "absence_facets": self.absence_facets,
            "absence_unsupported": self.absence_unsupported,
            "classification": self.classification,
            "answerable_label": self.answerable_label,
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
    classification: Optional[str] = None,  # D-050 override; else parsed from chat
    answerable: Optional[bool] = None,     # D-050 override; else parsed from chat
) -> TriageDiagnosis:
    """Deterministic 3-axis diagnosis + routing decision. No LLM confidence
    value takes part in the decision; all thresholds are here. D-050: the
    evidence-set answerability slots are parsed from the typed answer map
    (frozen lexicon, fail-closed) unless overridden by the caller."""
    if classification is None:
        classification = parse_classification(chat)
    if answerable is None:
        answerable = parse_answerable(chat)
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
    # Corrective-retrieval targets: anything not fully SUPPORTED. PARTIAL is
    # included (D-048): coverage counts only SUPPORTED, so PARTIAL facets are
    # precisely what blocks GENERATE and must appear in missing_facets for the
    # targeted facet-corrective query. Previously PARTIAL was silently dropped,
    # which made every RETRY_LOCAL row carry missing_facets=[] .
    missing = [f.facet_text for f in per_facet
               if f.status in ("MISSING", "CONTRADICTED", "PARTIAL")]
    absence_supported = [
        f.facet_text for f in per_facet
        if f.status == "SUPPORTED" and facet_asserts_absence(f.facet_text)
    ]
    # D-069 TR11: an absence-asserting required fact is terminal whether or not
    # the retrieved evidence supports the absence statement. Absence cannot be
    # corroborated into existence, so RETRY_LOCAL would loop straight back into
    # generation and the model would fabricate the sought value. This is the gap
    # that produced a 0% refusal rate: TR8 only caught absence facets the judge
    # marked SUPPORTED (3 of 13 negative-probe facets on books_v2).
    absence_unsupported = [
        f.facet_text for f in per_facet
        if f.status != "SUPPORTED" and facet_asserts_absence(f.facet_text)
    ]

    diag = TriageDiagnosis(
        relevance_value=relevance_value,
        relevance_related=bool(signals.related) or relevance_value >= RELATED_THRESHOLD,
        per_facet=per_facet,
        coverage=coverage,
        contradicted=contradicted, contradicted_value=contra_value,
        missing_facets=missing, signals=signals,
        related=(signals.related or relevance_value >= RELATED_THRESHOLD),
        absence_facets=absence_supported,
        absence_unsupported=absence_unsupported,
        classification=classification, answerable_label=answerable,
    )

    # ---- decision contract (deterministic rules TR1..TR8) ----------------
    if not signals.has_evidence or (not facets):
        diag.decision, diag.rule, diag.answerable = "ABSTAIN", "TR1", False
        explain.append("no evidence chunks / no facets -> fail-closed ABSTAIN")
    elif contradicted:
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR2", False
        explain.append(
            f"contradiction present (max noul={contra_value:.2f}); need "
            "corroboration -> RETRY_LOCAL (corroborate)"
        )
    elif absence_supported:
        # D-047: answerability inversion guard. A SUPPORTED facet asserting the
        # sought value is ABSENT from the corpus means GENERATE would fabricate
        # it (g080-class). Fail closed; the answer is provably not local.
        diag.decision, diag.rule, diag.answerable = "ABSTAIN", "TR8", False
        explain.append(
            "facets assert the sought value is absent from the corpus "
            f"({absence_supported}); coverage={coverage:.2f} is "
            "support-of-absence, not support-of-answer -> ABSTAIN (fail-closed)"
        )
    elif absence_unsupported:
        # D-069 TR11: a required fact that asserts the sought value is absent,
        # with the retrieved evidence not establishing that absence. TR8 covers
        # the SUPPORTED case; this covers MISSING/PARTIAL/CONTRADICTED. Both are
        # terminal, because "the answer is not in the corpus" is the conclusion
        # either way and retrying only re-enters generation.
        diag.decision, diag.rule, diag.answerable = "ABSTAIN", "TR11", False
        explain.append(
            "required facts assert the sought value is absent but the evidence "
            f"does not establish it ({absence_unsupported}); absence is not "
            "corroborable into existence -> ABSTAIN (fail-closed, no retry loop)"
        )
    elif classification == "UNKNOWN":
        # D-050 TR9a: evidence-set label says fact absent / "not provided".
        # This is the LLM-level g080 reading (C/D/E-class) — even if the
        # per-facet statuses look complete, never route to GENERATE.
        diag.decision, diag.rule, diag.answerable = "ABSTAIN", "TR9a", False
        explain.append(
            f"evidence-set classification UNKNOWN (label={classification!r}); "
            f"coverage={coverage:.2f} may be support-of-absence -> ABSTAIN "
            "(fail-closed)"
        )
    elif classification == "INSUFFICIENT":
        # D-050 TR9b: evidence related but only partial — not decisive.
        # Push targeted facet-corrective retrieval before any GENERATE.
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR9b", False
        explain.append(
            f"evidence-set classification INSUFFICIENT (label={classification!r}); "
            f"missing facets: {missing or 'none'} -> RETRY_LOCAL "
            "(targeted facet-corrective)"
        )
    elif classification == "IRRELEVANT":
        # D-050 TR9c: evidence is about a different topic. Query rewrite to
        # resurface the right family before a WEB grade.
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR9c", False
        explain.append(
            f"evidence-set classification IRRELEVANT (label={classification!r}); "
            "evidence about a different topic -> RETRY_LOCAL (query rewrite)"
        )
    elif classification == "CONTRADICTED":
        # D-050 TR10: evidence-set contradiction not seen per-facet — including
        # a genuine negative that IS the answer (D-049 F/B-class). Corroborate;
        # never GENERATE from a contradictory reading.
        diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR10", False
        explain.append(
            f"evidence-set classification CONTRADICTED (label={classification!r}); "
            "negative/opposing reading -> RETRY_LOCAL (corroborate)"
        )
    elif coverage == COVERAGE_GENERATE and diag.relevance_related:
        if classification == "SUFFICIENT" and answerable:
            diag.decision, diag.rule, diag.answerable = "GENERATE", "TR3", True
            explain.append(
                f"coverage={coverage:.2f} (all {len(facets)} facets SUPPORTED), "
                f"evidence relevant, classification SUFFICIENT={classification!r} "
                f"and answerable={answerable} -> GENERATE"
            )
        else:
            # D-050: TR3 now requires the evidence-set label to CONFIRM the
            # count (support of the ANSWER, not support-of-absence) and a YES
            # answerable. A missing/empty/unlexicon label or NO answerable
            # fails closed through the gradient — never GENERATE.
            diag.decision, diag.rule, diag.answerable = "RETRY_LOCAL", "TR4", False
            explain.append(
                f"coverage={coverage:.2f} but evidence-set label "
                f"{classification!r} answerable={answerable} fails TR3 four-way "
                "confirmation -> RETRY_LOCAL (targeted facet-corrective)"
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
        "question_relevance": {"noul": 0.92},
        "f0_supported": {"noul": 0.88}, "f0_contradicted": {"noul": 0.05},
        "f0_sufficient": {"noul": 0.90}, "f0_support_type": {"choice": "DIRECT"},
        "f1_supported": {"noul": 0.80}, "f1_contradicted": {"noul": 0.10},
        "f1_sufficient": {"noul": 0.80}, "f1_support_type": {"choice": "DIRECT"},
    }
    diag = aggregate_triage(chat, test_facets, sig)
    print(f"  diag=> decision={diag.decision} rule={diag.rule} "
          f"coverage={diag.coverage:.2f} answerable={diag.answerable}")

    # D-047 answerability inversion regression: a facet asserting the sought
    # value is ABSENT, marked SUPPORTED, must fail closed (ABSTAIN/TR8) even at
    # full coverage — never GENERATE/TR3 (g080-class).
    absence_facets = [
        "no resulting accuracy value printed in the books",
        "exercise 9 asks to train SVM on MNIST with one-versus-all",
    ]
    chat_abs = {
        "question_relevance": {"noul": 0.97},
        "f0_supported": {"noul": 0.95}, "f0_contradicted": {"noul": 0.02},
        "f0_sufficient": {"noul": 0.90}, "f0_support_type": {"choice": "DIRECT"},
        "f1_supported": {"noul": 0.93}, "f1_contradicted": {"noul": 0.03},
        "f1_sufficient": {"noul": 0.90}, "f1_support_type": {"choice": "DIRECT"},
    }
    diag_abs = aggregate_triage(chat_abs, absence_facets, sig)
    print(f"  absence-guard=> decision={diag_abs.decision} rule={diag_abs.rule} "
          f"coverage={diag_abs.coverage:.2f} answerable={diag_abs.answerable} "
          f"absence_facets={diag_abs.absence_facets}")
    ok_abs = (
        diag_abs.decision == "ABSTAIN" and diag_abs.rule == "TR8"
        and diag_abs.answerable is False
    )
    # control: the same absence facet marked MISSING must NOT trip TR8 (no
    # proof of absence -> normal partial evidence path).
    chat_abs_miss = dict(chat_abs)
    chat_abs_miss["f0_supported"] = {"noul": 0.10}
    chat_abs_miss["f0_sufficient"] = {"noul": 0.10}
    diag_abs_miss = aggregate_triage(chat_abs_miss, absence_facets, sig)
    print(f"  absence-guard(missing)=> decision={diag_abs_miss.decision} "
          f"rule={diag_abs_miss.rule}")
    ok_miss = diag_abs_miss.rule != "TR8"
    # D-069 TR11: the same absence facet is now terminal via TR11 rather than
    # falling through to RETRY_LOCAL. Absence cannot be corroborated, so the
    # control case moves from "normal partial evidence path" to fail-closed
    # ABSTAIN, which is the whole point of the rule.
    ok_tr11 = (
        diag_abs_miss.decision == "ABSTAIN"
        and diag_abs_miss.rule == "TR11"
        and diag_abs_miss.answerable is False
    )
    print(f"  D-047 regression: TR8-ABSTAIN={ok_abs} "
          f"no-false-TR8-when-unsupported={ok_miss}")
    print(f"  D-069 TR11 terminal-absence: {ok_tr11}")
    if not (ok_abs and ok_miss and ok_tr11):
        sys.exit("D-047 absence-guard / D-069 TR11 regression FAILED")

    # D-050 answerability interface + routing (memo 2026-09-22, PROPOSED).
    # parse helpers: frozen lexicon + fail-closed on absent/unknown values.
    p1 = parse_classification({"answerability_classification": {"choice": "SUFFICIENT"}})
    p2 = parse_classification({"answerability_classification": {"choice": "NOPE"}})
    p3 = parse_classification({})
    p4 = parse_answerable({"answerable": {"choice": "YES"}})
    p5 = parse_answerable({"answerable": {"choice": "NO"}})
    ok_parse = (p1 == "SUFFICIENT" and p2 == "" and p3 == ""
                and p4 is True and p5 is False)
    print(f"  D-050 parse: SUFFICIENT={p1!r} junk={p2!r} empty={p3!r} "
          f"answerable YES={p4} NO={p5} -> {ok_parse}")

    # g080-shaped chat, coverage 1.0, label UNKNOWN/NO
    # -> ABSTAIN/TR9a (never GENERATE, even though per-facet statuses complete).
    chat_labels = {
        "answerability_classification": {"choice": "UNKNOWN"},
        "answerable": {"choice": "NO"},
    }
    diag_tr9a = aggregate_triage({**chat, **chat_labels}, test_facets, sig)
    ok_tr9a = diag_tr9a.decision == "ABSTAIN" and diag_tr9a.rule == "TR9a"
    print(f"  TR9a=> decision={diag_tr9a.decision} rule={diag_tr9a.rule} "
          f"coverage={diag_tr9a.coverage:.2f} -> {ok_tr9a}")

    # genuine negative F/B-class: no per-facet contradiction, coverage 1.0,
    # label CONTRADICTED/YES -> RETRY_LOCAL/TR10 (corroborate, never GENERATE).
    chat_tr10 = {
        "answerability_classification": {"choice": "CONTRADICTED"},
        "answerable": {"choice": "YES"},
    }
    diag_tr10 = aggregate_triage({**chat, **chat_tr10}, test_facets, sig)
    ok_tr10 = diag_tr10.rule == "TR10" and diag_tr10.decision == "RETRY_LOCAL"
    print(f"  TR10=> decision={diag_tr10.decision} rule={diag_tr10.rule} "
          f"coverage={diag_tr10.coverage:.2f} -> {ok_tr10}")

    # clean G-class: coverage 1.0 + SUFFICIENT + YES -> GENERATE/TR3 (the
    # four-way confirmation now REQUIRED).
    chat_gen = {
        "answerability_classification": {"choice": "SUFFICIENT"},
        "answerable": {"choice": "YES"},
    }
    diag_gen = aggregate_triage({**chat, **chat_gen}, test_facets, sig)
    ok_gen = diag_gen.decision == "GENERATE" and diag_gen.rule == "TR3"
    print(f"  TR3(confirm)=> decision={diag_gen.decision} rule={diag_gen.rule} "
          f"coverage={diag_gen.coverage:.2f} -> {ok_gen}")

    # fail-closed: coverage 1.0 but unparseable/empty label -> not GENERATE
    # (falls to the RETRY_LOCAL gradient); NO answerable also blocks GENERATE.
    diag_parse_fail = aggregate_triage(dict(chat), test_facets, sig)
    ok_parse_fail = diag_parse_fail.decision != "GENERATE"
    chat_no_ans = {
        "answerability_classification": {"choice": "SUFFICIENT"},
        "answerable": {"choice": "NO"},
    }
    diag_no_ans = aggregate_triage({**chat, **chat_no_ans}, test_facets, sig)
    ok_no_ans = diag_no_ans.decision != "GENERATE"
    print(f"  fail-closed: empty-label->{diag_parse_fail.decision}/{diag_parse_fail.rule} "
          f"no-answerable->{diag_no_ans.decision}/{diag_no_ans.rule} -> "
          f"{ok_parse_fail and ok_no_ans}")

    # INSUFFICIENT/IRRELEVANT labels -> RETRY_LOCAL rules TR9b/TR9c.
    chat_insuff = {
        "answerability_classification": {"choice": "INSUFFICIENT"},
        "answerable": {"choice": "NO"},
    }
    diag_insuff = aggregate_triage({**chat, **chat_insuff}, test_facets, sig)
    ok_insuff = diag_insuff.rule == "TR9b"
    chat_irrel = {
        "answerability_classification": {"choice": "IRRELEVANT"},
        "answerable": {"choice": "NO"},
    }
    diag_irrel = aggregate_triage({**chat, **chat_irrel}, test_facets, sig)
    ok_irrel = diag_irrel.rule == "TR9c"
    print(f"  INSUFFICIENT->{diag_insuff.rule} IRRELEVANT->{diag_irrel.rule} "
          f"-> {ok_insuff and ok_irrel}")

    ok_d050 = (ok_parse and ok_tr9a and ok_tr10 and ok_gen
               and ok_parse_fail and ok_no_ans and ok_insuff and ok_irrel)
    print(f"  D-050 interface/routing regression: {'PASS' if ok_d050 else 'FAIL'}")
    if not ok_d050:
        sys.exit("D-050 answerability interface/routing regression FAILED")
