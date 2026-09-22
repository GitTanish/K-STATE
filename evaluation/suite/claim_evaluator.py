"""Claim-level evidence evaluator for CRAG.

Replaces the single continuous-score -> threshold judgment (doc_eval_prompt /
eval_each_doc_node) with a narrow, deterministic, auditable pipeline:

    Retrieved evidence
        -> deterministic evidence checks        (no LLM)
        -> claim-level LLM verification         (narrow, per required fact)
        -> deterministic consistency constraints (no LLM)
        -> deterministic aggregation            (no LLM)
        -> CORRECT / AMBIGUOUS / INCORRECT / UNSUPPORTED

The LLM only decides, for each required fact, whether the SUPPLIED evidence
supports / partially supports / is missing / contradicts it. It never answers
the question, never uses outside knowledge, and never decides the final
verdict. All verdict thresholds live here as explicit, tested rules; no LLM
confidence value is part of aggregation.

Production note: this module is standalone - it does NOT modify graph.py or
production retrieval. It reuses the DOC_GRADING policy stage + ModelRouter so
the model is controlled by STAGE_DOC_GRADING_MODEL (or --model in the
benchmark), with reasoning_effort=low attached by model_router.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Deterministic evidence signals (no LLM involved)
# ---------------------------------------------------------------------------

# Words too common to be information-bearing for relatedness/coverage.
FUNCTION_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "what", "which", "when",
    "where", "why", "how", "does", "do", "did", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "will", "would", "can", "could",
    "should", "shall", "may", "might", "must", "in", "on", "at", "by", "for",
    "from", "with", "to", "of", "and", "or", "but", "not", "no", "nor", "its",
    "it", "it's", "they", "them", "their", "we", "you", "your", "our", "us",
    "then", "than", "such", "so", "as", "about", "into", "over", "under",
    "between", "during", "through", "across",
}

RELATED_COVERAGE_THRESHOLD = 0.25


def squash(text: str) -> str:
    """Space-insensitive ground-truth normalization, mirroring the books_v2
    validator (validate_dataset_v2.squash): survives PDF linebreak hyphenation
    and fused-word damage. Kept local so this module stays PyMuPDF-free."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def whitespace_norm(text: str) -> str:
    """Lowercase + collapse whitespace, preserving punctuation for
    substring reasoning. Quote verification accepts this OR squash() form."""
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).strip().lower()


def info_tokens(text: str) -> List[str]:
    """Information-bearing tokens: numbers, original-case tokens (acronyms,
    proper nouns like BN/GD/NFL/MAP), and long content words."""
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


def token_coverage(needle_text: str, haystack_text: str) -> float:
    """Fraction of the needle's info tokens also present in the haystack.
    0.0 if the needle carries no information-bearing tokens."""
    ni = info_tokens(needle_text)
    if not ni:
        return 0.0
    hi = set(info_tokens(haystack_text))
    return len([t for t in ni if t in hi]) / len(ni)


@dataclass
class DeterministicSignals:
    chunk_count: int
    has_evidence: bool
    empty_chunk_indexes: List[int] = field(default_factory=list)
    per_claim_best_coverage: Dict[int, float] = field(default_factory=dict)
    per_claim_best_chunk: Dict[int, int] = field(default_factory=dict)
    best_question_coverage: float = 0.0
    question_coverage_chunk: int = -1
    related: bool = False
    related_value: float = 0.0
    gold_chunk_present: Optional[bool] = None
    gold_chunk_rank: Optional[int] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_count": self.chunk_count,
            "has_evidence": self.has_evidence,
            "empty_chunk_indexes": self.empty_chunk_indexes,
            "per_claim_best_coverage": self.per_claim_best_coverage,
            "per_claim_best_chunk": self.per_claim_best_chunk,
            "best_question_coverage": self.best_question_coverage,
            "question_coverage_chunk": self.question_coverage_chunk,
            "related": self.related,
            "related_value": self.related_value,
            "gold_chunk_present": self.gold_chunk_present,
            "gold_chunk_rank": self.gold_chunk_rank,
            "notes": self.notes,
        }


def compute_deterministic_signals(
    chunks: Sequence[str],
    claims: Sequence[str],
    question: str = "",
    gold_chunk_ids: Optional[Sequence[str]] = None,
    chunk_ids: Optional[Sequence[str]] = None,
) -> DeterministicSignals:
    """Pure evidence checks: availability, lexical/entity/numeric coverage,
    related-material existence, gold-chunk presence/rank."""
    sig = DeterministicSignals(chunk_count=len(chunks), has_evidence=bool(chunks))
    sig.empty_chunk_indexes = [i for i, c in enumerate(chunks) if not c.strip()]
    if not chunks:
        sig.notes.append("no evidence chunks supplied")
        return sig

    questions_cov = 0.0
    for i, c in enumerate(chunks):
        if question:
            cov = token_coverage(question, c)
            if cov > questions_cov:
                questions_cov = cov
                sig.question_coverage_chunk = i
    sig.best_question_coverage = questions_cov

    best_overall = 0.0
    for ci, claim in enumerate(claims):
        best = 0.0
        best_chunk = -1
        for xi, c in enumerate(chunks):
            cov = token_coverage(claim, c)
            if cov > best:
                best = cov
                best_chunk = xi
        sig.per_claim_best_coverage[ci] = best
        sig.per_claim_best_chunk[ci] = best_chunk
        best_overall = max(best_overall, best)

    related_value = max(best_overall, sig.best_question_coverage)
    sig.related_value = related_value
    sig.related = related_value >= RELATED_COVERAGE_THRESHOLD

    if gold_chunk_ids is not None and chunk_ids is not None:
        if gold_chunk_ids:
            present = [pos for pos, cid in enumerate(chunk_ids) if cid in set(gold_chunk_ids)]
            sig.gold_chunk_present = bool(present)
            sig.gold_chunk_rank = present[0] if present else None
            if not present:
                sig.notes.append("no gold chunk among retrieved candidates")
    return sig


# ---------------------------------------------------------------------------
# Narrow claim verification schema + prompt
# ---------------------------------------------------------------------------

class ClaimVerification(BaseModel):
    claim_id: str = Field(description="Exact claim id from the input (c0, c1, ...).")
    claim_text: str = Field(description="Exact verbatim copy of the claim text.")
    status: str = Field(
        description="SUPPORTED | PARTIAL | MISSING | CONTRADICTED",
    )
    evidence_chunk_ids: List[int] = Field(
        default_factory=list,
        description="Zero-based chunk indexes that support/contradict. Empty if none.",
    )
    evidence_quote: str = Field(
        default="", description="Verbatim span from the cited chunks. Empty string if none.",
    )
    confidence: float = Field(0.5, ge=0.0, le=1.0, description="Model confidence (audit only).")
    reason: str = Field(default="", description="Short justification, <= 20 words.")


class BatchedClaimVerification(BaseModel):
    claims: List[ClaimVerification]


CLAIM_STATUSES = ("SUPPORTED", "PARTIAL", "MISSING", "CONTRADICTED")
SUPPORT_WEIGHT = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "MISSING": 0.0, "CONTRADICTED": 0.0}

claim_eval_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You verify whether the retrieved evidence supports each required fact (claim).\n\n"
        "STRICT RULES:\n"
        "- Use ONLY the supplied evidence chunks. Never answer the question from your own "
        "knowledge, never add outside knowledge, never decide an overall answer/verdict.\n"
        "- For each claim decide the evidence's support:\n"
        "  SUPPORTED   - the evidence directly establishes the claim.\n"
        "  PARTIAL     - the evidence concerns the same topic and partially informs the "
        "claim but does NOT fully establish it.\n"
        "  MISSING     - no supplied evidence addresses the claim.\n"
        "  CONTRADICTED- the evidence states the opposite of the claim.\n"
        "- If you claim SUPPORTED or PARTIAL you MUST fill evidence_chunk_ids (zero-based "
        "chunk indexes) and evidence_quote with a VERBATIM span copied from the cited "
        "chunks. If you cannot quote a real span from the evidence, the correct status is "
        "MISSING, not SUPPORTED.\n"
        "- Keep each reason under 20 words; quotes may be longer.\n"
        "- Echo claim_id and claim_text exactly as given."
    )),
    ("human", "Question: {question}\n\nClaims (required facts):\n{claims}\n\n"
              "Retrieved evidence chunks:\n{chunks}"),
])


# ---------------------------------------------------------------------------
# Deterministic consistency constraints on the LLM claim output
# ---------------------------------------------------------------------------

@dataclass
class ClaimResult:
    claim_index: int
    claim_text: str
    status: str
    evidence_chunk_ids: List[int] = field(default_factory=list)
    evidence_quote: str = ""
    quote_verified: bool = False
    confidence: float = 0.0
    reason: str = ""
    notes: List[str] = field(default_factory=list)


def constrain_claim_results(
    chunks: Sequence[str],
    claims: Sequence[str],
    raw_results: Sequence[ClaimVerification],
    chunk_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[ClaimResult], List[str]]:
    """Hard constraints: claim identity, status enum, chunk index validity,
    verbatim-quote containment. Never trusts the LLM on anything checkable."""
    notes: List[str] = []
    by_key: Dict[str, ClaimVerification] = {}
    for r in raw_results:
        key = r.claim_id or whitespace_norm(r.claim_text)
        if key in by_key:
            notes.append(f"duplicate claim result dropped: {key!r}")
        by_key[key] = r

    results: List[ClaimResult] = []
    for i, claim in enumerate(claims):
        cid = f"c{i}"
        raw = by_key.get(cid) or by_key.get(whitespace_norm(claim))
        if raw is None:
            results.append(ClaimResult(
                claim_index=i, claim_text=claim, status="MISSING",
                reason="claim omitted by verifier; treated as unsupported",
                notes=["claim not returned by verifier"],
            ))
            continue
        status = raw.status.strip().upper()
        if status not in CLAIM_STATUSES:
            results.append(ClaimResult(
                claim_index=i, claim_text=claim, status="MISSING",
                reason=f"invalid status {raw.status!r}; treated as unsupported",
                notes=["status out of enum"],
            ))
            continue
        if whitespace_norm(raw.claim_text or "") != whitespace_norm(claim):
            results.append(ClaimResult(
                claim_index=i, claim_text=claim, status="MISSING",
                reason="claim_text mismatch (verifier rewrote claim); treated as unsupported",
                notes=["claim_text echo mismatch"],
            ))
            continue

        valid_ids = sorted({idx for idx in raw.evidence_chunk_ids if 0 <= idx < len(chunks)})
        out_ids = [idx for idx in raw.evidence_chunk_ids if idx not in valid_ids]
        if out_ids and (raw.evidence_quote or status in ("SUPPORTED", "PARTIAL")):
            notes.append(f"claim c{i} cited out-of-range chunk(s) {out_ids}")

        verified = False
        if status in ("SUPPORTED", "PARTIAL"):
            quote = whitespace_norm(raw.evidence_quote or "")
            pool = [chunks[idx] for idx in valid_ids] or list(chunks)
            if quote:
                if any(
                    whitespace_norm(c).find(quote) >= 0 or _squash_contains(c, raw.evidence_quote)
                    for c in pool
                ):
                    verified = True
                else:
                    notes.append(f"claim c{i}: quote not found in cited chunk(s)")
            if not verified:
                status = "PARTIAL" if status == "SUPPORTED" else "MISSING"
                reason = ("quoted evidence not verified in cited chunk; downgraded" if verified is False
                          else "status requires evidence quote; downgraded")
                results.append(ClaimResult(
                    claim_index=i, claim_text=claim, status=status,
                    evidence_chunk_ids=valid_ids, evidence_quote=raw.evidence_quote,
                    quote_verified=False, confidence=raw.confidence, reason=reason,
                    notes=["quote verification failed"],
                ))
                continue

        results.append(ClaimResult(
            claim_index=i, claim_text=claim, status=status,
            evidence_chunk_ids=valid_ids, evidence_quote=raw.evidence_quote,
            quote_verified=verified, confidence=raw.confidence, reason=raw.reason,
        ))

    # Phantom claims (ids/texts not in the input) are ignored with an audit note.
    known = set(f"c{i}" for i in range(len(claims))) | {whitespace_norm(c) for c in claims}
    for r in raw_results:
        key = r.claim_id or whitespace_norm(r.claim_text)
        if key not in known:
            notes.append(f"phantom claim rejected: {key!r}")
    return results, notes


def _squash_contains(chunk: str, quote: str) -> bool:
    s_chunk, s_quote = squash(chunk), squash(quote)
    return bool(s_quote) and s_quote in s_chunk


# ---------------------------------------------------------------------------
# Deterministic aggregation
# ---------------------------------------------------------------------------

@dataclass
class ClaimEvaluation:
    verdict: str
    rule: str
    support: float
    contradicted: bool
    claim_results: List[ClaimResult]
    signals: DeterministicSignals
    related: bool
    notes: List[str]
    explain: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "rule": self.rule,
            "support": self.support,
            "contradicted": self.contradicted,
            "related": self.related,
            "claims": [
                {
                    "claim_index": c.claim_index,
                    "status": c.status,
                    "evidence_chunk_ids": c.evidence_chunk_ids,
                    "quote_verified": c.quote_verified,
                    "reason": c.reason,
                }
                for c in self.claim_results
            ],
            "signals": self.signals.to_dict(),
            "explain": self.explain,
        }


def aggregate_claims(
    chunks: Sequence[str],
    claims: Sequence[str],
    claim_results: Sequence[ClaimResult],
    signals: DeterministicSignals,
    answerable: bool = True,
) -> ClaimEvaluation:
    """The single, explicit, model-independent verdict function.

    Support weight per claim: SUPPORTED=1.0, PARTIAL=0.5, MISSING/CONTRADICTED=0.0.
    R1 no evidence                          -> INCORRECT  (fail-closed)
    R2 all claims supported, no contradiction -> CORRECT
    R3 some supported (0 < support < 1)      -> AMBIGUOUS
    R4 nothing supported but related evidence -> AMBIGUOUS
    R5 any contradiction                     -> at most AMBIGUOUS
    R6 nothing supported, no related evidence -> INCORRECT
    R7 not answerable and nothing supported  -> UNSUPPORTED
    """
    explain: List[str] = []
    notes: List[str] = list(signals.notes)
    contradicted = any(c.status == "CONTRADICTED" for c in claim_results)

    if not claims:
        return ClaimEvaluation(
            verdict="INCORRECT", rule="R0", support=0.0, contradicted=False,
            claim_results=list(claim_results), signals=signals, related=False,
            notes=["no claims supplied"], explain=["no required facts to verify; fail-closed"],
        )

    if not signals.has_evidence:
        return ClaimEvaluation(
            verdict="INCORRECT", rule="R1", support=0.0, contradicted=contradicted,
            claim_results=list(claim_results), signals=signals, related=False,
            notes=notes, explain=["no evidence chunks produced by retrieval; fail-closed"],
        )

    weights = [SUPPORT_WEIGHT[c.status] for c in claim_results]
    support = sum(weights) / len(weights)
    all_supported = all(c.status == "SUPPORTED" for c in claim_results)
    explain.append(
        f"support={support:.2f} ({sum(w == 1.0 for w in weights)} supported, "
        f"{sum(w == 0.5 for w in weights)} partial, "
        f"{sum(w == 0.0 for w in weights)} unsupported over {len(claims)} claims)"
    )
    if contradicted:
        explain.append(f"{sum(1 for c in claim_results if c.status == 'CONTRADICTED')} claim(s) contradicted by evidence")
    if signals.related and support == 0.0:
        explain.append(f"related evidence present (coverage {signals.related_value:.2f} >= "
                       f"{RELATED_COVERAGE_THRESHOLD}) but no claim supported")

    if not answerable:
        verdict, rule = ("UNSUPPORTED", "R7")

    elif support == 1.0 and all_supported:
        verdict, rule = ("CORRECT", "R2")

    elif any(c.status == "CONTRADICTED" for c in claim_results):
        verdict, rule = ("AMBIGUOUS", "R5")

    elif support < 1.0 and support > 0.0:
        verdict, rule = ("AMBIGUOUS", "R3")

    elif signals.related:
        verdict, rule = ("AMBIGUOUS", "R4")

    else:
        verdict, rule = ("INCORRECT", "R6")

    explain.append(rule)
    return ClaimEvaluation(
        verdict=verdict, rule=rule, support=support, contradicted=contradicted,
        claim_results=list(claim_results), signals=signals,
        related=signals.related, notes=notes, explain=explain,
    )


# ---------------------------------------------------------------------------
# Orchestration (async, fail-closed)
# ---------------------------------------------------------------------------

def format_claim_block(claims: Sequence[str]) -> str:
    return "\n".join(f"c{i}: {t}" for i, t in enumerate(claims))


def format_chunk_block(chunks: Sequence[str]) -> str:
    return "\n\n".join(
        f"--- CHUNK INDEX {i} ---\n{c}" for i, c in enumerate(chunks)
    )


async def evaluate_claims(
    router: Any,
    question: str,
    chunks: Sequence[str],
    claims: Sequence[str],
    answerable: bool = True,
    gold_chunk_ids: Optional[Sequence[str]] = None,
    chunk_ids: Optional[Sequence[str]] = None,
) -> ClaimEvaluation:
    """Full claim-level pipeline. Router exceptions fail closed to INCORRECT
    exactly like the legacy grader (graph.eval_each_doc_node)."""
    from policy import Stage

    signals = compute_deterministic_signals(chunks, claims, question, gold_chunk_ids, chunk_ids)
    if not signals.has_evidence or not claims:
        results: List[ClaimResult] = []
        return aggregate_claims(chunks, claims, results, signals, answerable=answerable)

    try:
        res = await router.ainvoke_prompt(
            Stage.DOC_GRADING,
            claim_eval_prompt,
            {
                "question": question,
                "claims": format_claim_block(claims),
                "chunks": format_chunk_block(chunks),
            },
            BatchedClaimVerification,
        )
        raw = res.claims if hasattr(res, "claims") else []
    except Exception:
        notes = ["claim verification failed (LLM error); fail-closed"]
        results = [
            ClaimResult(claim_index=i, claim_text=c, status="MISSING",
                        reason="verifier error; treated as unsupported")
            for i, c in enumerate(claims)
        ]
        eval_out = aggregate_claims(chunks, claims, results, signals, answerable=answerable)
        eval_out.notes.extend(notes)
        eval_out.explain.append("verifier LLM call raised; all claims unsupported")
        return eval_out

    results, constraint_notes = constrain_claim_results(chunks, claims, raw, chunk_ids)
    eval_out = aggregate_claims(chunks, claims, results, signals, answerable=answerable)
    eval_out.notes.extend(constraint_notes)
    return eval_out