"""Production abstention gate: derive required facts, grade them, decide to abstain.

Kept out of graph.py so it can be measured on its own before any live edge is
wired. The rule ladder mirrors the eval-validated router (TR8/TR11): a required
fact that asserts the sought value is absent from the corpus is terminal, whether
or not the evidence supports the absence statement, because absence cannot be
corroborated into existence.

Two deliberate differences from the eval router:

- Facts are derived from the question at inference. Dataset labels are never
  read; that is the whole point of the F1 gate.
- On an internal error the gate returns PASS rather than ABSTAIN. The production
  graph prefers recovery over refusal, and an LLM hiccup must not refuse every
  query. Errors are reported so the caller can log them.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from models import FactSupportReport, RequiredFacts
from policy import Stage

logger = logging.getLogger(__name__)

FACT_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "State the atomic propositions that a correct answer to the question must assert.\n"
        "Write each as a short DECLARATIVE statement of content, not a question and not a "
        "description of the question.\n\n"
        "Rules:\n"
        "- 2 to 4 statements. Split distinct sources, hops, or quantities; merge trivia.\n"
        "- State the CONTENT that must be established. Never restate the question, never "
        "say what is being asked, and never speculate about the question's framing.\n"
        "- Use the terminology a textbook would use for that content, not the asker's "
        "phrasing, so each statement is searchable against source text.\n"
        "- If the question asks for a specific number, score, date, named record, or "
        "comparison, include a statement naming that exact quantity as a requirement.\n"
        "- If the question presupposes something the sources may not contain, state that "
        "as a requirement rather than assuming it.\n"
        "- Output JSON conforming strictly to schema properties."
    )),
    ("human", "Question: {question}"),
])

FACT_GRADING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict evidence judge. For EACH required fact, decide whether the "
        "supplied evidence states or clearly entails it.\n\n"
        "Rules:\n"
        "- Judge each fact against the evidence ALONE. Same topic is not support.\n"
        "- A fact asserting that something is ABSENT from the sources is SUPPORTED only "
        "when the evidence establishes that absence. Evidence that merely fails to "
        "mention it is NOT support of absence.\n"
        "- If the evidence is on-topic but incomplete, mark that fact unsupported and "
        "classify the set INSUFFICIENT.\n"
        "- 'UNKNOWN' means the evidence shows the sought value is not present.\n"
        "- 'answerable' must be about whether an ANSWER can be supported, never about "
        "support of absence.\n"
        "- Keep each reason under 15 words; long reasons cause truncation.\n"
        "Output JSON conforming strictly to schema properties."
    )),
    ("human", "Question: {question}\n\nRequired facts:\n{facts}\n\nEvidence:\n{evidence}"),
])


def normalize_math(text: str) -> str:
    result = str(text or "").lower()
    for symbol, replacement in {
        ">=": " ge ", "<=": " le ", "!=": " ne ", "->": " to ", "â©¾": " ge ", "â‰¥": " ge ",
        "â‰¤": " le ", "Ã—": " times ", "|": " ", "^": " ",
    }.items():
        result = result.replace(symbol, replacement)
    return result


def content_tokens(text: str) -> set[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", normalize_math(text))
    return {token for token in normalized.split() if len(token) >= 3}


def overlaps(fact: str, evidence: str, floor: float = 0.12) -> bool:
    wanted = content_tokens(fact)
    if not wanted:
        return False
    return len(wanted & content_tokens(evidence)) / len(wanted) >= floor


async def derive_required_facts(question: str, router: Any, config: Any = None) -> list[str]:
    result = await router.ainvoke_prompt(
        Stage.DOC_GRADING, FACT_EXTRACTION_PROMPT, {"question": question}, RequiredFacts
    )
    return [str(item).strip() for item in (result.facts or []) if str(item).strip()]


async def grade_facts(
    question: str,
    facts: list[str],
    evidence: str,
    router: Any,
    config: Any = None,
) -> FactSupportReport:
    listing = "\n".join(f"- {fact}" for fact in facts)
    return await router.ainvoke_prompt(
        Stage.DOC_GRADING,
        FACT_GRADING_PROMPT,
        {"question": question, "facts": listing, "evidence": evidence},
        FactSupportReport,
    )


def decide(report: FactSupportReport, facts: list[str]) -> dict[str, Any]:
    """Apply the abstention rule ladder. Returns a decision record."""
    from abstention_gate import facet_asserts_absence

    verdicts = {verdict.fact.strip(): verdict for verdict in report.verdicts}
    absence_unsupported = [
        fact for fact in facts
        if facet_asserts_absence(fact) and not (verdicts.get(fact) and verdicts[fact].supported)
    ]
    absence_supported = [
        fact for fact in facts
        if facet_asserts_absence(fact) and verdicts.get(fact) and verdicts[fact].supported
    ]
    supported = [fact for fact in facts if verdicts.get(fact) and verdicts[fact].supported]
    coverage = len(supported) / len(facts) if facts else 0.0

    if not facts:
        return {
            "decision": "PASS", "rule": "G0", "coverage": 0.0,
            "reason": "no required facts derived; cannot judge",
        }
    if coverage == 1.0 and report.classification == "SUFFICIENT" and report.answerable:
        # Precedence: a confident, complete, affirmative verdict wins. The
        # absence rules must never override "every required fact is supported
        # and the evidence set is sufficient" â€” that ordering produced false
        # abstentions on g060 and g066, where the grader was explicit and the
        # absence pattern still matched a derived fact.
        return {
            "decision": "PASS", "rule": "G3", "coverage": coverage,
            "reason": f"all {len(facts)} derived facts supported and the evidence set is sufficient",
        }
    if absence_supported:
        return {
            "decision": "ABSTAIN", "rule": "G8", "coverage": coverage,
            "reason": f"required facts assert the sought value is absent and the evidence agrees: {absence_supported[0][:90]}",
        }
    if absence_unsupported:
        return {
            "decision": "ABSTAIN", "rule": "G11", "coverage": coverage,
            "reason": f"required facts assert the sought value is absent: {absence_unsupported[0][:90]}",
        }
    if report.classification == "UNKNOWN" or not report.answerable:
        return {
            "decision": "ABSTAIN", "rule": "G9a", "coverage": coverage,
            "reason": f"evidence set says the sought value is not present (classification={report.classification})",
        }
    if coverage == 0.0 and report.classification in ("INSUFFICIENT", "CONTRADICTED"):
        # Zero support with an explicitly incomplete evidence set is the same
        # situation as no evidence (TR1): answering would mean answering from
        # nothing. A question can signal absence by asking for a specific
        # quantity that does not exist, without any derived fact asserting
        # absence in so many words, which is the g082 case.
        return {
            "decision": "ABSTAIN", "rule": "G5", "coverage": coverage,
            "reason": f"no required fact is supported and the evidence set is {report.classification}",
        }
    return {
        "decision": "PASS", "rule": "G4", "coverage": coverage,
        "reason": f"coverage {coverage:.2f} with classification {report.classification}; defer to the existing recovery path",
    }


def _answerability_enabled() -> bool:
    """Jev answerability pre-check. OFF by default, opt IN with KSTATE_JEV_GATE=1.

    SHIPPED ON 2026-10-04, MEASURED, AND TURNED BACK OFF THE SAME DAY.

    Wiring it between `refine` and `generate` was correct and the wiring is kept.
    The DEFAULT is the problem. Measured over all 50 books_v2 cases at the wired
    placement (evaluation/suite/gate_wired_placement.py):

        18 of 44 answerable cases REFUSED  -> 40.9% false refusal
         4 of  6 unanswerable cases refused -> 66.7% true refusal

    Exp B had measured 6/44 (13.6%) on the FROZEN LOCAL WINDOW, which is why the
    gate looked safe to ship. At the wired placement it refuses almost everything
    except direct retrieval:

        direct_retrieval          1/17 =  6%
        retrieval_discrimination  4/8  = 50%
        conceptual_synthesis      4/8  = 50%
        cross_document            4/5  = 80%
        multi_hop                 5/6  = 83%

    That is not a threshold that needs tuning. The gate asks "can the question be
    answered using ONLY this evidence", and the evidence for a multi_hop or
    cross_document question is spread across chunks BY DEFINITION - those are
    answerable precisely because they synthesise. The criterion is measuring
    something orthogonal to what `answerability: answerable` means in this dataset,
    so no threshold on the current criteria separates the two classes; loosening
    them would move the line without fixing the mismatch.

    A redesign would have to judge "is there enough here to ATTEMPT an answer"
    rather than "does this window fully determine it", and would have to be
    re-measured per category. That is a real piece of work with a real budget, so
    the honest state today is: wired, measured, found wrong, OFF.
    """
    return os.getenv("KSTATE_JEV_GATE", "0") == "1"


def _gate_local_only() -> bool:
    """Closed-book predicate toggle for the Stage 3 screen. OFF by default,
    opt IN with KSTATE_GATE_LOCAL_ONLY=1.

    Under the default predicate the screen judges the post-refine context, which
    the CRAG web rescue may have supplemented. EVALUATION.md 8.60 measured what
    that costs on the negative class: 8 of 12 unanswerable cases accepted, and 7
    of those 8 were bought by web evidence the frozen local-only split had
    refused (noul 0.06-0.19). A corpus-scoped negative ("the books do not answer
    this") is labeled against the books, so under this mode the question is put
    to local evidence only, and web supplementation cannot flip it.
    """
    return os.getenv("KSTATE_GATE_LOCAL_ONLY", "0") == "1"


def _jev_client():
    """Build a JevClient from the eval suite, or None if unavailable.

    The model is PINNED to the one the thresholds were measured on. The adapter
    default is "jev-latest", which can drift under a frozen threshold; the Step 2
    log records jev-1.13.0.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "evaluation" / "suite"))
        from jev_adapter import JevClient  # type: ignore
        return JevClient(model=os.getenv("JEV_MODEL", "jev-1.13.0"))
    except Exception as exc:  # pragma: no cover - import/env dependent
        logger.warning("Jev adapter unavailable (%s); falling back to rules", exc)
        return None


def build_answerability_questions(question: str) -> dict[str, Any]:
    """One categorical question plus a continuous sufficiency noul.

    The reframing is the whole point: the production grader asks "is this chunk
    relevant?", which a chunk can answer yes to while omitting the specific
    condition the question asks for. These ask the property we actually want.

    The explicit NO criteria are the safeguard against permissive context
    smoothing - a 12-chunk textbook window reads as highly relevant even when
    the asked-for term never appears.
    """
    return {
        "answerable": {
            "type": "choice",
            "instructions": (
                "Can the question be answered using ONLY the factual claims, "
                "equations and definitions explicitly stated in the supplied "
                "evidence chunks?\n"
                "Answer NO if:\n"
                "1. Answering would require outside facts, equations or "
                "context not present below.\n"
                "2. The evidence discusses the topic generally but omits the "
                "specific condition, quantity or derivation the question asks "
                "for.\n"
                "3. The specific entity, value or term the question names "
                "never appears in the evidence."
            ),
            "criteria": {
                "YES": ("The evidence explicitly contains what the question "
                        "asks for, so a complete answer can be written using "
                        "it alone."),
                "NO": ("The evidence lacks the specific fact, condition or "
                       "value the question asks for, or only covers the "
                       "general topic."),
            },
        },
        "sufficiency_noul": {
            "type": "noul",
            "instructions": (
                "How confident are you that the supplied evidence alone is "
                "enough to fully answer the question?"
            ),
        },
    }


# Measured operating point (EVALUATION.md 8.12, all 50 cases):
#   answerable with evidence present : min noul 0.35
#   unanswerable                     : max noul 0.17
# Any cut in (0.17, 0.35) classified all 37 correctly with no tuning.
ANSWERABILITY_NOUL_FLOOR = float(os.getenv("KSTATE_JEV_NOUl_FLOOR", "0.26"))


# --- Stage 3 screen of the composed gate: collective sufficiency noul --------
#
# The s8.12/Step-2 collective-sufficiency question, verbatim. The Step 2 log
# (evaluation/results/jev_gate_step2_2026-10-12.calls.jsonl, judge jev-1.13.0)
# measured THIS instrument at THIS threshold on the 56 frozen contexts:
#   canonical tau=0.20: A2 55/56 = 0.9821, A3 2/44 (g062, g083), A4 1/12 (n001)
# and it is the only arm with a pre-registered passing point (tau 0.20 and 0.25
# pass A3<=10% / A4<=15%; the retired per-fact-min arm has none). The retired
# arms and the correction that produced these numbers are in EVALUATION.md
# 8.42-8.43, 8.54 and the 2026-10-16 Step 2 reconciliation; do not revive them
# here without a new measurement.
COLLECTIVE_NOUL_QUESTION = {
    "type": "noul",
    "instructions": (
        "Can this question be answered using ONLY the supplied evidence? "
        "A definite answer must exist, including a definite yes/no or a genuine negative."
    ),
    "criteria": {
        "true": "A definite answer can be produced from this evidence.",
        "false": "No definite answer exists in this evidence: either it requires "
                 "outside facts, the topic is present but the specific condition "
                 "is missing, or the named term never appears.",
    },
}
JEV_NOUL_THRESHOLD = float(os.getenv("KSTATE_JEV_NOUL_THRESHOLD", "0.20"))


def _collective_state(question: str, context: str) -> str:
    """The exact state renderer the Step 2 measurement used, byte-for-byte.

    Every predicate is representation-relative (AGENTS rule 10): the threshold
    was measured against this string shape, so the wired gate must feed the
    judge the same shape - not a re-rendered chunk list with index headers.
    """
    return f"Question: {question}\n\nRetrieved evidence chunks:\n{context}"


async def collective_noul_precheck(question: str, context: str) -> dict[str, Any] | None:
    """Stage 3: one collective-sufficiency noul on the refined context.

    Returns None on ANY operational failure (unavailable client, transport,
    parse, missing or non-numeric noul). The caller must classify None as an
    operational error, never as an abstention (AGENTS: classify a verdict,
    never a default). The returned detail carries state_sha256 so the wired
    call can be diffed against the measured Step 2 state for the same case.
    """
    client = _jev_client()
    if client is None or not (context or "").strip():
        return None
    state = _collective_state(question, context)
    try:
        result = await asyncio.to_thread(
            client.call, state, {"collective_noul": dict(COLLECTIVE_NOUL_QUESTION)})
        if not result.ok or not result.response_json:
            logger.warning("Jev collective-noul call failed (%s)",
                           result.api_failure or result.parsing_failure)
            return None
        answers = result.response_json.get("answers", {})
        noul = (answers.get("collective_noul") or {}).get("noul")
        if not isinstance(noul, (int, float)):
            return None
        meta = getattr(result, "meta", None)
        detail = {
            "rule": "JEV_COLLECTIVE_NOUL",
            "jev_noul": float(noul),
            "threshold": JEV_NOUL_THRESHOLD,
            "state_sha256": hashlib.sha256(state.encode("utf-8")).hexdigest(),
            # Retry transparency: the adapter retries transient statuses
            # internally; the attempt count and final HTTP status travel with
            # the decision so a retried call can never read as a first attempt.
            "jev_attempts": getattr(meta, "attempts", None),
            "jev_status": getattr(meta, "raw_status", None),
        }
        if float(noul) < JEV_NOUL_THRESHOLD:
            return {**detail, "decision": "ABSTAIN",
                    "reason": (f"collective sufficiency noul {noul} < "
                               f"{JEV_NOUL_THRESHOLD} on the refined context")}
        return {**detail, "decision": "PASS",
                "reason": (f"collective sufficiency noul {noul} >= "
                           f"{JEV_NOUL_THRESHOLD}")}
    except Exception as exc:
        logger.warning("collective-noul precheck errored (%s)", exc)
        return None
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


async def answerability_precheck(question: str, docs: list[Any]) -> dict[str, Any] | None:
    """Ask Jev whether the frozen window suffices. None => caller falls back.

    Fail-open by construction: any transport, parse or configuration error
    returns None so the rule ladder still decides. A gate that silently stops
    refusing because its judge was unreachable is worse than the ladder.
    """
    client = _jev_client()
    if client is None or not docs:
        return None
    try:
        from jev_adapter import format_state_holistic  # type: ignore

        state = format_state_holistic(
            question, [],
            [str(getattr(d, "page_content", "") or "") for d in docs],
        )
        result = await asyncio.to_thread(
            client.call, state, build_answerability_questions(question))
        if not result.ok or not result.response_json:
            logger.warning("Jev answerability call failed (%s); falling back to rules",
                           result.api_failure or result.parsing_failure)
            return None
        answers = result.response_json.get("answers", {})
        choice = str((answers.get("answerable") or {}).get("choice", "")).upper()
        noul = (answers.get("sufficiency_noul") or {}).get("noul")
        if choice not in ("YES", "NO"):
            return None

        detail = {
            "rule": "JEV_ANSWERABLE",
            "coverage": None,
            "facts": [],
            "jev_choice": choice,
            "jev_noul": noul,
            "jev_confidence": (answers.get("answerable") or {}).get("confidence"),
        }
        if choice == "NO" or (isinstance(noul, (int, float)) and noul < ANSWERABILITY_NOUL_FLOOR):
            return {
                **detail,
                "decision": "ABSTAIN",
                "reason": ("Jev judged the supplied evidence insufficient to answer "
                           f"(choice={choice}, sufficiency noul={noul})"),
            }
        return {
            **detail,
            "decision": "PASS",
            "reason": ("Jev judged the supplied evidence sufficient "
                       f"(choice={choice}, sufficiency noul={noul})"),
        }
    except Exception as exc:
        logger.warning("answerability pre-check errored (%s); falling back to rules", exc)
        return None
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


async def gate(
    question: str,
    docs: list[Any],
    router: Any,
    evidence_char_budget: int = 12000,
    config: Any = None,
) -> dict[str, Any]:
    """Full gate: derive facts, grade them against the retrieved evidence, decide."""
    if not docs:
        return {
            "decision": "PASS", "rule": "G0", "coverage": 0.0, "facts": [],
            "reason": "no evidence retrieved; the existing retrieval-quality gate owns this case",
        }

    budgeted: list[Any] = []
    spent = 0
    for doc in docs:
        content = str(getattr(doc, "page_content", "") or "")
        if budgeted and spent + len(content) > evidence_char_budget:
            break
        budgeted.append(doc)
        spent += len(content)

    # --- optional answerability pre-check (Jev) -----------------------------
    # OFF by default. Measured on all 50 cases at INR 0.57: 6/6 unanswerable
    # probes refused, 0 false accepts, 1/44 grader-side false abstains, and a
    # noul separation of 0.35 (answerable, evidence present) vs 0.17
    # (unanswerable) that needs no threshold tuning. See EVALUATION.md 8.12.
    #
    # It runs BEFORE fact derivation because it does not need derived facts:
    # that is the whole point. The rule ladder below needs facts inferred from
    # the question, which is what made it fragile.
    if _answerability_enabled():
        pre = await answerability_precheck(question, budgeted)
        if pre is not None:
            pre["evidence_chunks"] = len(budgeted)
            return pre

    try:
        facts = await derive_required_facts(question, router, config=config)
    except Exception as exc:
        logger.warning("fact derivation failed; passing through", exc_info=True)
        return {
            "decision": "PASS", "rule": "G_ERR", "coverage": 0.0, "facts": [],
            "reason": f"fact derivation error ({type(exc).__name__}); pass through rather than refuse",
        }
    if not facts:
        return {
            "decision": "PASS", "rule": "G0", "coverage": 0.0, "facts": [],
            "reason": "no required facts derived; cannot judge",
        }

    evidence = "\n\n".join(
        f"--- CHUNK {index} ---\n{getattr(doc, 'page_content', '')}"
        for index, doc in enumerate(budgeted)
    )
    try:
        report = await grade_facts(question, facts, evidence, router, config=config)
    except Exception as exc:
        logger.warning("fact grading failed; passing through", exc_info=True)
        return {
            "decision": "PASS", "rule": "G_ERR", "coverage": 0.0, "facts": facts,
            "reason": f"fact grading error ({type(exc).__name__}); pass through rather than refuse",
        }

    decision = decide(report, facts)
    decision["facts"] = facts
    decision["classification"] = report.classification
    decision["answerable_label"] = report.answerable
    decision["certainty"] = report.certainty
    decision["evidence_chunks"] = len(budgeted)
    return decision
