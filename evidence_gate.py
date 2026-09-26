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

import logging
import re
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
        ">=": " ge ", "<=": " le ", "!=": " ne ", "->": " to ", "⩾": " ge ", "≥": " ge ",
        "≤": " le ", "×": " times ", "|": " ", "^": " ",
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
        # and the evidence set is sufficient" — that ordering produced false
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

    budgeted: list[Any] = []
    spent = 0
    for doc in docs:
        content = str(getattr(doc, "page_content", "") or "")
        if budgeted and spent + len(content) > evidence_char_budget:
            break
        budgeted.append(doc)
        spent += len(content)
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
