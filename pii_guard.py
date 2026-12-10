"""Outbound PII sanitization for K-STATE.

Redacts secrets, email addresses and phone numbers before any external call
(LLM providers, DuckDuckGo). Deliberately does **not** redact person names:
textbook authors (Bishop, Goodfellow, Geron) are legitimate and often essential
query terms, and a capitalised-pair pattern false-positives on them - measured
against the benign set in `pii_dataflow_audit_2026-10-07.json`.

Placeholders preserve structure so a question stays answerable after
sanitization ("my email is [EMAIL_1]" still parses).

`findings` deliberately carries the placeholder, kind and length - never the
matched value - so a rotation warning can be logged without echoing the secret
back into the log.

Run the regression set: .venv/Scripts/python.exe evaluation/suite/test_pii_guard.py
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# --- Known credential prefixes (provider-specific formats) ---------------
_SECRET_PREFIXES = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{16,}"          # OpenAI / Anthropic-style
    r"|sk_(?:live|test)_[A-Za-z0-9]{16,}"   # Stripe
    r"|pk_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|ghp_[A-Za-z0-9]{20,}"               # GitHub PAT
    r"|gho_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"                   # AWS access key id
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}"      # Slack
    r"|AIza[0-9A-Za-z_\-]{30,}"            # Google API key
    r"|nvapi-[A-Za-z0-9_\-]{20,}"          # NVIDIA build
    r"|tvly-[A-Za-z0-9_\-]{20,}"           # Tavily
    r"|gsk_[A-Za-z0-9]{20,}"               # Groq
    r"|glpat-[A-Za-z0-9_\-]{20,}"          # GitLab
    r"|hf_[A-Za-z0-9]{20,})"               # Hugging Face
)

# --- Generic high-entropy token ------------------------------------------
# A long token with digits AND letters AND mixed case is unlikely to be prose.
# Kept conservative: prose false-positives here would damage legitimate queries.
# Tokens embedded in URL paths are exempt: the live 2026-10-16 run redacted a
# researchgate publication slug ("387938723_Lecture_Notes_on_Neural_Network")
# out of an outbound prompt - benign, and exactly the prose case this pattern
# is meant to avoid. Provider-prefixed keys inside URLs are still caught by
# _SECRET_PREFIXES above.
_HIGH_ENTROPY = re.compile(r"(?<![/.])\b(?=[A-Za-z0-9_\-]*[a-z])(?=[A-Za-z0-9_\-]*[A-Z])(?=[A-Za-z0-9_\-]*\d)"
                           r"[A-Za-z0-9_\-]{28,}\b")

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b")
# Phone: requires a digit, separators, and enough digits to be a phone number
# rather than an equation or a page range. Anchored so "pp.444-448" and
# "N=1,...,N" do not match.
_PHONE = re.compile(r"(?<![\d.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)(?!\.\d)")


def _kind_of(match: str) -> str:
    if _SECRET_PREFIXES.fullmatch(match) or _SECRET_PREFIXES.match(match):
        return "secret"
    if _HIGH_ENTROPY.fullmatch(match):
        return "secret"
    if _EMAIL.fullmatch(match):
        return "email"
    return "phone"


def sanitize_for_outbound(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Redact secrets, emails and phone numbers from outbound text.

    Returns the sanitized text and a findings list. Findings carry the
    placeholder, kind and length - never the matched value - so a caller can warn
    about a leaked credential without echoing it.

    Person names are intentionally left untouched.
    """
    if not text:
        return text, []

    findings: List[Dict[str, str]] = []
    counters = {"secret": 0, "email": 0, "phone": 0}
    out = text

    # Secrets first, so a key that also looks like a high-entropy token is
    # classified as a secret rather than double-counted.
    for pattern in (_SECRET_PREFIXES, _HIGH_ENTROPY, _EMAIL, _PHONE):
        def _sub(match: "re.Match[str]") -> str:
            value = match.group(0)
            kind = "secret" if pattern is not _EMAIL and pattern is not _PHONE else (
                "email" if pattern is _EMAIL else "phone")
            if pattern is _HIGH_ENTROPY and _SECRET_PREFIXES.fullmatch(value):
                kind = "secret"
            counters[kind] += 1
            placeholder = f"[{kind.upper()}_{counters[kind]}]"
            findings.append({"kind": kind, "placeholder": placeholder, "length": str(len(value))})
            return placeholder

        out = pattern.sub(_sub, out)

    return out, findings


def rotation_warning(findings: List[Dict[str, str]]) -> "str | None":
    """A user-facing warning when a credential may have been transmitted.

    Never includes the secret itself or its placeholder length beyond a coarse
    hint, so the warning is safe to log.
    """
    secrets = [f for f in findings if f["kind"] == "secret"]
    if not secrets:
        return None
    return (
        f"Detected {len(secrets)} credential-like value(s) in your question. "
        "They were redacted before being sent anywhere, but if a real key was "
        "pasted here, treat it as compromised and rotate it."
    )
