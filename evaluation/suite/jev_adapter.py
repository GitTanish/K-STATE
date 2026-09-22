"""Jev adapter — call TypeSafe Jev via a System One evaluation endpoint.

Default endpoint: TypeSafe direct (key held in .env)
    POST https://api.typesafe.ai/v1/systemone
    model = jev-latest               (resolves to current Jev release)

Alternative endpoints:
    - OpenRouter decisions https://openrouter.ai/api/alpha/decisions
      model = typesafe/jev-1.13         (billed at $0.042/1M input)
    - Vercel AI Gateway     https://ai-gateway.vercel.sh/typesafe/v1/systemone
      model = typesafe-ai/jev            (free tier; needs card on file)
    - Opper gateway         https://api.opper.ai/v3/compat/v1/systemone
      model = typesafe/jev-1.13.0         (premium; needs card on file)

All preserve TypeSafe's native request/response shapes: `state` +
`questions` (type noul | choice | score) -> `answers` (typed responses,
probabilities/confidence where applicable) + `usage`. When the provider does
not report spend (TypeSafe direct), cost is estimated at list price.

Retries only on documented transient failures (429, 502, 503, 504, 529).
Everything else is recorded as a failure — never silently turned into a
verdict.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx

# ---------------------------------------------------------------------------
# Bootstrap: ensure .env is loaded for the API key
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if not any(k in os.environ for k in (
    "TYPESAFE_API_KEY", "OPENROUTER_API_KEY", "AI_GATEWAY_API_KEY",
    "VERCEL_API_KEY", "OPPER_API_KEY"
)):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SYSTEMONE_URL = os.getenv(
    "JEV_SYSTEMONE_URL",
    "https://api.typesafe.ai/v1/systemone",
)
DEFAULT_MODEL = os.getenv("JEV_MODEL", "jev-latest")
TRANSIENT_STATUSES = {429, 502, 503, 504, 529}
MAX_RETRIES = 3

# List-price input rate (per 1M input tokens); Jev output tokens are 0.
# Used only when the provider does not report `usage.cost`.
INPUT_RATE_PER_1M = float(os.getenv("JEV_INPUT_RATE_PER_1M", "0.04"))


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class JevMeta:
    """Billing and telemetry for one System One call."""
    response_id: str = ""
    generation_id: str = ""
    trace_id: str = ""
    cost_usd: Optional[float] = None
    cost_estimated: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1
    raw_status: int = 200
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    base_url: str = SYSTEMONE_URL
    model: str = DEFAULT_MODEL

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class JevResult:
    """Wrap one System One call outcome with structured failure records."""
    response_json: Optional[Dict[str, Any]]
    meta: JevMeta
    parsing_failure: Optional[str] = None
    api_failure: Optional[str] = None

    @property
    def ok(self) -> bool:
        return (self.response_json is not None
                and self.parsing_failure is None
                and self.api_failure is None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response": self.response_json,
            "meta": self.meta.to_dict(),
            "parsing_failure": self.parsing_failure,
            "api_failure": self.api_failure,
        }


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
def resolve_api_key() -> str:
    """Order of preference: TYPESAFE_API_KEY, OPENROUTER_API_KEY,
    AI_GATEWAY_API_KEY, VERCEL_API_KEY, OPPER_API_KEY."""
    for var in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY",
                "AI_GATEWAY_API_KEY", "VERCEL_API_KEY", "OPPER_API_KEY"):
        val = (os.getenv(var) or "").strip()
        if val:
            return val
    raise RuntimeError(
        "No Jev gateway key found. Set one of TYPESAFE_API_KEY, "
        "OPENROUTER_API_KEY, AI_GATEWAY_API_KEY, VERCEL_API_KEY, or "
        "OPPER_API_KEY in .env / shell."
    )


class JevClient:
    """Synchronous System One client. One instance per process so the httpx
    connection pool is reused across benchmark calls."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = MAX_RETRIES,
        timeout_s: float = 60.0,
    ):
        self.model = model or DEFAULT_MODEL
        self.base_url = base_url or SYSTEMONE_URL
        self.max_retries = max_retries
        self._http = httpx.Client(
            headers={
                "Authorization": f"Bearer {resolve_api_key() if api_key is None else api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout_s),
        )

    def _make_meta(self) -> JevMeta:
        return JevMeta(base_url=self.base_url, model=self.model)

    # ---- core call -------------------------------------------------------

    def call(
        self,
        state: str,
        questions: Dict[str, Any],
    ) -> JevResult:
        body: Dict[str, Any] = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        meta = self._make_meta()
        t0 = time.perf_counter()

        for attempt in range(self.max_retries):
            meta.attempts = attempt + 1
            resp = self._http.post(self.base_url, content=json.dumps(body))
            status = resp.status_code
            meta.raw_status = status

            # --- transient: back off and retry ---
            if status in TRANSIENT_STATUSES:
                time.sleep(min(2 ** attempt, 8))
                continue

            # --- non-200: parse error shape and stop ---
            if status != 200:
                meta.latency_s = time.perf_counter() - t0
                try:
                    err = resp.json()
                    meta.error_code = err.get("error_type") or err.get("message")
                    meta.error_message = (
                        err.get("message", str(status))
                    )
                except Exception:
                    meta.error_code = str(status)
                    meta.error_message = resp.text[:300]
                return JevResult(
                    response_json=None, meta=meta,
                    api_failure=f"HTTP {status}: {meta.error_code} — {meta.error_message}",
                )

            # --- 200: parse body ---
            try:
                data: Dict[str, Any] = resp.json()
            except Exception as exc:
                meta.latency_s = time.perf_counter() - t0
                return JevResult(
                    response_json=None, meta=meta,
                    parsing_failure=f"JSON decode failed: {exc}",
                )

            # --- telemetry ---
            hdrs = resp.headers
            cost_str = (
                hdrs.get("x-opper-cost")
                or hdrs.get("x-generation-cost")
            )
            # Prefer the provider-reported spend in the response body
            # (OpenRouter: usage.cost). Fall back to headers, then estimate.
            usage = data.get("usage", {})
            reported_cost = usage.get("cost")
            if isinstance(reported_cost, (int, float)):
                meta.cost_usd = float(reported_cost)
            elif cost_str:
                try:
                    meta.cost_usd = float(cost_str)
                except ValueError:
                    pass
            else:
                meta.cost_estimated = True
            meta.generation_id = hdrs.get("x-generation-id", "")
            meta.trace_id = hdrs.get("x-opper-trace-id", "")
            meta.input_tokens = int(usage.get("input_tokens", 0))
            meta.output_tokens = int(usage.get("output_tokens", 0))
            if meta.cost_usd is None and meta.input_tokens:
                meta.cost_usd = meta.input_tokens * INPUT_RATE_PER_1M / 1_000_000
            meta.response_id = data.get("id", "")
            meta.latency_s = time.perf_counter() - t0
            return JevResult(response_json=data, meta=meta)

        # exhausted retries
        meta.latency_s = time.perf_counter() - t0
        meta.attempts = self.max_retries
        return JevResult(
            response_json=None, meta=meta,
            api_failure=(
                f"Exhausted {self.max_retries} retries on transient HTTP "
                f"{meta.raw_status}"
            ),
        )

    def close(self) -> None:
        self._http.close()


# ---------------------------------------------------------------------------
# Formatting helpers — identical layout to claim_evaluator.py
# ---------------------------------------------------------------------------

def format_state(
    question: str,
    claims: Sequence[str],
    chunks: Sequence[str],
) -> str:
    """System One `state`: question + claims + evidence chunks, laid out the
    same way the claim-level evaluator presents them."""
    parts: List[str] = [f"Question: {question}\n"]
    parts.append("Claims (required facts):")
    parts.extend(f"c{i}: {t}" for i, t in enumerate(claims))
    parts.append("")
    parts.append("Retrieved evidence chunks:")
    for i, c in enumerate(chunks):
        parts.append(f"--- CHUNK INDEX {i} ---\n{c}")
    return "\n".join(parts)


def format_state_holistic(
    question: str,
    required_facts: Sequence[str],
    chunks: Sequence[str],
) -> str:
    """State for the holistic rubric (Experiment A)."""
    parts: List[str] = [f"Question: {question}\n"]
    if required_facts:
        parts.append("Required facts:")
        for i, f in enumerate(required_facts):
            parts.append(f"  f{i}: {f}")
    parts.append("")
    parts.append("Retrieved evidence chunks:")
    if not chunks:
        parts.append("[NO EVIDENCE]")
    for i, c in enumerate(chunks):
        parts.append(f"--- CHUNK INDEX {i} ---\n{c}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Question builders (Experiment A holistic + Experiment B claim-level)
# ---------------------------------------------------------------------------

VERDICT_CRITERIA = {
    "CORRECT": (
        "The retrieved evidence adequately supports all required facts and "
        "contains no material contradiction."
    ),
    "AMBIGUOUS": (
        "The evidence is partially sufficient, unclear, incomplete, or not "
        "decisive."
    ),
    "INCORRECT": (
        "The evidence contradicts the expected answer or supports a "
        "materially incorrect conclusion."
    ),
    "UNSUPPORTED": (
        "The evidence does not establish the required facts."
    ),
}


def build_holistic_question() -> Dict[str, Any]:
    return {
        "verdict": {
            "type": "choice",
            "instructions": (
                "Evaluate whether the supplied evidence chunks, taken together, "
                "adequately support the required facts for the given question. "
                "Return exactly one of the four verdicts."
            ),
            "criteria": VERDICT_CRITERIA,
        },
    }


def build_claim_questions(
    claims: Sequence[str],
    chunks: Sequence[str],
) -> Dict[str, Any]:
    """Build the full `questions` map for one claim-level request: per claim
    4 typed questions + per (claim, chunk) support noul. One System One call
    per benchmark case."""
    questions: Dict[str, Any] = {}
    n_chunks = len(chunks)
    for ci, claim in enumerate(claims):
        p = f"c{ci}"
        questions[f"{p}_supported"] = {
            "type": "noul",
            "instructions": (
                "Does ANY of the supplied evidence chunks directly establish "
                f"the claim: {claim}"
            ),
        }
        questions[f"{p}_contradicted"] = {
            "type": "noul",
            "instructions": (
                "Does any evidence chunk contradict the following claim "
                f"(state the opposite or deny it): {claim}"
            ),
        }
        questions[f"{p}_sufficient"] = {
            "type": "noul",
            "instructions": (
                "Is the supplied evidence sufficient to FULLY establish the "
                f"following claim without any outside knowledge: {claim}"
            ),
        }
        questions[f"{p}_support_type"] = {
            "type": "choice",
            "instructions": (
                "Which type of support does the evidence provide for the "
                f"claim: {claim}"
            ),
            "criteria": {
                "DIRECT": (
                    "Evidence explicitly states or clearly implies the claim."
                ),
                "PARTIAL": (
                    "Evidence is about the same topic but does not directly "
                    "state the claim."
                ),
                "NONE": "Evidence is unrelated or absent.",
            },
        }
        for xi in range(n_chunks):
            questions[f"chunk{xi}_c{ci}"] = {
                "type": "noul",
                "instructions": (
                    f"Does evidence chunk index {xi} support the claim: {claim}"
                ),
            }
    return questions


# ---------------------------------------------------------------------------
# Interpretation helpers
# ---------------------------------------------------------------------------

def extract_holistic_verdict(result: JevResult) -> Optional[Dict[str, Any]]:
    """Return (verdict, probabilities, confidence) from a holistic result,
    or None on any failure."""
    if not result.ok or not result.response_json:
        return None
    ans = result.response_json.get("answers", {}).get("verdict", {})
    choice = str(ans.get("choice", "")).upper()
    if choice not in VERDICT_CRITERIA:
        return None
    return {
        "verdict": choice,
        "probabilities": ans.get("probabilities", {}),
        "confidence": ans.get("confidence"),
    }


def derive_claim_status(
    answer_map: Dict[str, Any],
    prefix: str,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Turn the per-claim typed answers into the claim-level status used by
    aggregation, mirroring claim_evaluator.SUPPORT_WEIGHT semantics:
    SUPPORTED / PARTIAL / MISSING / CONTRADICTED.

    Uses the documented yes/no threshold of 0.5 on the returned
    probabilities (exploratory; recorded in every result)."""
    supported = _noul(answer_map, f"{prefix}_supported")
    contradicted = _noul(answer_map, f"{prefix}_contradicted")
    sufficient = _noul(answer_map, f"{prefix}_sufficient")
    support_type = str(
        (answer_map.get(f"{prefix}_support_type") or {}).get("choice", "")
    ).upper()
    support_probs = (answer_map.get(f"{prefix}_support_type") or {}).get(
        "probabilities", {}
    )
    confidence = (answer_map.get(f"{prefix}_support_type") or {}).get("confidence")

    status = "MISSING"
    reason_parts: List[str] = []
    if contradicted is not None and contradicted >= threshold:
        status = "CONTRADICTED"
        reason_parts.append(f"contradicted noul={contradicted:.2f}")
    elif sufficient is not None and sufficient >= threshold:
        if support_type == "DIRECT":
            status = "SUPPORTED"
        elif support_type in ("PARTIAL", "INDIRECT"):
            status = "PARTIAL"
        else:
            status = "PARTIAL"
        reason_parts.append(f"sufficient noul={sufficient:.2f}")
    elif supported is not None and supported >= threshold:
        status = "PARTIAL"
        reason_parts.append(
            f"partial support (supported noul={supported:.2f} but not sufficient)"
        )
    else:
        reason_parts.append(
            f"unsupported (supported noul={_fmt(supported)}, "
            f"sufficient noul={_fmt(sufficient)})"
        )

    return {
        "status": status,
        "supported_noul": supported,
        "contradicted_noul": contradicted,
        "sufficient_noul": sufficient,
        "support_type": support_type,
        "support_probabilities": support_probs,
        "confidence": confidence,
        "chunk_support": {
            k.rpartition("_")[0]: v
            for k, v in answer_map.items()
            if k.startswith("chunk") and isinstance(v, dict) and "noul" in v
        },
        "reason": "; ".join(reason_parts),
    }


def _noul(answer_map: Dict[str, Any], key: str) -> Optional[float]:
    v = answer_map.get(key)
    if isinstance(v, dict):
        return v.get("noul")
    return v if isinstance(v, (int, float)) else None


def _fmt(x: Optional[float]) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) else "?"


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Jev adapter smoke test (Vercel AI Gateway default)")
    client = JevClient()
    try:
        test_state = (
            "Question: What does the no-free-lunch theorem state?\n"
            "Retrieved evidence chunks:\n"
            "--- CHUNK INDEX 0 ---\n"
            "Averaged over all possible data generating distributions, every "
            "classification algorithm has the same error rate."
        )
        r1 = client.call(state=test_state, questions=build_holistic_question())
        print(f"  holistic ok={r1.ok} status={r1.meta.raw_status} "
              f"latency={r1.meta.latency_s:.2f}s "
              f"in={r1.meta.input_tokens} cost={r1.meta.cost_usd}")
        if r1.ok:
            print(f"  verdict={extract_holistic_verdict(r1)}")
            print(f"  answers={r1.response_json.get('answers')}")
        else:
            print(f"  failure: {r1.api_failure or r1.parsing_failure}")

        r2 = client.call(
            state=test_state,
            questions=build_claim_questions(
                ["Averaged over all possible data generating distributions, "
                 "every classification algorithm has the same error rate."],
                ["Averaged over all possible data generating distributions, "
                 "every classification algorithm has the same error rate."],
            ),
        )
        print(f"  claim    ok={r2.ok} status={r2.meta.raw_status} "
              f"latency={r2.meta.latency_s:.2f}s "
              f"in={r2.meta.input_tokens} cost={r2.meta.cost_usd}")
        if r2.ok:
            print(f"  status={derive_claim_status(r2.response_json.get('answers', {}), 'c0')}")
        else:
            print(f"  failure: {r2.api_failure or r2.parsing_failure}")
    finally:
        client.close()