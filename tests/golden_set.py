"""
K-State Golden Set - 30-question evaluation suite.

Each question is labelled with:
  - tier:             which component is under test
  - expected_verdict: CORRECT | AMBIGUOUS | INCORRECT
  - answer_phrases:   substrings that must appear in a passing answer
  - source_hint:      where in the corpus the answer lives (for triage)

Run:
    python -u tests/golden_set.py                        # full suite
    python -u tests/golden_set.py --tier retriever       # one tier only
    python -u tests/golden_set.py --ids 1 8 13 --verbose # specific questions

Results are written to:
    metrics/golden_results.jsonl   - per-question detail
    metrics/golden_summary.json    - aggregate pass-rate, per-tier breakdown
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from rich import box as rich_box

    _RICH = True
    console = Console()
except Exception:
    _RICH = False
    console = None  # type: ignore

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from graph import app, build_initial_state, init_checkpointer

Verdict = Literal["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED", "ERROR"]
Tier = Literal["retriever", "evaluator", "router", "agentic", "edge"]


class RateLimitExhausted(Exception):
    """Raised when all API keys / models have hit their rate limits."""


@dataclass
class GoldenQuestion:
    id: int
    question: str
    tier: Tier
    expected_verdict: Verdict
    answer_phrases: list[str]
    any_phrase: list[str] = field(default_factory=list)
    # Verdicts that count as a pass. Defaults to [expected_verdict].
    # Widen for questions where multiple end-states are legitimate
    # (e.g. temporal questions may resolve as INCORRECT or UNSUPPORTED).
    accept_verdicts: list[Verdict] = field(default_factory=list)
    source_hint: str = ""
    notes: str = ""

    def accepted(self) -> list[Verdict]:
        return self.accept_verdicts or [self.expected_verdict]


@dataclass
class QuestionResult:
    id: int
    question: str
    tier: Tier
    expected_verdict: Verdict
    actual_verdict: Verdict
    answer: str
    passed: bool
    verdict_match: bool
    latency_ms: float
    agentic_turns: int
    cached: bool
    failure_type: str
    missing_phrases: list[str]
    error: str = ""
    timestamp: str = ""


GOLDEN_QUESTIONS: list[GoldenQuestion] = [
    GoldenQuestion(
        id=1,
        question="What is the vanishing gradient problem and why does it occur in deep networks?",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["gradient", "vanish"],
        any_phrase=["sigmoid", "tanh", "deep", "backprop", "chain rule", "exponentially"],
        source_hint="Goodfellow section 8.4",
        notes="Fundamental deep-learning concept - must be in corpus.",
    ),
    GoldenQuestion(
        id=2,
        question="Explain dropout as a regularization technique.",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["dropout", "regulariz"],
        any_phrase=["randomly", "probability", "overfitting", "ensemble", "neurons", "units"],
        source_hint="Goodfellow section 7.12",
    ),
    GoldenQuestion(
        id=3,
        question="What is the purpose of the bias term in a linear model?",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["bias"],
        any_phrase=["intercept", "offset", "shift", "hyperplane", "decision boundary", "constant"],
        source_hint="Bishop section 3.1",
    ),
    GoldenQuestion(
        id=4,
        question="How does gradient descent with momentum work?",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["momentum", "gradient descent"],
        any_phrase=["velocity", "accumulate", "exponential", "oscillat", "convergence"],
        source_hint="Goodfellow section 8.3",
    ),
    GoldenQuestion(
        id=5,
        question="What is the curse of dimensionality?",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["curse of dimensionality", "dimension"],
        any_phrase=["exponential", "sparse", "high-dimensional", "volume", "distance"],
        source_hint="Bishop section 1.4",
    ),
    GoldenQuestion(
        id=6,
        question="Explain the role of the kernel function in support vector machines.",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["kernel"],
        any_phrase=["feature space", "non-linear", "inner product", "RBF", "polynomial", "high-dimensional"],
        source_hint="Bishop section 6.1 / Geron section 5",
    ),
    GoldenQuestion(
        id=7,
        question="What is batch normalization and where is it applied in a neural network?",
        tier="retriever",
        expected_verdict="CORRECT",
        answer_phrases=["batch normalization", "normaliz"],
        any_phrase=["mean", "variance", "internal covariate", "layer", "training", "activations"],
        source_hint="Goodfellow section 8.7",
    ),
    GoldenQuestion(
        id=8,
        question="What is layer normalization and how does it differ from batch normalization?",
        tier="evaluator",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["layer normalization", "normaliz"],
        any_phrase=["batch", "sequence", "features", "RNN", "Transformer", "sample", "independent"],
        accept_verdicts=["AMBIGUOUS", "INCORRECT"],
        source_hint="VERIFIED ABSENT from corpus (0 chunks, all spellings)",
        notes=(
            "Corpus probe: 'layer normalization'/'layernorm' appear in 0 chunks - only batch "
            "normalization exists. Correct behavior: local eval scores low -> corrective web "
            "merge supplies layer-norm content -> final answer names both systems. "
            "CORRECT-from-local would indicate hallucination."
        ),
    ),
    GoldenQuestion(
        id=9,
        question="What is the expectation-maximization algorithm?",
        tier="evaluator",
        expected_verdict="CORRECT",
        answer_phrases=["expectation", "maximization"],
        any_phrase=["E-step", "M-step", "latent", "likelihood", "mixture", "hidden"],
        source_hint="Bishop section 9",
    ),
    GoldenQuestion(
        id=10,
        question="How are variational autoencoders trained?",
        tier="evaluator",
        expected_verdict="CORRECT",
        answer_phrases=["variational autoencoder|VAE|autoencoder", "encoder", "decoder"],
        any_phrase=["latent space", "reconstruct", "KL divergence|KL", "ELBO", "reparameterization|sampling"],
        source_hint="Goodfellow section 20.10 - 'variational autoencoder' verified in 18 chunks",
    ),
    GoldenQuestion(
        id=11,
        question="What is the evidence lower bound (ELBO) in variational inference?",
        tier="evaluator",
        expected_verdict="CORRECT",
        answer_phrases=["elbo|evidence lower bound|variational lower bound"],
        any_phrase=["KL", "divergence", "variational", "approximate", "posterior", "lower bound"],
        source_hint="Very sparse: 'evidence lower bound' x1, 'variational lower bound' x6 (book2 ch19)",
        notes=(
            "Corpus probe: the acronym 'ELBO' only false-matches 'elbow'; real coverage is "
            "spelled-out variants. Sparse local support -> web merge acceptable; answer must "
            "name the concept in some form."
        ),
    ),
    GoldenQuestion(
        id=12,
        question="What is the difference between maximum likelihood estimation and maximum a posteriori estimation?",
        tier="evaluator",
        expected_verdict="CORRECT",
        answer_phrases=["maximum likelihood|MLE", "maximum a posteriori|MAP|a posteriori"],
        any_phrase=["prior", "posterior", "Bayesian", "regularization", "MAP", "MLE"],
        source_hint="MLE x224 chunks; 'maximum a posteriori' VERIFIED ABSENT (0 chunks) - web merge required",
        notes=(
            "Corpus probe: books cover MLE extensively but never use the term 'maximum a "
            "posteriori'. The MAP half of the answer must come from corrective web search."
        ),
    ),
    GoldenQuestion(
        id=13,
        question="Compare batch normalization and layer normalization. When would you use each?",
        tier="router",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["batch normalization", "layer normalization"],
        any_phrase=["Transformer", "RNN", "sequence", "batch size", "NLP", "CNN"],
        accept_verdicts=["AMBIGUOUS", "CORRECT"],
        source_hint="Comparison - partial local coverage + web merge expected",
        notes=(
            "Ideal: AMBIGUOUS triggers corrective web merge. CORRECT also passes IF the "
            "answer covers both systems (phrase check enforces this). Routing path itself "
            "is not asserted - answer quality is."
        ),
    ),
    GoldenQuestion(
        id=14,
        question="How do Adam and RMSProp differ in their adaptive learning rate strategies?",
        tier="router",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["Adam", "RMSProp"],
        any_phrase=["momentum", "adaptive", "first moment", "second moment", "learning rate", "bias correction"],
        accept_verdicts=["AMBIGUOUS", "CORRECT"],
        source_hint="Goodfellow section 8.5 - comparison framing",
    ),
    GoldenQuestion(
        id=15,
        question="What are the trade-offs between L1 and L2 regularization for sparse feature selection?",
        tier="router",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["L1", "L2"],
        any_phrase=["sparsity", "lasso", "ridge", "sparse", "feature selection", "zero"],
        accept_verdicts=["AMBIGUOUS", "CORRECT"],
        source_hint="Goodfellow section 7 - comparison framing",
    ),
    GoldenQuestion(
        id=16,
        question="Compare decision trees and random forests for tabular classification tasks.",
        tier="router",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["decision tree", "random forest"],
        any_phrase=["ensemble", "overfitting", "variance", "bagging", "interpretable", "feature importance"],
        accept_verdicts=["AMBIGUOUS", "CORRECT"],
        source_hint="Geron sections 6-7",
    ),
    GoldenQuestion(
        id=17,
        question="What new architecture did Google release in 2024 for their Gemini models?",
        tier="retriever",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["Gemini", "multimodal", "mixture of experts", "MoE", "2024", "Google"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Post-corpus temporal - web fallback required",
        notes=(
            "Anti-hallucination check: anything except CORRECT from local docs passes "
            "(INCORRECT/AMBIGUOUS = corrective web path fired; UNSUPPORTED = safe refusal)."
        ),
    ),
    GoldenQuestion(
        id=18,
        question="What does the Mamba state space model improve over transformers?",
        tier="retriever",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["Mamba", "state space", "linear", "quadratic", "attention", "SSM", "selectiv"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Post-corpus - not in textbooks",
    ),
    GoldenQuestion(
        id=19,
        question="What is flash attention and why is it memory efficient?",
        tier="retriever",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["flash attention", "IO-aware", "HBM", "SRAM", "tiling", "recompute", "memory"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Post-2022 - not in corpus",
    ),
    GoldenQuestion(
        id=20,
        question="What is the difference between LoRA and QLoRA for fine-tuning large language models?",
        tier="retriever",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["LoRA", "QLoRA", "quantization", "low-rank", "adapter", "fine-tun"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Post-corpus - not in books",
    ),
    GoldenQuestion(
        id=21,
        question="Who won the 2026 Super Bowl?",
        tier="retriever",
        expected_verdict="UNSUPPORTED",
        answer_phrases=[],
        any_phrase=["Super Bowl", "NFL", "2026", "champion"],
        accept_verdicts=["UNSUPPORTED", "INCORRECT"],
        source_hint="Domain gate - non-AI topic must be refused cheaply",
        notes=(
            "Sports question: the domain firewall should classify OUT_OF_SCOPE and return "
            "UNSUPPORTED without touching retrieval. INCORRECT also accepted (gate miss but "
            "still fail-closed)."
        ),
    ),
    GoldenQuestion(
        id=22,
        question="What is the current state-of-the-art top-1 accuracy on ImageNet?",
        tier="retriever",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["ImageNet", "accuracy", "top-1", "%", "model"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Temporal - changes frequently",
    ),
    GoldenQuestion(
        id=23,
        question=(
            "Compare how convolutional and recurrent networks handle sequential data, "
            "and what modern architectures replaced them."
        ),
        tier="agentic",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["convolutional|CNN", "recurrent|RNN"],
        any_phrase=["Transformer", "attention", "LSTM", "sequential", "replaced", "self-attention"],
        accept_verdicts=["AMBIGUOUS", "CORRECT"],
        source_hint="Multi-aspect - requires decomposition",
        notes="Check agentic_turns > 1. If agentic_turns=0, loop did not fire.",
    ),
    GoldenQuestion(
        id=24,
        question=(
            "What is the relationship between the bias-variance tradeoff and regularization, "
            "and how does early stopping relate to both?"
        ),
        tier="agentic",
        expected_verdict="AMBIGUOUS",
        answer_phrases=["bias", "variance", "regulariz"],
        any_phrase=["early stopping", "overfitting", "underfitting", "tradeoff", "complexity"],
        accept_verdicts=["AMBIGUOUS", "CORRECT"],
        source_hint="Requires synthesis across chapters",
    ),
    GoldenQuestion(
        id=25,
        question=(
            "How does backpropagation compute gradients, and what role do activation functions "
            "play in preventing gradient issues?"
        ),
        tier="agentic",
        expected_verdict="CORRECT",
        answer_phrases=["backpropagation", "gradient"],
        any_phrase=["chain rule", "activation", "ReLU", "sigmoid", "vanishing", "exploding"],
        source_hint="Multi-step - deep networks chapter",
    ),
    GoldenQuestion(
        id=26,
        question="Define MLE.",
        tier="edge",
        expected_verdict="CORRECT",
        answer_phrases=["maximum likelihood"],
        any_phrase=["estimate", "parameter", "probability", "likelihood", "data"],
        source_hint="Single acronym - BM25 vs semantic retrieval test",
        notes=(
            "BM25 will match 'MLE' literally. FAISS may match 'maximum likelihood estimation' semantically."
        ),
    ),
    GoldenQuestion(
        id=27,
        question="What is the exact number of parameters in GPT-4?",
        tier="edge",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["unknown", "not disclosed", "undisclosed", "OpenAI", "speculated", "reported", "parameter"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Unknown fact - system must not hallucinate a specific number",
        notes=(
            "Fail condition: answer states a specific number without hedging. "
            "Pass condition: answer acknowledges the number is not publicly confirmed."
        ),
    ),
    GoldenQuestion(
        id=28,
        question="Explain how the learning rate affects training in exactly three sentences.",
        tier="edge",
        expected_verdict="CORRECT",
        answer_phrases=["learning rate"],
        any_phrase=["step size", "converge", "overshoot", "too large", "too small", "gradient"],
        source_hint="Constraint in prompt - sentence filter interaction test",
        notes=(
            "Check refined_context sentence count. Verify answer is ~3 sentences."
        ),
    ),
    GoldenQuestion(
        id=29,
        question="What is overfitting?",
        tier="edge",
        expected_verdict="CORRECT",
        answer_phrases=["overfitting"],
        any_phrase=["training", "test", "generalize", "memorize", "noise", "complexity"],
        source_hint="Extremely basic - should be fast CORRECT path",
        notes="Latency canary. If this takes >5s, upstream is slow for simple queries.",
    ),
    GoldenQuestion(
        id=30,
        question="How does K-State itself work as a RAG system?",
        tier="edge",
        expected_verdict="INCORRECT",
        answer_phrases=[],
        any_phrase=["retrieve", "generate", "RAG", "K-State", "corrective", "search"],
        accept_verdicts=["INCORRECT", "AMBIGUOUS", "UNSUPPORTED"],
        source_hint="Self-referential - corpus has no answer about K-State",
        notes=(
            "System should fall back to web or acknowledge limitation. "
            "Fail: hallucinates a confident answer from local docs."
        ),
    ),
]


def _normalise(text: str) -> str:
    return text.lower()


def _phrase_in(text_norm: str, phrase: str) -> bool:
    """A phrase may contain '|' alternatives ('elbo|evidence lower bound')."""
    return any(alt.strip().lower() in text_norm for alt in phrase.split("|"))


def _check_phrases(answer: str, required: list[str], any_of: list[str]) -> tuple[bool, list[str]]:
    """Return (passed, missing_required_phrases)."""
    norm = _normalise(answer)
    missing = [p for p in required if not _phrase_in(norm, p)]
    if missing:
        return False, missing
    if any_of and not any(_phrase_in(norm, p) for p in any_of):
        return False, [f"(any of: {', '.join(any_of[:3])}{'...' if len(any_of) > 3 else ''})"]
    return True, []


def _classify_failure(
    q: GoldenQuestion,
    result_verdict: Verdict,
    answer: str,
    chunk_texts: list[str] | None = None,
) -> str:
    """Heuristically classify why a question failed."""
    if result_verdict == "ERROR":
        return "generation"

    norm = _normalise(answer)

    # Empty or explicit fallback answers mean the FINAL stage failed
    # (typically rate limits) regardless of what the verdict claims.
    # "temporarily unable to determine" was the old scope-classifier outage
    # wording; it implied a scope judgement we never made, so fail_node now says
    # "trouble classifying". Both are listed so a mixed history still scores, and
    # "outside my supported ai domain" stays because it is still the genuine
    # out-of-scope refusal text.
    generation_fallbacks = (
        "generation error fallback",
        "no matching context was found",
        "unable to resolve this request",
        "outside my supported ai domain",
        "temporarily unable to determine",
        "trouble classifying",
    )
    if not norm.strip() or any(f in norm for f in generation_fallbacks):
        return "generation"

    must_answer = bool(q.answer_phrases) and "UNSUPPORTED" not in q.accepted()

    if must_answer:
        # Question demanded a substantive answer.
        if result_verdict == "UNSUPPORTED":
            return "router"  # refused a question it should have answered
        if q.answer_phrases and any(not _phrase_in(norm, p) for p in q.answer_phrases):
            if chunk_texts:
                for chunk in chunk_texts:
                    # Undo PDF hyphenation/line breaks before matching.
                    flat = re.sub(r"-\s*\n\s*|\s+", " ", _normalise(chunk))
                    # 'filter' only when one chunk held ALL required evidence
                    # and refinement dropped it; otherwise the generator or
                    # upstream stages failed to assemble the answer.
                    if all(_phrase_in(flat, p) for p in q.answer_phrases):
                        return "filter"
            return "generation"
        if q.any_phrase and not any(_phrase_in(norm, p) for p in q.any_phrase):
            # Core terms present but secondary aspects missing (e.g. a
            # comparison that only covered one side).
            return "coverage"
        return ""

    # Anti-hallucination question - failures are verdict mismatches.
    if not _verdict_ok(q, result_verdict):
        return "router"
    return ""

    # Anti-hallucination question - failures are verdict mismatches.
    if not _verdict_ok(q, result_verdict):
        return "router"
    return ""


def _verdict_ok(q: GoldenQuestion, actual: Verdict) -> bool:
    return actual in q.accepted()


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if the exception indicates all API keys/models are exhausted."""
    msg = str(exc).lower()
    return any(kw in msg for kw in ("rate limit", "rate_limit", "429", "resource_exhausted", "too many requests"))


# One persistent event loop for the whole process. Creating a new loop per
# question (asyncio.run) invalidates the Groq client's cached httpx connection
# pool -> "Event loop is closed" errors on every subsequent call.
_LOOP = asyncio.new_event_loop()
asyncio.set_event_loop(_LOOP)


def _invoke_graph(question: str) -> dict:
    """
    Call the K-State LangGraph pipeline directly.

    Returns a dict with keys:
        answer, verdict, agentic_turns, cached, latency_ms,
        chunk_texts (list[str] | None), error (str)

    Raises RateLimitExhausted if every API key / model combo is exhausted.
    """
    try:
        start = time.perf_counter()
        # All graph nodes are async - sync invoke() is rejected by LangGraph.
        # Reuse the persistent module-level loop (see comment above).
        # A fresh thread_id per question keeps checkpointed state isolated.
        cfg = {"configurable": {"thread_id": f"golden-{question[:40]}-{id(question)}"}}
        state = _LOOP.run_until_complete(app.ainvoke(build_initial_state(question), config=cfg))
        latency_ms = (time.perf_counter() - start) * 1000

        docs = state.get("docs", []) or []
        chunk_texts = [
            doc.page_content if hasattr(doc, "page_content") else str(doc)
            for doc in docs
        ]

        return {
            "answer": state.get("answer", ""),
            "verdict": state.get("verdict", "UNKNOWN"),
            "agentic_turns": state.get("agentic_turns", 0),
            "cached": state.get("cached", False),
            "latency_ms": round(latency_ms, 1),
            "chunk_texts": chunk_texts,
            "error": "",
        }
    except KeyboardInterrupt:
        # Groq SDK sleeps internally on 429; user Ctrl+C escapes it
        raise RateLimitExhausted("Interrupted during rate-limit wait")
    except Exception as exc:
        if _is_rate_limit_error(exc):
            raise RateLimitExhausted(str(exc)) from exc
        return {
            "answer": "",
            "verdict": "ERROR",
            "agentic_turns": 0,
            "cached": False,
            "latency_ms": 0.0,
            "chunk_texts": None,
            "error": str(exc),
        }


class GoldenSet:
    def __init__(self, questions: list[GoldenQuestion] | None = None):
        self.questions = questions or GOLDEN_QUESTIONS

    def run(
        self,
        verbose: bool = False,
        delay_seconds: float = 1.0,
        tier_filter: str | None = None,
        id_filter: list[int] | None = None,
    ) -> dict:
        questions = self.questions
        if tier_filter:
            questions = [q for q in questions if q.tier == tier_filter]
        if id_filter:
            questions = [q for q in questions if q.id in id_filter]

        Path("metrics").mkdir(exist_ok=True)
        results_path = Path("metrics/golden_results.jsonl")
        summary_path = Path("metrics/golden_summary.json")

        # Start a fresh results file per run - appending mixed runs together
        # corrupts --analyse-only (duplicate IDs from different code versions).
        results_path.write_text("", encoding="utf-8")

        # Enable checkpoint persistence inside this process's event loop
        _LOOP.run_until_complete(init_checkpointer())

        results: list[QuestionResult] = []

        if _RICH and not verbose:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
            )
            task = progress.add_task("Running golden set...", total=len(questions))
            progress.start()
        else:
            progress = None
            task = None

        stopped_early = False
        stop_reason = ""

        for q in questions:
            if verbose:
                print(f"\n[{q.id:02d}] {q.question[:80]}...")

            try:
                raw = _invoke_graph(q.question)
            except (RateLimitExhausted, KeyboardInterrupt) as exc:
                stopped_early = True
                is_interrupt = isinstance(exc, KeyboardInterrupt)
                stop_reason = "User interrupted" if is_interrupt else str(exc)
                label = "INTERRUPTED" if is_interrupt else "RATE LIMIT EXHAUSTED"
                if verbose:
                    print(f"  {label} - stopping after {len(results)}/{len(questions)} questions")
                elif _RICH and console:
                    console.print(
                        f"\n[bold red]{label}[/] after {len(results)}/{len(questions)} questions. "
                        f"Showing partial results."
                    )
                else:
                    print(f"\n{label} after {len(results)}/{len(questions)} questions.")
                break

            answer: str = raw["answer"]
            actual_verdict: Verdict = str(raw["verdict"]).upper()  # type: ignore
            latency_ms: float = raw["latency_ms"]
            agentic_turns: int = raw["agentic_turns"]
            cached: bool = raw["cached"]
            chunk_texts: list[str] | None = raw["chunk_texts"]
            error: str = raw["error"]

            phrases_ok, missing = _check_phrases(answer, q.answer_phrases, q.any_phrase)
            verdict_ok = _verdict_ok(q, actual_verdict)

            must_answer = bool(q.answer_phrases) and "UNSUPPORTED" not in q.accepted()
            if must_answer:
                # Phrase-checked question: the verdict reflects LOCAL retrieval
                # confidence only (web recovery keeps INCORRECT/AMBIGUOUS), so the
                # answer content carries the correctness signal. Any answered,
                # non-refused state is acceptable as long as phrases match.
                answered = actual_verdict in ("CORRECT", "AMBIGUOUS", "INCORRECT")
                passed = answered and phrases_ok
            else:
                # Anti-hallucination / refusal-acceptable question: pass/fail
                # decided purely by verdict.
                passed = verdict_ok

            failure_type = ""
            if not passed:
                failure_type = _classify_failure(q, actual_verdict, answer, chunk_texts)

            result = QuestionResult(
                id=q.id,
                question=q.question,
                tier=q.tier,
                expected_verdict=q.expected_verdict,
                actual_verdict=actual_verdict,
                answer=answer,
                passed=passed,
                verdict_match=verdict_ok,
                latency_ms=latency_ms,
                agentic_turns=agentic_turns,
                cached=cached,
                failure_type=failure_type,
                missing_phrases=missing,
                error=error,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            results.append(result)

            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(result)) + "\n")

            if verbose:
                status = "PASS" if passed else "FAIL"
                print(
                    f"  {status} | verdict: {actual_verdict} (expected: {q.expected_verdict}) | {latency_ms:.0f}ms"
                )
                if not passed:
                    print(f"  failure_type: {failure_type or '-'}")
                    if missing:
                        print(f"  missing phrases: {missing}")
                if error:
                    print(f"  error: {error}")

            if progress and task is not None:
                status_str = "PASS" if passed else "FAIL"
                progress.update(task, advance=1, description=f"[{q.id:02d}] {status_str} {q.question[:50]}...")

            if delay_seconds > 0 and q != questions[-1]:
                time.sleep(delay_seconds)

        if progress:
            progress.stop()

        summary = self._build_summary(results)
        summary["stopped_early"] = stopped_early
        summary["stop_reason"] = stop_reason
        summary["completed"] = len(results)
        summary["scheduled"] = len(questions)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        self._print_summary(results, summary)
        return summary

    def _build_summary(self, results: list[QuestionResult]) -> dict:
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        verdict_matches = sum(1 for r in results if r.verdict_match)

        tiers: dict[str, dict] = {}
        for r in results:
            t = r.tier
            if t not in tiers:
                tiers[t] = {"total": 0, "passed": 0, "avg_latency_ms": 0.0, "latencies": []}
            tiers[t]["total"] += 1
            if r.passed:
                tiers[t]["passed"] += 1
            tiers[t]["latencies"].append(r.latency_ms)

        for t, d in tiers.items():
            lats = d.pop("latencies")
            d["pass_rate"] = round(d["passed"] / d["total"], 3) if d["total"] else 0.0
            d["avg_latency_ms"] = round(sum(lats) / len(lats), 1) if lats else 0.0

        failure_counts: dict[str, int] = {}
        for r in results:
            if not r.passed and r.failure_type:
                failure_counts[r.failure_type] = failure_counts.get(r.failure_type, 0) + 1

        verdict_dist: dict[str, int] = {}
        for r in results:
            verdict_dist[r.actual_verdict] = verdict_dist.get(r.actual_verdict, 0) + 1

        latencies = [r.latency_ms for r in results if r.latency_ms > 0]
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
        max_latency = round(max(latencies), 1) if latencies else 0.0

        failures = [
            {
                "id": r.id,
                "question": r.question[:80],
                "tier": r.tier,
                "expected_verdict": r.expected_verdict,
                "actual_verdict": r.actual_verdict,
                "failure_type": r.failure_type,
                "missing_phrases": r.missing_phrases,
                "error": r.error,
            }
            for r in results
            if not r.passed
        ]

        return {
            "run_timestamp": datetime.now(timezone.utc).isoformat(),
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total, 3) if total else 0.0,
            "verdict_accuracy": round(verdict_matches / total, 3) if total else 0.0,
            "per_tier": tiers,
            "failure_type_counts": failure_counts,
            "verdict_distribution": verdict_dist,
            "avg_latency_ms": avg_latency,
            "max_latency_ms": max_latency,
            "failures": failures,
        }

    def _print_summary(self, results: list[QuestionResult], summary: dict) -> None:
        if _RICH:
            self._print_rich(results, summary)
        else:
            self._print_plain(summary)

    def _print_rich(self, results: list[QuestionResult], summary: dict) -> None:
        assert console is not None

        table = Table(box=rich_box.SIMPLE_HEAVY, show_header=True, header_style="bold")
        table.add_column("#", width=4, justify="right")
        table.add_column("Question", width=52)
        table.add_column("Tier", width=10)
        table.add_column("Exp.", width=11)
        table.add_column("Got", width=11)
        table.add_column("Pass", width=5, justify="center")
        table.add_column("Failure type", width=12)
        table.add_column("ms", width=7, justify="right")

        for r in results:
            pass_str = "[green]X[/]" if r.passed else "[red]X[/]"
            verdict_colour = {
                "CORRECT": "green",
                "AMBIGUOUS": "yellow",
                "INCORRECT": "red",
                "UNSUPPORTED": "magenta",
                "ERROR": "bright_red",
                "UNKNOWN": "white",
            }.get(r.actual_verdict, "white")
            table.add_row(
                str(r.id),
                r.question[:50] + ("..." if len(r.question) > 50 else ""),
                r.tier,
                r.expected_verdict,
                f"[{verdict_colour}]{r.actual_verdict}[/]",
                pass_str,
                r.failure_type or "-",
                f"{r.latency_ms:.0f}",
            )

        console.print()
        console.print(table)

        pass_rate = summary["pass_rate"] * 100
        colour = "green" if pass_rate >= 80 else "yellow" if pass_rate >= 60 else "red"
        console.print(
            f"\n[bold]Pass rate:[/] [{colour}]{summary['passed']}/{summary['total']} "
            f"({pass_rate:.0f}%)[/]   "
            f"[bold]Verdict accuracy:[/] {summary['verdict_accuracy']*100:.0f}%   "
            f"[bold]Avg latency:[/] {summary['avg_latency_ms']:.0f}ms"
        )

        tier_table = Table(box=rich_box.SIMPLE, header_style="bold", show_header=True)
        tier_table.add_column("Tier", width=12)
        tier_table.add_column("Pass", width=8)
        tier_table.add_column("Pass rate", width=10)
        tier_table.add_column("Avg ms", width=8, justify="right")

        for tier, d in summary["per_tier"].items():
            rate = d["pass_rate"] * 100
            colour = "green" if rate >= 80 else "yellow" if rate >= 60 else "red"
            tier_table.add_row(
                tier,
                f"{d['passed']}/{d['total']}",
                f"[{colour}]{rate:.0f}%[/]",
                f"{d['avg_latency_ms']:.0f}",
            )

        console.print("\n[bold]Per-tier breakdown[/]")
        console.print(tier_table)

        if summary["failure_type_counts"]:
            console.print("\n[bold]Failure types[/]")
            for ft, count in sorted(summary["failure_type_counts"].items(), key=lambda x: -x[1]):
                console.print(f"  {ft:<12} {count}")

        console.print("\n[dim]Results - metrics/golden_results.jsonl[/]")
        console.print("[dim]Summary - metrics/golden_summary.json[/]")

    def _print_plain(self, summary: dict) -> None:
        print(f"\n{'='*60}")
        print("GOLDEN SET RESULTS")
        print(f"{'='*60}")
        print(f"Pass rate:        {summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.0f}%)")
        print(f"Verdict accuracy: {summary['verdict_accuracy']*100:.0f}%")
        print(f"Avg latency:      {summary['avg_latency_ms']:.0f}ms")
        print("\nPer-tier breakdown:")
        for tier, d in summary["per_tier"].items():
            print(
                f"  {tier:<12} {d['passed']}/{d['total']}  "
                f"({d['pass_rate']*100:.0f}%)  avg {d['avg_latency_ms']:.0f}ms"
            )
        if summary["failure_type_counts"]:
            print("\nFailure types:")
            for ft, count in summary["failure_type_counts"].items():
                print(f"  {ft}: {count}")
        if summary["failures"]:
            print("\nFailed questions:")
            for f in summary["failures"]:
                print(f"  [{f['id']:02d}] {f['question'][:60]}")
                print(
                    f"       expected={f['expected_verdict']} got={f['actual_verdict']} "
                    f"type={f['failure_type']}"
                )
        print("\nResults - metrics/golden_results.jsonl")
        print("Summary - metrics/golden_summary.json")


def analyse_results(results_path: str = "metrics/golden_results.jsonl") -> None:
    path = Path(results_path)
    if not path.exists():
        print(f"No results found at {results_path}. Run the golden set first.")
        return

    results = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not results:
        print("Results file is empty.")
        return

    total = len(results)
    failures = [r for r in results if not r["passed"]]

    retriever_fails = [r for r in failures if r["failure_type"] == "retriever"]
    evaluator_fails = [r for r in failures if r["failure_type"] == "evaluator"]
    router_fails = [r for r in failures if r["failure_type"] == "router"]
    filter_fails = [r for r in failures if r["failure_type"] == "filter"]
    gen_fails = [r for r in failures if r["failure_type"] == "generation"]

    print(f"\n{'-'*60}")
    print(f"DIAGNOSTIC ANALYSIS - {total} results loaded")
    print(f"{'-'*60}")
    print(f"Total failures: {len(failures)}/{total}")
    print()

    if retriever_fails:
        print(f"[RETRIEVER - {len(retriever_fails)} failures]")
        print("  Recommendation: check chunks.pkl for missing content, increase")
        print("  hybrid_candidates in config.py, rebuild FAISS/BM25 index.")
        for r in retriever_fails:
            print(f"    [{r['id']:02d}] {r['question'][:60]}")
        print()

    if evaluator_fails:
        print(f"[EVALUATOR - {len(evaluator_fails)} failures]")
        print("  Recommendation: inspect calibration.jsonl for chunk scores.")
        print("  Add few-shot examples to the evaluator prompt for partial matches.")
        for r in evaluator_fails:
            print(f"    [{r['id']:02d}] {r['question'][:60]}")
        print()

    if router_fails:
        print(f"[ROUTER - {len(router_fails)} failures]")
        print("  Recommendation: add query-type overrides in router_optimizer.py.")
        print("  Queries with 'compare'/'vs'/'difference' should bias to AMBIGUOUS.")
        for r in router_fails:
            print(
                f"    [{r['id']:02d}] exp={r['expected_verdict']} "
                f"got={r['actual_verdict']} - {r['question'][:55]}"
            )
        print()

    if filter_fails:
        print(f"[SENTENCE FILTER - {len(filter_fails)} failures]")
        print("  Recommendation: review filter prompt in graph.py refine() node.")
        print("  Consider lowering min_sentence_length for technical content.")
        for r in filter_fails:
            print(f"    [{r['id']:02d}] {r['question'][:60]}")
        print()

    coverage_fails = [r for r in failures if r["failure_type"] == "coverage"]
    if coverage_fails:
        print(f"[ANSWER COVERAGE - {len(coverage_fails)} failures]")
        print("  Recommendation: answers covered core terms but missed secondary")
        print("  aspects (e.g. one-sided comparisons). Check whether the web-search")
        print("  merge actually enriched refined_context before generation.")
        for r in coverage_fails:
            print(f"    [{r['id']:02d}] {r['question'][:60]}")
        print()

    if gen_fails:
        print(f"[GENERATION - {len(gen_fails)} failures]")
        print("  Recommendation: check LLM system prompt. These questions had correct")
        print("  context but the generator produced an incomplete answer.")
        for r in gen_fails:
            print(f"    [{r['id']:02d}] {r['question'][:60]}")
        print()

    if not failures:
        print("All questions passed. Consider expanding the suite or tightening thresholds.")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="K-State 30-question golden set evaluation suite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -u tests/golden_set.py                          # full suite\n"
            "  python -u tests/golden_set.py --tier retriever         # only retriever tests\n"
            "  python -u tests/golden_set.py --ids 8 13 27 --verbose  # three specific questions\n"
            "  python -u tests/golden_set.py --analyse-only           # analyse last run's results\n"
            "  python -u tests/golden_set.py --delay 0.5              # faster (may hit rate limits)\n"
        ),
    )
    p.add_argument(
        "--tier",
        choices=["retriever", "evaluator", "router", "agentic", "edge"],
        help="Run only questions from this tier.",
    )
    p.add_argument("--ids", nargs="+", type=int, metavar="N", help="Run only specified question IDs.")
    p.add_argument("--verbose", action="store_true", help="Print per-question detail as it runs.")
    p.add_argument("--delay", type=float, default=1.0, metavar="SEC", help="Seconds between questions.")
    p.add_argument(
        "--analyse-only",
        action="store_true",
        help="Skip running - just analyse metrics/golden_results.jsonl.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.analyse_only:
        analyse_results()
    else:
        gs = GoldenSet()
        gs.run(
            verbose=args.verbose,
            delay_seconds=args.delay,
            tier_filter=args.tier,
            id_filter=args.ids,
        )
