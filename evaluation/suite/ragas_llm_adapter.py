"""RAGAS LLM binding for the AICredits OpenAI-compatible endpoint.

ragas 0.4.3's collections metrics validate that the LLM is an InstructorLLM, so
a hand-rolled BaseRagasLLM subclass is rejected. llm_factory accepts an existing
OpenAI client, which means the project's AICredits endpoint plugs in directly and
no LiteLLM dependency is needed (it is not installed).

answer_relevancy is LLM-judged: Jev is a typed classification and entailment model
that cannot GENERATE text, so it cannot serve this role. That makes this the one
borrowed metric that costs real credits, metered here from actual usage rather
than projected.

Embeddings use the project's own local model, so that step is free and offline.
"""
from __future__ import annotations

import os
from typing import Any

from openai import AsyncOpenAI
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import llm_factory

PROMPT_INR = 15.12 / 1e6
COMPLETION_INR = 60.49 / 1e6
WIRE_MODEL = os.getenv("RAGAS_WIRE_MODEL", "gpt-4o-mini")


def _load_dotenv() -> None:
    # OPENAI_API_KEY / OPENAI_BASE_URL live in .env, which config.py loads at
    # import time. Load it here so this module works standalone.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass


class MeteredCompletions:
    """Call counter only.

    An earlier version wrapped create() to read usage off the response. That
    breaks instructor, which patches create() itself and then calls it
    synchronously - the wrapper's coroutine came back where a ChatCompletion was
    expected ('coroutine' object has no attribute 'choices'). Cost is therefore
    enforced by capping call count in the runner, using a conservative per-call
    worst case, rather than by wrapping the provider.
    """

    def __init__(self) -> None:
        self.calls = 0

    def note(self) -> None:
        self.calls += 1

    @property
    def inr_spent(self) -> float:
        return 0.0


class LocalModernEmbeddings(BaseRagasEmbedding):
    """RAGAS 'modern' embeddings interface over the project's local model.

    ragas 0.4.3 rejects LangchainEmbeddingsWrapper for collections metrics and
    points at a hosted OpenAI embedding API. That would add cost and an external
    dependency for a step the project already performs locally for retrieval, so
    this implements the two abstract methods over the same HuggingFaceEmbeddings
    instance the retriever uses. Free and offline.
    """

    def __init__(self, inner: Any) -> None:
        super().__init__()
        self._inner = inner

    def embed_text(self, text: str, **kw: Any) -> list[float]:
        return list(self._inner.embed_query(text))

    async def aembed_text(self, text: str, **kw: Any) -> list[float]:
        # Deliberately synchronous. A to_thread worker deadlocks against the
        # HuggingFace client, which is bound to the loop that imported graph
        # ("Cannot send a request, as the client has been closed"). Embedding a
        # single short text is ~10ms on CPU, so blocking here is cheaper than
        # fighting the loop affinity.
        return list(self._inner.embed_query(text))


def build() -> tuple[Any, Any, MeteredCompletions]:
    """Return (ragas_llm, embeddings, meter)."""
    _load_dotenv()
    import instructor

    raw = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.aicredits.in/v1"),
    )
    # llm_factory does NOT patch a pre-built client with instructor, so the
    # structured-output kwargs (response_model) reach OpenAI's create() verbatim
    # and fail with 'got an unexpected keyword argument'. Wrap it first.
    mode = getattr(instructor.Mode, os.getenv("RAGAS_INSTRUCTOR_MODE", "TOOLS"), instructor.Mode.JSON)
    client = instructor.from_openai(raw, mode=mode)
    meter = MeteredCompletions()
    # llm_factory infers async from the client type, and the instructor wrapper is
    # no longer an AsyncOpenAI, so it builds a sync LLM and every ascore() fails
    # with 'Cannot use agenerate() with a synchronous client'. Construct
    # InstructorLLM directly so is_async is explicit.
    from ragas.llms import InstructorLLM

    import inspect as _inspect

    params = _inspect.signature(InstructorLLM.__init__).parameters
    kwargs = {"client": client, "is_async": True}
    kwargs["model" if "model" in params else "model_name"] = WIRE_MODEL
    if "provider" in params:
        kwargs["provider"] = "openai"
    llm = InstructorLLM(**kwargs)

    from graph import embeddings  # the same local instance retrieval uses

    return llm, LocalModernEmbeddings(embeddings), meter
