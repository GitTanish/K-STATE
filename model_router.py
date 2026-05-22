from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Type

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


class ModelRouter:
    """Rotate-first model router for Groq TPM limits."""

    def __init__(self, model_pool: Tuple[str, ...], temperature: float = 0.0) -> None:
        self._models = [m for m in model_pool if m]
        if not self._models:
            raise ValueError("Model pool must contain at least one model")
        self._temperature = temperature
        self._index = 0
        self._clients: Dict[str, ChatGroq] = {}

    def _get_client(self, model: str) -> ChatGroq:
        if model not in self._clients:
            self._clients[model] = ChatGroq(model=model, temperature=self._temperature)
        return self._clients[model]

    def _iter_models(self) -> Iterable[str]:
        start = self._index
        for offset in range(len(self._models)):
            yield self._models[(start + offset) % len(self._models)]

    def _rotate(self) -> None:
        self._index = (self._index + 1) % len(self._models)

    def _should_rotate(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        if "rate limit" in msg or "rate_limit" in msg or "429" in msg:
            return True
        if "tool_use_failed" in msg or "failed to call a function" in msg:
            return True
        return False

    def invoke_messages(
        self,
        messages: List[BaseMessage],
        structured_model: Optional[Type[Any]] = None,
    ) -> Any:
        last_error: Optional[Exception] = None
        for model in self._iter_models():
            client = self._get_client(model)
            try:
                if structured_model is not None:
                    return client.with_structured_output(structured_model).invoke(messages)
                return client.invoke(messages)
            except Exception as exc:
                if not self._should_rotate(exc):
                    raise
                last_error = exc
                self._rotate()
                continue
        if last_error:
            raise last_error
        raise RuntimeError("Model router failed without a captured error")

    def invoke_prompt(
        self,
        prompt: ChatPromptTemplate,
        payload: Dict[str, Any],
        structured_model: Optional[Type[Any]] = None,
    ) -> Any:
        messages = prompt.format_prompt(**payload).to_messages()
        return self.invoke_messages(messages, structured_model=structured_model)

    def invoke_text(self, prompt: ChatPromptTemplate, payload: Dict[str, Any]) -> str:
        response = self.invoke_prompt(prompt, payload)
        return getattr(response, "content", str(response))

    def invoke_response(self, prompt: ChatPromptTemplate, payload: Dict[str, Any]) -> Any:
        return self.invoke_prompt(prompt, payload)
