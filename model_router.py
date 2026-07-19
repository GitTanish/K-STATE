from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Type
import os

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


class ModelRouter:
    """Rotate-first model router for Groq TPM limits."""

    def __init__(self, model_pool: Tuple[str, ...], temperature: float = 0.0) -> None:
        self._models = [m for m in model_pool if m]
        if not self._models:
            raise ValueError("Model pool must contain at least one model")
        # parse optional GROQ_API_KEYS env var as comma-separated list
        raw_keys = os.getenv("GROQ_API_KEYS", "").strip()
        keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        # if no explicit comma-separated list provided, gather GROQ_API_KEY, GROQ_API_KEY2... from environment
        if not keys:
            env_keys = []
            for name, val in os.environ.items():
                if name.startswith("GROQ_API_KEY") and name != "GROQ_API_KEYS":
                    env_keys.append((name, val))
            if env_keys:
                # sort to keep deterministic order (GROQ_API_KEY, GROQ_API_KEY2, ...)
                env_keys.sort()
                keys = [v for _n, v in env_keys if v]
            else:
                single = os.getenv("GROQ_API_KEY")
                keys = [single] if single else [None]

        self._api_keys = keys
        self._temperature = temperature
        # index rotates across model/key combinations
        self._index = 0
        # clients keyed by (model, key_index)
        self._clients: Dict[Tuple[str, int], ChatGroq] = {}

    def _get_client(self, model: str, key_idx: int) -> ChatGroq:
        key = (model, key_idx)
        if key not in self._clients:
            api_key = self._api_keys[key_idx] if key_idx < len(self._api_keys) else None
            # max_retries=0 prevents Groq SDK from sleeping internally on 429,
            # so the error surfaces immediately and our rotation logic can handle it.
            if api_key:
                self._clients[key] = ChatGroq(
                    model=model, temperature=self._temperature,
                    api_key=api_key, max_retries=0,
                )
            else:
                self._clients[key] = ChatGroq(
                    model=model, temperature=self._temperature, max_retries=0,
                )
        return self._clients[key]

    def _iter_models(self) -> Iterable[Tuple[str, int]]:
        # iterate over the Cartesian product of models x api_keys starting at current index
        total = len(self._models) * max(1, len(self._api_keys))
        start = self._index
        for offset in range(total):
            idx = (start + offset) % total
            model_idx = idx % len(self._models)
            key_idx = (idx // len(self._models)) % max(1, len(self._api_keys))
            yield (self._models[model_idx], key_idx)

    def _rotate(self) -> None:
        total = len(self._models) * max(1, len(self._api_keys))
        self._index = (self._index + 1) % total
        model_idx = self._index % len(self._models)
        key_idx = (self._index // len(self._models)) % max(1, len(self._api_keys))
        print(f"[ModelRouter] Rotating to key {key_idx + 1}/{len(self._api_keys)}, model: {self._models[model_idx]}")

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
        for model, key_idx in self._iter_models():
            client = self._get_client(model, key_idx)
            try:
                if structured_model is not None:
                    return client.with_structured_output(structured_model).invoke(messages)
                return client.invoke(messages)
            except Exception as exc:
                if not self._should_rotate(exc):
                    raise
                last_error = exc
                import time
                time.sleep(3)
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
