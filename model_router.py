from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger("k_state.model_router")


class ModelRouter:
    """Protocol-based LLM Adapter / Router.
    
    1. Normalizes provider APIs.
    2. Creates clients.
    3. Retries/failovers.
    4. Rotates API keys.
    5. Handles provider-specific quirks.
    6. Returns a response.
    """

    def __init__(self, model_pool: Tuple[str, ...], temperature: float = 0.0) -> None:
        if not model_pool:
            raise ValueError("Model pool must contain at least one string entry (e.g., 'provider:model')")
        
        self._models = [m for m in model_pool if m]
        self._temperature = temperature
        self._index = 0
        self._clients: Dict[Tuple[str, int], BaseChatModel] = {}
        
        # 4. Rotate API keys: Extract positional or pluralized arrays from env mapping
        self._provider_keys: Dict[str, List[str]] = {
            "groq": self._extract_keys("GROQ_API_KEY"),
            "mistralai": self._extract_keys("MISTRAL_API_KEY"),
            "nvidia": self._extract_keys("NVIDIA_API_KEY"),
            "morph": self._extract_keys("MORPH_API_KEY"),
        }

    def _extract_keys(self, base_name: str) -> List[str]:
        """Gathers API keys from comma-separated strings or sequential indices."""
        raw_plural = os.getenv(f"{base_name}S", "").strip()
        if raw_plural:
            return [k.strip() for k in raw_plural.split(",") if k.strip()]
            
        indexed_keys = []
        for name, val in os.environ.items():
            if name.startswith(base_name) and name != f"{base_name}S":
                indexed_keys.append((name, val))
        if indexed_keys:
            indexed_keys.sort()
            return [v for _, v in indexed_keys if v]
            
        single = os.getenv(base_name)
        return [single] if single else []

    def _parse_model_string(self, model_str: str) -> Tuple[str, str]:
        """1. Normalize provider APIs: Decodes 'provider:model' identifiers."""
        delimiter = ":" if ":" in model_str else "/"
        if delimiter not in model_str:
            return "groq", model_str
            
        provider, model = model_str.split(delimiter, 1)
        provider = provider.lower().strip()
        
        # 5. Handle provider quirks: Normalize naming variants for init_chat_model
        if provider == "mistral":
            provider = "mistralai"
            
        return provider, model.strip()

    def _build_client(self, provider: str, model: str, api_key: Optional[str]) -> BaseChatModel:
        """2. Create clients conforming uniformly to the BaseChatModel protocol."""
        base_kwargs = {"temperature": self._temperature, "max_retries": 0}

        # 5. Handle provider quirks: Inject base custom base URLs for NIMs and custom proxy endpoints
        if provider == "nvidia":
            return init_chat_model(
                model=model, model_provider="openai", api_key=api_key,
                base_url=os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
                **base_kwargs
            )
        elif provider == "morph":
            return init_chat_model(
                model=model, model_provider="openai", api_key=api_key,
                base_url=os.getenv("MORPH_API_BASE_URL", "https://api.morphllm.com/v1"),
                **base_kwargs
            )
            
        return init_chat_model(model=model, model_provider=provider, api_key=api_key, **base_kwargs)

    def _get_client(self, model_str: str, key_idx: int) -> BaseChatModel:
        key = (model_str, key_idx)
        if key not in self._clients:
            provider, model = self._parse_model_string(model_str)
            keys = self._provider_keys.get(provider, [])
            api_key = keys[key_idx] if key_idx < len(keys) else None
            self._clients[key] = self._build_client(provider, model, api_key)
        return self._clients[key]

    def _get_permutations(self) -> List[Tuple[str, int]]:
        """Flattens configuration pool into direct model/key index targets."""
        perms = []
        for m in self._models:
            p, _ = self._parse_model_string(m)
            k_len = max(1, len(self._provider_keys.get(p, [])))
            for k_idx in range(k_len):
                perms.append((m, k_idx))
        return perms

    def invoke_messages(self, messages: List[BaseMessage], structured_model: Optional[Type[Any]] = None) -> Any:
        """3. Retry/failover & 6. Return a response: Iterates and fires calls down active tracks."""
        perms = self._get_permutations()
        if not perms:
            raise RuntimeError("No executable model/key permutations found.")
            
        last_error: Optional[Exception] = None
        start_idx = self._index % len(perms)
        
        for offset in range(len(perms)):
            current_idx = (start_idx + offset) % len(perms)
            model_str, key_idx = perms[current_idx]
            
            try:
                client = self._get_client(model_str, key_idx)
                if structured_model is not None:
                    # 6. Return response (Structured output proxy hook)
                    return client.with_structured_output(structured_model).invoke(messages)
                # 6. Return response (Standard message text payload)
                return client.invoke(messages)
            except Exception as exc:
                # Catch general rate limits, connection dropouts, or protocol 429 timeouts
                msg = str(exc).lower()
                if not any(k in msg for k in ["rate", "429", "503", "quota", "timeout", "failed"]):
                    raise exc  # Don't retry on structural developer/syntax errors
                
                last_error = exc
                logger.warning(f"Failover triggered on {model_str} (key index {key_idx}): {exc}")
                self._index = (current_idx + 1) % len(perms)  # Move pointer forward instantly
                time.sleep(1.0)
                continue
                
        if last_error:
            raise last_error
        raise RuntimeError("Model adapter space failed to complete request.")

    def invoke_prompt(self, prompt: ChatPromptTemplate, payload: Dict[str, Any], structured_model: Optional[Type[Any]] = None) -> Any:
        messages = prompt.format_prompt(**payload).to_messages()
        return self.invoke_messages(messages, structured_model=structured_model)

    def invoke_text(self, prompt: ChatPromptTemplate, payload: Dict[str, Any]) -> str:
        res = self.invoke_prompt(prompt, payload)
        return getattr(res, "content", str(res))

    def invoke_response(self, prompt: ChatPromptTemplate, payload: Dict[str, Any]) -> Any:
        return self.invoke_prompt(prompt, payload)
