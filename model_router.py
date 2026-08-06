from __future__ import annotations

import asyncio
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Type

import openai
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

from policy import WORKFLOW_POLICY, Stage

logger = logging.getLogger("k_state.model_router")


class ModelRouter:
    """Policy-Driven Asynchronous Protocol LLM Router.
    
    Guards key rotation and client initialization structures atomically while 
    allowing overlapping, non-blocking concurrent network invocations across 
    identical stages.
    """

    def __init__(self, temperature: float = 0.0, max_cached_clients: int = 20) -> None:
        self._temperature = temperature
        self._max_cached_clients = max_cached_clients
        
        # Locks protect state variables ONLY; they do NOT block external I/O
        self._stage_locks: Dict[Stage, asyncio.Lock] = {stage: asyncio.Lock() for stage in Stage}
        self._stage_indices: Dict[Stage, int] = {stage: 0 for stage in Stage}
        
        self._cache_lock = asyncio.Lock()
        self._clients: OrderedDict[Tuple[str, int], BaseChatModel] = OrderedDict()
        
        self._provider_keys: Dict[str, List[str]] = {
            "groq": self._extract_keys("GROQ_API_KEY"),
            "mistralai": self._extract_keys("MISTRAL_API_KEY"),
            "nvidia": self._extract_keys("NVIDIA_API_KEY"),
            "morph": self._extract_keys("MORPH_API_KEY"),
        }

    def _extract_keys(self, base_name: str) -> List[str]:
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
        delimiter = ":" if ":" in model_str else "/"
        if delimiter not in model_str:
            return "groq", model_str
            
        provider, model = model_str.split(delimiter, 1)
        provider = provider.lower().strip()
        
        if provider == "mistral":
            provider = "mistralai"
            
        return provider, model.strip()

    def _get_model_extra_params(self, model_str: str) -> dict:
        """Configures model-specific reasoning efforts."""
        extra_params = {}
        if "qwen3.6-27b" in model_str:
            extra_params["reasoning_format"] = "none"  # Reasoning OFF
        elif "gpt-oss" in model_str:
            extra_params["reasoning_effort"] = "low"   # Reasoning LOW
        return extra_params

    def _build_client(self, provider: str, model: str, api_key: Optional[str], model_str: str = "") -> BaseChatModel:
        base_kwargs = {"temperature": self._temperature, "max_retries": 0}
        extra_params = self._get_model_extra_params(model_str)
        base_kwargs.update(extra_params)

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

    async def _get_client_concurrent(self, model_str: str, key_idx: int) -> BaseChatModel:
        key = (model_str, key_idx)
        async with self._cache_lock:
            if key in self._clients:
                self._clients.move_to_end(key)
                return self._clients[key]
                
            provider, model = self._parse_model_string(model_str)
            keys = self._provider_keys.get(provider, [])
            api_key = keys[key_idx] if key_idx < len(keys) else None
            
            client = self._build_client(provider, model, api_key, model_str=model_str)
            self._clients[key] = client
            
            if len(self._clients) > self._max_cached_clients:
                self._clients.popitem(last=False)
                
            return client

    def _get_stage_permutations(self, stage: Stage) -> List[Tuple[str, int]]:
        policy_entry = WORKFLOW_POLICY.get(stage)
        if not policy_entry:
            raise ValueError(f"No configured workflow policy model found for stage: {stage}")
            
        models_list = [policy_entry] if isinstance(policy_entry, str) else list(policy_entry)
        
        perms = []
        for m in models_list:
            p, _ = self._parse_model_string(m)
            k_len = max(1, len(self._provider_keys.get(p, [])))
            for k_idx in range(k_len):
                perms.append((m, k_idx))
        return perms

    def _is_rate_limit_exception(self, exc: Exception) -> bool:
        if isinstance(exc, openai.RateLimitError):
            return True
        msg = str(exc).lower()
        return any(k in msg for k in ["rate limit", "429", "503", "quota", "too many requests"])

    async def ainvoke_stage(
        self, 
        stage: Stage, 
        messages: List[BaseMessage], 
        structured_model: Optional[Type[Any]] = None,
        config: Optional[dict] = None
    ) -> Any:
        perms = self._get_stage_permutations(stage)
        if not perms:
            raise RuntimeError(f"No executable configurations found for stage: {stage.name}")
            
        last_error: Optional[Exception] = None
        
        # CRITICAL FIX: Read current cursor atomically, releasing the lock instantly
        async with self._stage_locks[stage]:
            start_idx = self._stage_indices[stage] % len(perms)
        
        for offset in range(len(perms)):
            current_idx = (start_idx + offset) % len(perms)
            model_str, key_idx = perms[current_idx]
            
            try:
                client = await self._get_client_concurrent(model_str, key_idx)
                
                # LONG RUNNING INFERENCE EXECUTES IN PARALLEL OUTSIDE THE LOCK
                if structured_model is not None:
                    return await client.with_structured_output(structured_model).ainvoke(messages, config=config)
                return await client.ainvoke(messages, config=config)
                
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self._is_rate_limit_exception(exc):
                    raise exc
                    
                last_error = exc
                logger.warning(f"Failover triggered on Stage {stage.name}. Rotating tracking indices.")
                
                # CRITICAL FIX: Lock briefly ONLY to advance the index safely under contention
                async with self._stage_locks[stage]:
                    if self._stage_indices[stage] % len(perms) == current_idx:
                        self._stage_indices[stage] = (current_idx + 1) % len(perms)
                
                await asyncio.sleep(1.0)
                continue
                
        if last_error:
            raise last_error
        raise RuntimeError(f"Model matrix failed to resolve channel path for: {stage.name}")

    async def ainvoke_prompt(self, stage: Stage, prompt: ChatPromptTemplate, payload: Dict[str, Any], structured_model: Optional[Type[Any]] = None, config: Optional[dict] = None) -> Any:
        messages = prompt.format_prompt(**payload).to_messages()
        return await self.ainvoke_stage(stage, messages, structured_model=structured_model, config=config)

    async def ainvoke_text(self, stage: Stage, prompt: ChatPromptTemplate, payload: Dict[str, Any], config: Optional[dict] = None) -> str:
        res = await self.ainvoke_prompt(stage, prompt, payload, config=config)
        return getattr(res, "content", str(res))
