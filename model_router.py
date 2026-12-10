from __future__ import annotations

import asyncio
import contextvars
from contextlib import AsyncExitStack, contextmanager
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Type

import openai
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from config import config
from policy import WORKFLOW_POLICY, Stage
from stage_cache import StageCache

logger = logging.getLogger("k_state.model_router")

# Per-request attribution accumulator. A contextvar, not an instance dict, so
# concurrent requests never pool their tokens into one another's breakdown.
_request_scope_var: contextvars.ContextVar = contextvars.ContextVar(
    "k_state_request_attribution", default=None
)

# Explicit completion ceiling shared by client builds and cache keys: Groq
# counts request size as prompt+max_tokens against TPM (see _build_client).
MAX_STAGE_TOKENS = 2048


def _parse_rpm_map(spec: str) -> Dict[str, float]:
    """Parse "nvidia=30,aicredits=60" into a provider->rpm dict.

    ponytail: a bad entry is dropped with a warning rather than raised, so a typo
    in an env var cannot take down the router at import time.
    """
    out: Dict[str, float] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        name, _, value = part.partition("=")
        try:
            rpm = float(value)
        except ValueError:
            logger.warning("Ignoring malformed RPM spec %r", part)
            continue
        if rpm > 0:
            out[name.strip().lower()] = rpm
        else:
            logger.warning("Ignoring non-positive RPM for %r", name)
    return out


class _Pacer:
    """Minimum-interval gate, one instance per provider.

    Backoff reacts to a 429 after the provider has already refused; pacing stops
    the request being made. With a single key there is no rotation to fall back
    on, so the request must not leave the process until its slot arrives.

    A plain lock + timestamp is enough: it serialises the *decision*, not the
    I/O, so concurrent callers still overlap once each has reserved its slot.
    """

    def __init__(self, rpm: float) -> None:
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def wait(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
            self._next_allowed = loop.time() + self._interval


class ModelRouter:
    """Policy-Driven Asynchronous Protocol LLM Router.
    
    Guards key rotation and client initialization structures atomically while 
    allowing overlapping, non-blocking concurrent network invocations across 
    identical stages.
    """

    def __init__(self, temperature: float = 0.0, max_cached_clients: int = 20) -> None:
        self._temperature = temperature
        self._max_cached_clients = max_cached_clients
        self._max_tokens = MAX_STAGE_TOKENS
        self._aicredits_semaphore = asyncio.Semaphore(
            max(1, int(os.getenv("AICREDITS_CONCURRENCY", "5")))
        )

        # Pacing happens before the request, unlike the retry/backoff path that
        # only reacts after a 429. Unlisted providers get no gate.
        self._pacer_rpm = _parse_rpm_map(getattr(config, "provider_rpm", ""))
        self._pacers: Dict[str, _Pacer] = {
            provider: _Pacer(rpm) for provider, rpm in self._pacer_rpm.items()
        }

        # Content-addressed response cache: identical (stage, models, messages,
        # schema) invocations replay from disk instead of re-paying provider
        # latency/quota. Failures are never cached.
        self._stage_cache = StageCache()

        # Locks protect state variables ONLY; they do NOT block external I/O
        self._stage_locks: Dict[Stage, asyncio.Lock] = {stage: asyncio.Lock() for stage in Stage}
        self._stage_indices: Dict[Stage, int] = {stage: 0 for stage in Stage}

        self._cache_lock = asyncio.Lock()
        self._clients: OrderedDict[Tuple[str, int], BaseChatModel] = OrderedDict()

        # Lifetime cumulative token counters across all successful invocations.
        # Callers snapshot before/after a request to compute per-request deltas.
        self._token_usage: Dict[str, int] = {"prompt": 0, "completion": 0, "total": 0}

        # Stage/model attribution. A threading lock, not asyncio: the counters are
        # written from async call sites but read from sync code (`usage_snapshot`,
        # `usage_attribution`), and an asyncio.Lock cannot be held by a sync
        # method. The critical sections are dict increments, so the block window
        # is negligible.
        self._attrib_lock = threading.Lock()
        self._stage_usage: Dict[str, Dict[str, Any]] = {}
        self._model_usage: Dict[str, Dict[str, Any]] = {}
        self._cache_hit_usage: Dict[str, Dict[str, int]] = {}
        
        self._provider_keys: Dict[str, List[str]] = {
            "groq": self._extract_keys("GROQ_API_KEY"),
            "mistralai": self._extract_keys("MISTRAL_API_KEY"),
            "nvidia": self._extract_keys("NVIDIA_API_KEY"),
            "morph": self._extract_keys("MORPH_API_KEY"),
            "opencode": self._extract_keys("OPENCODE_API_KEY"),
            "aicredits": self._extract_keys("OPENAI_API_KEY"),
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
            extra_params["reasoning_format"] = "hidden"  # Reasoning OFF (Groq: hidden strips reasoning, returns final answer only)
        elif "qwen3.8-27b" in model_str:
            extra_params["reasoning_effort"] = "low"     # Reasoning LOW (verified accepted by Groq for qwen3.8)
        elif "gpt-oss" in model_str:
            extra_params["reasoning_effort"] = "low"   # Reasoning LOW
        return extra_params

    def _build_client(self, provider: str, model: str, api_key: Optional[str], model_str: str = "") -> BaseChatModel:
        # Explicit completion ceiling: unbounded batched grading outputs can
        # truncate mid-JSON -> tool_use_failed 400s. Keep LOW: Groq counts
        # request size as prompt+max_tokens against TPM, so an 8k ceiling made
        # every small-prompt call exceed an 8k TPM pool.
        base_kwargs = {"temperature": self._temperature, "max_retries": 0, "max_tokens": self._max_tokens}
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
        elif provider == "opencode":
            # OpenCode Zen gateway (OpenAI-compatible /v1/chat/completions).
            # Free-tier models: x-preview-f-free, big-pickle, nemotron-3-ultra-free, ...
            return init_chat_model(
                model=model, model_provider="openai", api_key=api_key,
                base_url=os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/zen/v1"),
                **base_kwargs
            )
            
        elif provider == "aicredits":
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.aicredits.in/v1").strip()
            if not base_url:
                raise ValueError("OPENAI_BASE_URL cannot be empty for the aicredits provider")
            return init_chat_model(
                model=model, model_provider="openai", api_key=api_key,
                base_url=base_url, **base_kwargs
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

    def _is_transient_exception(self, exc: Exception) -> bool:
        """Provider-side generation hiccups worth rotating/retrying.

        qwen3.x intermittently emits XML-style tool-call text instead of
        native function calls -> Groq 400 tool_use_failed. Transient under
        rotation; not a client bug."""
        if isinstance(exc, openai.BadRequestError):
            msg = str(exc)
            return "tool_use_failed" in msg or "failed_generation" in msg
        msg = str(exc).lower()
        return any(k in msg for k in [
            "tool_use_failed", "failed_generation",
            "overloaded", "internal server error", "502", "524",
        ])

    async def _ainvoke_structured_lenient(
        self,
        client: BaseChatModel,
        messages: List[BaseMessage],
        structured_model: Type[Any],
        config: Optional[dict] = None,
    ) -> Any:
        """Structured output for gateways/models that fence JSON in markdown.

        Calls plain completion with the JSON schema injected as a trailing
        instruction, extracts the outermost JSON object, and validates against
        the schema locally - no dependence on native tool-calling or strict
        response_format support.
        """
        schema = json.dumps(structured_model.model_json_schema())
        guidance = SystemMessage(
            content=(
                "Respond with ONLY a single raw JSON object (no markdown fences, "
                "no commentary) that validates against this JSON schema:\n"
                f"{schema}"
            )
        )
        res = await client.ainvoke(list(messages) + [guidance], config=config)
        self._record_usage(res)
        content = getattr(res, "content", "")
        if isinstance(content, list):
            content = "".join(str(getattr(part, "text", part)) for part in content)
        match = re.search(r"\{.*\}", str(content), re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object found in lenient structured output: {str(content)[:200]}")
        return structured_model.model_validate_json(match.group(0))

    def usage_snapshot(self) -> Dict[str, int]:
        """Cumulative lifetime token counters (prompt/completion/total).

        Backward compatible: unchanged shape and semantics. Use
        `usage_attribution()` for the stage/model/request breakdown.
        """
        return dict(self._token_usage)

    # --- Stage / model / request attribution ---------------------------------
    #
    # Cost estimators are guesses; these are measurements. They exist so a
    # provider migration (e.g. document grading to Groq) can be evaluated on
    # real spend rather than a projection.
    #
    # Rates are per 1M tokens in the currency of the provider's own billing.
    # A provider with no entry is reported as cost=None rather than 0, so an
    # unknown rate can never masquerade as "free".
    RATES_PER_1M: Dict[str, Dict[str, Any]] = {
        "aicredits": {"input": 15.12, "output": 60.49, "currency": "INR"},
        "groq": {"input": 0.0, "output": 0.0, "currency": "USD"},
        "nvidia": {"input": 0.0, "output": 0.0, "currency": "USD"},
        "opencode": {"input": 0.0, "output": 0.0, "currency": "USD"},
        "morph": {"input": 0.0, "output": 0.0, "currency": "USD"},
    }

    def _cost(self, provider: str, prompt: int, completion: int) -> "float | None":
        rate = self.RATES_PER_1M.get(provider)
        if rate is None:
            return None
        return (prompt * rate["input"] + completion * rate["output"]) / 1_000_000

    def usage_attribution(self) -> Dict[str, Any]:
        """Measured token/cost attribution by stage, provider and cache status.

        `calls` counts real provider invocations; `cache_hits` counts entries that
        never left the process and booked zero tokens, so a fully cached run does
        not make a stage look artificially cheap.
        """
        with self._attrib_lock:
            return {
                "totals": dict(self._token_usage),
                "by_stage": {k: dict(v) for k, v in self._stage_usage.items()},
                "by_model": {k: dict(v) for k, v in self._model_usage.items()},
                "cache_hits": dict(self._cache_hit_usage),
            }

    def reset_attribution(self) -> None:
        """Clear attribution counters. Lifetime totals in `usage_snapshot` are kept."""
        with self._attrib_lock:
            self._stage_usage.clear()
            self._model_usage.clear()
            self._cache_hit_usage.clear()

    @contextmanager
    def request_scope(self, request_id: str = ""):
        """Attribute every call made inside this block to one request.

        Safe under concurrency: the accumulator lives in a contextvar, so two
        interleaved requests never pool their tokens. Nothing is written unless
        the scope is entered, so callers that do not opt in are unaffected.
        """
        token = _request_scope_var.set({"request_id": request_id, "stages": {}, "totals": {"prompt": 0, "completion": 0, "total": 0, "cost": 0.0}})
        try:
            yield
        finally:
            _request_scope_var.reset(token)

    def request_attribution(self) -> "Dict[str, Any] | None":
        """The current request's breakdown, or None when no scope is active."""
        scope = _request_scope_var.get()
        if not scope:
            return None
        return {
            "request_id": scope["request_id"],
            "totals": dict(scope["totals"]),
            "by_stage": {k: dict(v) for k, v in scope["stages"].items()},
        }

    def _attribute(
        self,
        stage: "Stage | None",
        model_str: str,
        provider: str,
        prompt: int,
        completion: int,
        total: int,
        cache_hit: bool,
    ) -> None:
        cost = self._cost(provider, prompt, completion)
        stage_key = stage.name if stage is not None else "UNKNOWN"
        model_key = f"{provider}:{model_str}"

        with self._attrib_lock:
            bucket = self._stage_usage.setdefault(
                stage_key,
                {"prompt": 0, "completion": 0, "total": 0, "cost": 0.0, "calls": 0, "cache_hits": 0},
            )
            bucket["prompt"] += prompt
            bucket["completion"] += completion
            bucket["total"] += total
            bucket["calls" if not cache_hit else "cache_hits"] += 1
            if cost is not None:
                bucket["cost"] += cost

            mbucket = self._model_usage.setdefault(
                model_key,
                {"prompt": 0, "completion": 0, "total": 0, "cost": 0.0, "calls": 0},
            )
            mbucket["prompt"] += prompt
            mbucket["completion"] += completion
            mbucket["total"] += total
            mbucket["calls"] += 1
            if cost is not None:
                mbucket["cost"] += cost

        scope = _request_scope_var.get()
        if scope:
            sbucket = scope["stages"].setdefault(
                stage_key, {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
            )
            sbucket["prompt"] += prompt
            sbucket["completion"] += completion
            sbucket["total"] += total
            sbucket["calls"] += 1
            scope["totals"]["prompt"] += prompt
            scope["totals"]["completion"] += completion
            scope["totals"]["total"] += total
            scope["totals"]["cost"] += cost or 0.0

    def _record_cache_hit(self, stage: "Stage | None", models: List[str], structured_model: Optional[Type[Any]]) -> None:
        """Book a cache hit: zero tokens, but a counted call so spend is honest."""
        cache_kind = "structured" if structured_model is not None else "text"
        with self._attrib_lock:
            bucket = self._cache_hit_usage.setdefault(
                f"{stage.name if stage else 'UNKNOWN'}:{cache_kind}", {"hits": 0}
            )
            bucket["hits"] += 1

    def stage_cache_stats(self) -> Dict[str, Any]:
        """Hit/miss counters + on-disk entry count for the stage cache."""
        return self._stage_cache.stats()

    def _record_usage(self, msg: Any, stage: "Stage | None" = None, model_str: str = "") -> None:
        um = getattr(msg, "usage_metadata", None)
        if not isinstance(um, dict):
            return
        try:
            prompt = int(um.get("input_tokens") or 0)
            completion = int(um.get("output_tokens") or 0)
            total = int(um.get("total_tokens") or (prompt + completion))
        except Exception:
            return
        self._token_usage["prompt"] += prompt
        self._token_usage["completion"] += completion
        self._token_usage["total"] += total

        if stage is not None and model_str:
            provider, _ = self._parse_model_string(model_str)
            self._attribute(stage, model_str, provider, prompt, completion, total, False)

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

        # Content-addressed replay: identical semantic inputs skip provider I/O.
        cache_key = self._stage_cache.key(
            stage,
            [m for m, _ in perms],
            messages,
            structured_model,
            max_tokens=self._max_tokens,
        )
        cached = self._stage_cache.get(cache_key, structured_model)
        if cached is not None:
            # Zero tokens, but a counted call: a fully cached run must not make
            # this stage look artificially cheap.
            self._record_cache_hit(stage, [m for m, _ in perms], structured_model)
            return cached

        last_error: Optional[Exception] = None

        # CRITICAL FIX: Read current cursor atomically, releasing the lock instantly
        async with self._stage_locks[stage]:
            start_idx = self._stage_indices[stage] % len(perms)

        # Two sweeps across the provider/key matrix with exponential backoff:
        # tight TPM pools need >1s of patience between rotations, and a single
        # sweep can exhaust every key inside one congested rate-limit window.
        max_attempts = len(perms) * 2
        backoff_seconds = 1.0

        for offset in range(max_attempts):
            current_idx = (start_idx + offset) % len(perms)
            model_str, key_idx = perms[current_idx]

            try:
                client = await self._get_client_concurrent(model_str, key_idx)

                provider, _ = self._parse_model_string(model_str)
                async with AsyncExitStack() as stack:
                    if provider == "aicredits":
                        await stack.enter_async_context(self._aicredits_semaphore)
                    pacer = self._pacers.get(provider)
                    if pacer is not None:
                        await pacer.wait()
                    if structured_model is not None:
                        if provider == "opencode":
                            result = await self._ainvoke_structured_lenient(
                                client, messages, structured_model, config=config
                            )
                        else:
                            runnable = client.with_structured_output(structured_model, include_raw=True)
                            out = await runnable.ainvoke(messages, config=config)
                            if isinstance(out, dict):
                                self._record_usage(out.get("raw"), stage, model_str)
                                parsing_error = out.get("parsing_error")
                                parsed = out.get("parsed")
                                if parsing_error is not None or parsed is None:
                                    raise RuntimeError(f"Structured output parse failure: {parsing_error}")
                                result = parsed
                            else:
                                result = out
                    else:
                        result = await client.ainvoke(messages, config=config)
                        self._record_usage(result, stage, model_str)

                self._stage_cache.set(cache_key, result, structured_model)
                return result

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not (self._is_rate_limit_exception(exc) or self._is_transient_exception(exc)):
                    raise exc

                last_error = exc
                logger.warning(
                    f"Failover triggered on Stage {stage.name} "
                    f"(attempt {offset + 1}/{max_attempts}, backing off {backoff_seconds:.1f}s)."
                )

                # CRITICAL FIX: Lock briefly ONLY to advance the index safely under contention
                async with self._stage_locks[stage]:
                    if self._stage_indices[stage] % len(perms) == current_idx:
                        self._stage_indices[stage] = (current_idx + 1) % len(perms)

                await asyncio.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 8.0)
                continue

        if last_error:
            raise last_error
        raise RuntimeError(f"Model matrix failed to resolve channel path for: {stage.name}")

    def _sanitize_messages(self, messages: List[Any]) -> List[Any]:
        """Outbound PII boundary for every LLM call.

        Both public entry points (`ainvoke_prompt`, `astream_text`) route through
        here, so no provider path bypasses it. Redacts secrets, emails and phone
        numbers; deliberately leaves person names alone because textbook authors
        are task-essential query terms.

        Findings are logged by kind and count only - never the matched value - so
        the log cannot become a second copy of the secret.
        """
        from pii_guard import sanitize_for_outbound

        counts: Dict[str, int] = {}
        sanitized = []
        for m in messages:
            content = getattr(m, "content", None)
            if isinstance(content, str) and content:
                clean, findings = sanitize_for_outbound(content)
                for f in findings:
                    counts[f["kind"]] = counts.get(f["kind"], 0) + 1
                if clean != content:
                    sanitized.append(type(m)(content=clean, **{k: v for k, v in (getattr(m, "additional_kwargs", None) or {}).items()}))
                    continue
            sanitized.append(m)

        if counts:
            logger.warning(
                "PII guard redacted outbound content: %s",
                ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
            )
            if counts.get("secret"):
                logger.warning(
                    "A credential-like value was detected in a prompt and redacted. "
                    "If it was a real key it should be treated as compromised."
                )
        return sanitized

    async def ainvoke_prompt(self, stage: Stage, prompt: ChatPromptTemplate, payload: Dict[str, Any], structured_model: Optional[Type[Any]] = None, config: Optional[dict] = None) -> Any:
        messages = self._sanitize_messages(prompt.format_prompt(**payload).to_messages())
        return await self.ainvoke_stage(stage, messages, structured_model=structured_model, config=config)

    async def astream_text(
        self,
        stage: Stage,
        prompt: ChatPromptTemplate,
        payload: Dict[str, Any],
        config: Optional[dict] = None,
    ):
        """Streaming text invocation with the same rotation/backoff semantics
        as ainvoke_stage. Yields incremental content pieces; usage recorded on
        each streamed chunk's final message metadata when available."""
        messages = self._sanitize_messages(prompt.format_prompt(**payload).to_messages())

        perms = self._get_stage_permutations(stage)
        if not perms:
            raise RuntimeError(f"No executable configurations found for stage: {stage.name}")

        async with self._stage_locks[stage]:
            start_idx = self._stage_indices[stage] % len(perms)

        max_attempts = len(perms) * 2
        backoff_seconds = 1.0

        last_error: Optional[Exception] = None

        for offset in range(max_attempts):
            current_idx = (start_idx + offset) % len(perms)
            model_str, key_idx = perms[current_idx]

            try:
                client = await self._get_client_concurrent(model_str, key_idx)
                provider, _ = self._parse_model_string(model_str)
                emitted = False
                async with AsyncExitStack() as stack:
                    if provider == "aicredits":
                        await stack.enter_async_context(self._aicredits_semaphore)
                    pacer = self._pacers.get(provider)
                    if pacer is not None:
                        await pacer.wait()
                    async for chunk in client.astream(messages, config=config):
                        self._record_usage(chunk, stage, model_str)
                        piece = getattr(chunk, "content", "")
                        if isinstance(piece, list):
                            piece = "".join(
                                p.get("text", "") if isinstance(p, dict) else str(p) for p in piece
                            )
                        if piece:
                            emitted = True
                            yield piece
                if not emitted:
                    raise RuntimeError("Empty stream from provider")
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A stream that already yielded cannot be retried transparently.
                if not (self._is_rate_limit_exception(exc) or self._is_transient_exception(exc)):
                    raise exc

                last_error = exc
                logger.warning(
                    f"Stream failover triggered on Stage {stage.name} "
                    f"(attempt {offset + 1}/{max_attempts}, backing off {backoff_seconds:.1f}s, "
                    f"perms={len(perms)}, err={type(exc).__name__}: {exc})."
                )
                async with self._stage_locks[stage]:
                    if self._stage_indices[stage] % len(perms) == current_idx:
                        self._stage_indices[stage] = (current_idx + 1) % len(perms)

                await asyncio.sleep(backoff_seconds)
                # ponytail: single-key providers get len(perms)==1, so the "two sweeps"
                # are two retries of the SAME key - there is no rotation to fall back
                # on. A free-tier 40 RPM endpoint exhausts that in seconds, so back off
                # harder here instead of manufacturing the failure the sweep prevents.
                cap = 30.0 if len(perms) < 2 else 8.0
                backoff_seconds = min(backoff_seconds * 2, cap)
                continue

        if last_error:
            raise last_error
        raise RuntimeError(f"Model matrix failed to resolve channel path for streaming: {stage.name}")

    async def ainvoke_text(self, stage: Stage, prompt: ChatPromptTemplate, payload: Dict[str, Any], config: Optional[dict] = None) -> str:
        res = await self.ainvoke_prompt(stage, prompt, payload, config=config)
        return getattr(res, "content", str(res))
