import os
import sys
from unittest.mock import patch, MagicMock, AsyncMock
import pytest
import asyncio
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
import openai

# Ensure ROOT_DIR is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from model_router import ModelRouter
from policy import Stage, WORKFLOW_POLICY

@pytest.fixture(autouse=True)
def clean_env():
    # Clear env variables that might affect keys
    original_env = os.environ.copy()
    for key in list(os.environ.keys()):
        if "KEY" in key or "POOL" in key:
            del os.environ[key]
    yield
    os.environ.clear()
    os.environ.update(original_env)

def test_parse_model_string():
    router = ModelRouter()
    # Default fallback delimiter
    assert router._parse_model_string("llama-3.1") == ("groq", "llama-3.1")
    # Standard format
    assert router._parse_model_string("groq:llama-3.1") == ("groq", "llama-3.1")
    assert router._parse_model_string("mistral:mistral-large") == ("mistralai", "mistral-large")
    assert router._parse_model_string("nvidia:llama-3") == ("nvidia", "llama-3")
    assert router._parse_model_string("morph/morph-model") == ("morph", "morph-model")
    assert router._parse_model_string("aicredits:openai/gpt-4o") == ("aicredits", "openai/gpt-4o")

def test_extract_keys_comma_separated():
    os.environ["GROQ_API_KEYS"] = "key1,key2, key3 "
    router = ModelRouter()
    assert router._provider_keys["groq"] == ["key1", "key2", "key3"]

def test_extract_keys_numbered():
    os.environ["GROQ_API_KEY"] = "key1"
    os.environ["GROQ_API_KEY2"] = "key2"
    os.environ["GROQ_API_KEY3"] = "key3"
    router = ModelRouter()
    assert router._provider_keys["groq"] == ["key1", "key2", "key3"]

def test_extract_keys_single():
    os.environ["GROQ_API_KEY"] = "single-key"
    router = ModelRouter()
    assert router._provider_keys["groq"] == ["single-key"]

def test_get_stage_permutations_rotation():
    os.environ["GROQ_API_KEY"] = "key1"
    os.environ["GROQ_API_KEY2"] = "key2"
    router = ModelRouter()

    # Key rotation is a Groq capability (GROQ_API_KEY + GROQ_API_KEY2). The stage
    # default is now aicredits:openai/gpt-4o-mini, which has a single key, so this
    # test pins the policy to groq explicitly instead of inheriting the default.
    original = WORKFLOW_POLICY[Stage.INTENT]
    WORKFLOW_POLICY[Stage.INTENT] = "groq:llama-3.1-8b-instant"
    try:
        # With 2 keys, we should get 2 permutations
        expected_model = WORKFLOW_POLICY[Stage.INTENT]
        perms = router._get_stage_permutations(Stage.INTENT)
        assert len(perms) == 2
        assert perms[0] == (expected_model, 0)
        assert perms[1] == (expected_model, 1)
        assert router._stage_indices[Stage.INTENT] == 0
    finally:
        WORKFLOW_POLICY[Stage.INTENT] = original

@patch("model_router.init_chat_model")
def test_build_client(mock_init_chat):
    os.environ["NVIDIA_API_KEY"] = "nv-key"
    os.environ["MORPH_API_KEY"] = "morph-key"
    os.environ["OPENAI_API_KEY"] = "aicredits-key"
    os.environ["OPENAI_BASE_URL"] = "https://api.aicredits.in/v1"
    router = ModelRouter()
    
    # Test client creation for nvidia
    async def run_nvidia():
        return await router._get_client_concurrent("nvidia:llama-3", 0)
    asyncio.run(run_nvidia())
    mock_init_chat.assert_any_call(
        model="llama-3",
        model_provider="openai",
        api_key="nv-key",
        base_url="https://integrate.api.nvidia.com/v1",
        temperature=0.0,        max_retries=0,        max_tokens=2048        )

    # Test client creation for morph
    async def run_morph():
        return await router._get_client_concurrent("morph:morph-model", 0)
    asyncio.run(run_morph())
    mock_init_chat.assert_any_call(
        model="morph-model",
        model_provider="openai",
        api_key="morph-key",
        base_url="https://api.morphllm.com/v1",
        temperature=0.0,        max_retries=0,        max_tokens=2048        )

    async def run_aicredits():
        return await router._get_client_concurrent("aicredits:openai/gpt-4o", 0)
    asyncio.run(run_aicredits())
    mock_init_chat.assert_any_call(
        model="openai/gpt-4o",
        model_provider="openai",
        api_key="aicredits-key",
        base_url="https://api.aicredits.in/v1",
        temperature=0.0,        max_retries=0,        max_tokens=2048        )

    async def run_gemini():
        return await router._get_client_concurrent("aicredits:google/gemini-2.5-flash-lite-preview", 0)
    asyncio.run(run_gemini())
    mock_init_chat.assert_any_call(
        model="google/gemini-2.5-flash-lite-preview",
        model_provider="openai",
        api_key="aicredits-key",
        base_url="https://api.aicredits.in/v1",
        temperature=0.0,        max_retries=0,        max_tokens=2048        )

    # Test client creation for standard groq
    async def run_groq():
        return await router._get_client_concurrent("groq:llama-3.1", 0)
    asyncio.run(run_groq())
    mock_init_chat.assert_any_call(
        model="llama-3.1",
        model_provider="groq",
        api_key=None,
        temperature=0.0,        max_retries=0,        max_tokens=2048        )

@patch("model_router.init_chat_model")
def test_client_caching_and_lru(mock_init_chat):
    router = ModelRouter(max_cached_clients=2)
    
    async def run_test():
        # Call same key twice
        c1 = await router._get_client_concurrent("groq:llama-3.1", 0)
        c2 = await router._get_client_concurrent("groq:llama-3.1", 0)
        assert c1 is c2
        assert mock_init_chat.call_count == 1
        
        # Add client 2 and client 3 to breach max_cached_clients=2
        c3 = await router._get_client_concurrent("groq:llama-3.2", 0)
        c4 = await router._get_client_concurrent("groq:llama-3.3", 0)
        
        # Verify caching size limits
        assert len(router._clients) == 2
        # The oldest entry (groq:llama-3.1, 0) should be evicted
        assert ("groq:llama-3.1", 0) not in router._clients
        
    asyncio.run(run_test())

@patch("model_router.init_chat_model")
def test_retry_failover_logic(mock_init_chat):
    os.environ["GROQ_API_KEY"] = "key1"
    os.environ["GROQ_API_KEY2"] = "key2"
    router = ModelRouter()
    
    # Stage.INTENT maps to "groq:llama-3.1-8b-instant"
    # We have 2 keys -> 2 permutations: (groq:..., 0) and (groq:..., 1)
    # Pinned explicitly: the stage default is now aicredits 4o-mini (single key),
    # so failover across two keys only exists on the groq path.
    original = WORKFLOW_POLICY[Stage.INTENT]
    WORKFLOW_POLICY[Stage.INTENT] = "groq:llama-3.1-8b-instant"
    mock_client_1 = MagicMock()
    mock_client_2 = MagicMock()
    
    # ainvoke returns coroutines or we mock them using AsyncMock
    mock_client_1.ainvoke = AsyncMock(side_effect=openai.RateLimitError(message="429 Limit", response=MagicMock(), body=None))
    mock_client_2.ainvoke = AsyncMock(return_value=AIMessage(content="success-payload"))
    
    mock_init_chat.side_effect = [mock_client_1, mock_client_2]
    
    async def run_test():
        with patch("asyncio.sleep") as mock_async_sleep:
            response = await router.ainvoke_stage(Stage.INTENT, [])
            
            # Verify both are called
            mock_client_1.ainvoke.assert_called_once()
            mock_client_2.ainvoke.assert_called_once()
            
            assert response.content == "success-payload"
            # Verify stage index mutated
            assert router._stage_indices[Stage.INTENT] == 1
            mock_async_sleep.assert_called_once_with(1.0)

            
    asyncio.run(run_test())

@patch("model_router.init_chat_model")
def test_non_retryable_errors(mock_init_chat):
    router = ModelRouter()
    mock_client = MagicMock()
    mock_client.ainvoke = AsyncMock(side_effect=ValueError("Pydantic validation error"))
    mock_init_chat.return_value = mock_client
    
    async def run_test():
        with pytest.raises(ValueError, match="Pydantic validation error"):
            await router.ainvoke_stage(Stage.INTENT, [])
            
    asyncio.run(run_test())
    assert router._stage_indices[Stage.INTENT] == 0

@patch("model_router.init_chat_model")
def test_structured_output(mock_init_chat):
    router = ModelRouter()
    mock_client = MagicMock()
    mock_structured = MagicMock()
    raw_msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    )
    mock_structured.ainvoke = AsyncMock(
        return_value={"raw": raw_msg, "parsed": "structured-res", "parsing_error": None}
    )
    mock_client.with_structured_output.return_value = mock_structured
    mock_init_chat.return_value = mock_client

    class DummyOutput:
        pass

    async def run_test():
        res = await router.ainvoke_stage(Stage.INTENT, [], structured_model=DummyOutput)
        assert res == "structured-res"
        mock_client.with_structured_output.assert_called_once_with(DummyOutput, include_raw=True)
        mock_structured.ainvoke.assert_called_once()
        # Token accounting captured from the raw provider message
        assert router.usage_snapshot()["total"] == 15

    asyncio.run(run_test())

@patch("model_router.init_chat_model")
def test_structured_output_parse_failure_raises(mock_init_chat):
    router = ModelRouter()
    mock_client = MagicMock()
    mock_structured = MagicMock()
    mock_structured.ainvoke = AsyncMock(
        return_value={"raw": AIMessage(content="junk"), "parsed": None,
                      "parsing_error": "bad json"}
    )
    mock_client.with_structured_output.return_value = mock_structured
    mock_init_chat.return_value = mock_client

    class DummyOutput:
        pass

    async def run_test():
        with pytest.raises(RuntimeError, match="parse failure"):
            await router.ainvoke_stage(Stage.INTENT, [], structured_model=DummyOutput)

    asyncio.run(run_test())


def _failing_stream():
    """Point Stage.INTENT at groq with a single key."""
    WORKFLOW_POLICY[Stage.INTENT] = "groq:llama-3.1-8b-instant"
    os.environ["GROQ_API_KEY"] = "only-key"


def _rate_limit_client():
    client = MagicMock()

    async def boom(*args, **kwargs):
        raise openai.RateLimitError(message="429 Too Many Requests",
                                    response=MagicMock(), body=None)
        yield  # pragma: no cover - generator marker

    client.astream = boom
    return client


_PROMPT = ChatPromptTemplate.from_messages([("human", "{q}")])


@patch("model_router.init_chat_model")
def test_stream_exhaustion_reraises_real_error(mock_init_chat):
    """A 429 on every stream attempt must surface as a 429.

    Regression: astream_text used to discard last_error and raise a generic
    "Model matrix failed to resolve channel path", which hid provider outages
    behind an unresolvable-routing message. Observed on a real NIM run where 9/50
    cases saved the error-stub string with no diagnosable cause.
    """
    router = ModelRouter()
    _failing_stream()
    mock_init_chat.return_value = _rate_limit_client()

    async def run_test():
        with patch("asyncio.sleep"):
            with pytest.raises(openai.RateLimitError):
                async for _ in router.astream_text(Stage.INTENT, _PROMPT, {"q": "hi"}):
                    pass

    try:
        asyncio.run(run_test())
    finally:
        WORKFLOW_POLICY[Stage.INTENT] = "aicredits:openai/gpt-4o-mini"


@patch("model_router.init_chat_model")
def test_stream_single_key_uses_longer_backoff(mock_init_chat):
    """One key means len(perms)==1, so there is no rotation to fall back on."""
    router = ModelRouter()
    _failing_stream()
    mock_init_chat.return_value = _rate_limit_client()
    assert len(router._get_stage_permutations(Stage.INTENT)) == 1

    async def run_test():
        with patch("asyncio.sleep") as mock_sleep:
            with pytest.raises(openai.RateLimitError):
                async for _ in router.astream_text(Stage.INTENT, _PROMPT, {"q": "hi"}):
                    pass
            return [c.args[0] for c in mock_sleep.call_args_list]

    try:
        waits = asyncio.run(run_test())
    finally:
        WORKFLOW_POLICY[Stage.INTENT] = "aicredits:openai/gpt-4o-mini"

    assert waits == [1.0, 2.0]  # only 2 attempts exist, so the cap is moot here
    assert all(w <= 30.0 for w in waits)


def test_parse_rpm_map():
    from model_router import _parse_rpm_map
    assert _parse_rpm_map("nvidia=30") == {"nvidia": 30.0}
    assert _parse_rpm_map("nvidia=30, groq=60") == {"nvidia": 30.0, "groq": 60.0}
    assert _parse_rpm_map("NVIDIA=30") == {"nvidia": 30.0}
    # ponytail: malformed entries are dropped, never raised - a typo in an env var
    # must not take down the router at import time.
    assert _parse_rpm_map("nvidia=abc") == {}
    assert _parse_rpm_map("nvidia=0") == {}
    assert _parse_rpm_map("garbage") == {}
    assert _parse_rpm_map("") == {}


def test_pacer_enforces_minimum_interval():
    """3 requests at 60 RPM must span >= 2 intervals (~2s), not fire together."""
    from model_router import _Pacer

    async def run_test():
        pacer = _Pacer(60)
        loop = asyncio.get_running_loop()
        start = loop.time()
        for _ in range(3):
            await pacer.wait()
        return loop.time() - start

    elapsed = asyncio.run(run_test())
    assert elapsed >= 1.9, f"pacer allowed 3 calls in {elapsed:.2f}s, expected >=2.0s"


def test_pacer_zero_rpm_is_noop():
    from model_router import _Pacer

    async def run_test():
        pacer = _Pacer(0)
        loop = asyncio.get_running_loop()
        start = loop.time()
        for _ in range(5):
            await pacer.wait()
        return loop.time() - start

    assert asyncio.run(run_test()) < 0.05


def test_router_applies_pacer_for_configured_provider_only():
    """nvidia is paced; groq (unlisted) is not."""
    os.environ["NVIDIA_API_KEY"] = "nim-key"
    os.environ["GROQ_API_KEY"] = "groq-key"
    router = ModelRouter()
    assert "nvidia" in router._pacers
    assert "groq" not in router._pacers


@patch("model_router.init_chat_model")
def test_pacing_prevents_repeated_429s(mock_init_chat):
    """The production failure mode, end to end.

    Two keys, a provider that 429s only when calls arrive faster than the
    ceiling, and four concurrent FINAL streams. Without pacing all four collide
    and some 429; with pacing they are spaced and every one succeeds.
    """
    from model_router import _Pacer

    os.environ["NVIDIA_API_KEY"] = "k1"
    os.environ["NVIDIA_API_KEY2"] = "k2"
    WORKFLOW_POLICY[Stage.FINAL] = "nvidia/some-model"
    router = ModelRouter()
    router._pacers = {"nvidia": _Pacer(120)}  # 0.5s interval, fast for the test

    clock = {"last": 0.0}
    calls = []

    mock_client = MagicMock()

    async def stream(messages, config=None):
        now = asyncio.get_running_loop().time()
        gap = now - clock["last"]
        calls.append(gap)
        clock["last"] = now
        if gap < 0.45:  # faster than the ceiling -> provider refuses
            raise openai.RateLimitError(message="429 Too Many Requests",
                                        response=MagicMock(), body=None)
        yield AIMessage(content="ok")
        yield AIMessage(content="")

    mock_client.astream = stream
    mock_init_chat.return_value = mock_client

    async def run_test():
        async def one(i):
            out = []
            async for piece in router.astream_text(Stage.FINAL, _PROMPT, {"q": f"q{i}"}):
                if piece:
                    out.append(piece)
            return "".join(out)

        return await asyncio.gather(*(one(i) for i in range(4)))

    # No sleep patching: _Pacer.wait calls asyncio.sleep, so patching it would
    # neuter the very interval this test exists to verify. If pacing works, all
    # four succeed on the first attempt and the backoff path never runs.
    try:
        results = asyncio.run(run_test())
    finally:
        WORKFLOW_POLICY[Stage.FINAL] = "aicredits:openai/gpt-4o-mini"

    assert all(r == "ok" for r in results), f"pacing failed to prevent 429s: {results}"
    assert len(calls) == 4, f"expected 4 paced attempts, got {len(calls)}"
