import os
import sys
from unittest.mock import patch, MagicMock, AsyncMock
import pytest
import asyncio
from langchain_core.messages import AIMessage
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
