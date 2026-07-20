import os
import sys
from unittest.mock import patch, MagicMock
import pytest
from langchain_core.messages import AIMessage

# Ensure ROOT_DIR is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from model_router import ModelRouter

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

def test_init_raises_on_empty_pool():
    with pytest.raises(ValueError):
        ModelRouter(())

def test_parse_model_string():
    router = ModelRouter(("groq:llama-3.1",))
    # Default fallback delimiter
    assert router._parse_model_string("llama-3.1") == ("groq", "llama-3.1")
    # Standard format
    assert router._parse_model_string("groq:llama-3.1") == ("groq", "llama-3.1")
    assert router._parse_model_string("mistral:mistral-large") == ("mistralai", "mistral-large")
    assert router._parse_model_string("nvidia:llama-3") == ("nvidia", "llama-3")
    assert router._parse_model_string("morph/morph-model") == ("morph", "morph-model")

def test_extract_keys_comma_separated():
    os.environ["GROQ_API_KEYS"] = "key1,key2, key3 "
    router = ModelRouter(("groq:llama-3.1",))
    assert router._provider_keys["groq"] == ["key1", "key2", "key3"]

def test_extract_keys_numbered():
    os.environ["GROQ_API_KEY"] = "key1"
    os.environ["GROQ_API_KEY2"] = "key2"
    os.environ["GROQ_API_KEY3"] = "key3"
    router = ModelRouter(("groq:llama-3.1",))
    assert router._provider_keys["groq"] == ["key1", "key2", "key3"]

def test_extract_keys_single():
    os.environ["GROQ_API_KEY"] = "single-key"
    router = ModelRouter(("groq:llama-3.1",))
    assert router._provider_keys["groq"] == ["single-key"]

def test_get_permutations_rotation():
    os.environ["GROQ_API_KEY"] = "key1"
    os.environ["GROQ_API_KEY2"] = "key2"
    router = ModelRouter(("groq:model-a", "groq:model-b"))
    
    # Total combinations: 2 models * 2 keys = 4 permutations
    perms = router._get_permutations()
    assert len(perms) == 4
    assert perms[0] == ("groq:model-a", 0)
    assert perms[1] == ("groq:model-a", 1)
    assert perms[2] == ("groq:model-b", 0)
    assert perms[3] == ("groq:model-b", 1)
    assert router._index == 0

@patch("model_router.init_chat_model")
def test_build_client(mock_init_chat):
    os.environ["NVIDIA_API_KEY"] = "nv-key"
    os.environ["MORPH_API_KEY"] = "morph-key"
    router = ModelRouter(("nvidia:llama-3", "morph:morph-model", "groq:llama-3.1"))
    
    # Test client creation for nvidia
    router._get_client("nvidia:llama-3", 0)
    mock_init_chat.assert_any_call(
        model="llama-3",
        model_provider="openai",
        api_key="nv-key",
        base_url="https://integrate.api.nvidia.com/v1",
        temperature=0.0,
        max_retries=0
    )

    # Test client creation for morph
    router._get_client("morph:morph-model", 0)
    mock_init_chat.assert_any_call(
        model="morph-model",
        model_provider="openai",
        api_key="morph-key",
        base_url="https://api.morphllm.com/v1",
        temperature=0.0,
        max_retries=0
    )

    # Test client creation for standard groq
    router._get_client("groq:llama-3.1", 0)
    mock_init_chat.assert_any_call(
        model="llama-3.1",
        model_provider="groq",
        api_key=None,
        temperature=0.0,
        max_retries=0
    )

@patch("model_router.init_chat_model")
def test_client_caching(mock_init_chat):
    router = ModelRouter(("groq:llama-3.1",))
    
    # Call twice
    client1 = router._get_client("groq:llama-3.1", 0)
    client2 = router._get_client("groq:llama-3.1", 0)
    
    # Assert init_chat_model called only once
    mock_init_chat.assert_called_once()
    assert client1 is client2

@patch("model_router.init_chat_model")
def test_retry_failover_logic(mock_init_chat):
    os.environ["GROQ_API_KEY"] = "key1"
    os.environ["GROQ_API_KEY2"] = "key2"
    router = ModelRouter(("groq:llama-3.1",))
    
    # We have 2 keys -> 2 permutations: (groq:llama-3.1, 0) and (groq:llama-3.1, 1)
    mock_client_1 = MagicMock()
    mock_client_2 = MagicMock()
    
    # Set side effect for the first client invoke to raise 429
    mock_client_1.invoke.side_effect = Exception("429")
    # Second client succeeds and returns a response
    mock_client_2.invoke.return_value = AIMessage(content="success-payload")
    
    # Configure mock_init_chat to return mock_client_1 first, then mock_client_2
    mock_init_chat.side_effect = [mock_client_1, mock_client_2]
    
    # We patch time.sleep inside model_router to avoid waiting 1 second during testing
    with patch("model_router.time.sleep") as mock_sleep:
        response = router.invoke_messages([])
        
        # Verify second client was called
        mock_client_1.invoke.assert_called_once()
        mock_client_2.invoke.assert_called_once()
        
        # Verify response returned
        assert response.content == "success-payload"
        
        # Verify index rotates to next permutation
        # Under the hood: index starts at 0, fails on 0, rotates self._index to (0 + 1) % 2 = 1.
        assert router._index == 1
        mock_sleep.assert_called_once_with(1.0)

@patch("model_router.init_chat_model")
def test_non_retryable_errors(mock_init_chat):
    router = ModelRouter(("groq:llama-3.1",))
    mock_client = MagicMock()
    mock_client.invoke.side_effect = Exception("Pydantic validation error")
    mock_init_chat.return_value = mock_client
    
    # Should immediately raise without retrying/rotating
    with pytest.raises(Exception, match="Pydantic validation error"):
        router.invoke_messages([])
    
    assert router._index == 0

@patch("model_router.init_chat_model")
def test_structured_output(mock_init_chat):
    router = ModelRouter(("groq:llama-3.1",))
    mock_client = MagicMock()
    mock_structured = MagicMock()
    mock_client.with_structured_output.return_value = mock_structured
    mock_init_chat.return_value = mock_client
    
    # Dummy structure class
    class DummyOutput:
        pass
        
    router.invoke_messages([], structured_model=DummyOutput)
    
    # Verify with_structured_output is called and its result is invoked
    mock_client.with_structured_output.assert_called_once_with(DummyOutput)
    mock_structured.invoke.assert_called_once()

