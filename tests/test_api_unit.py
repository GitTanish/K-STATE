import os
import sys
from unittest.mock import patch, MagicMock, AsyncMock
import pytest
from fastapi.testclient import TestClient

# Set secret token environment variable before importing api
os.environ["CRAG_SECRET_TOKEN"] = "test-secret-token"

# Ensure ROOT_DIR is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Mock heavy modules before graph and api loading
sys.modules["langchain_huggingface"] = MagicMock()
mock_embeddings_inst = MagicMock()
mock_load_vs = MagicMock(return_value=(MagicMock(), [], MagicMock()))

with patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=mock_embeddings_inst), \
     patch("retrieval.load_vector_store", mock_load_vs):
    import api
    from api import app

client = TestClient(app)

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "CRAG Async API Engine"

def test_verify_api_key_unauthorized():
    # Missing key
    response = client.post("/query", json={"question": "What is SGD?"})
    assert response.status_code == 401
    
    # Mismatched key
    response = client.post(
        "/query", 
        json={"question": "What is SGD?"}, 
        headers={"X-API-KEY": "wrong-secret"}
    )
    assert response.status_code == 401

def test_query_validation_error():
    # Question too short
    response = client.post(
        "/query", 
        json={"question": "ab"}, 
        headers={"X-API-KEY": "test-secret-token"}
    )
    assert response.status_code == 400
    assert "ClientRequestError" in response.json()["error"]

@patch("api.cache_manager")
def test_query_cached_hit(mock_cache):
    mock_cache.enabled = True
    cached_response = MagicMock(
        answer="cached answer",
        verdict="CORRECT",
        agentic_turns=1
    )
    mock_cache.get.return_value = cached_response
    
    response = client.post(
        "/query", 
        json={"question": "What is SGD?"}, 
        headers={"X-API-KEY": "test-secret-token"}
    )
    
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["answer"] == "cached answer"
    assert json_data["verdict"] == "CORRECT"
    assert json_data["cached"] is True

@patch("api.cache_manager")
@patch("api.crag_app.ainvoke")
def test_query_uncached_success(mock_ainvoke, mock_cache):
    mock_cache.enabled = False
    mock_ainvoke.return_value = {
        "answer": "freshly computed answer",
        "verdict": "CORRECT",
        "reason": "good documents found",
        "agentic_turns": 2,
        "total_tokens": 150
    }
    
    response = client.post(
        "/query", 
        json={"question": "What is SGD?"}, 
        headers={"X-API-KEY": "test-secret-token"}
    )
    
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["answer"] == "freshly computed answer"
    assert json_data["verdict"] == "CORRECT"
    assert json_data["cached"] is False
    # tokens_used is now measured as a router-level usage delta; the mocked
    # graph produces no provider usage, so the delta is zero.
    assert json_data["tokens_used"] == 0

@patch("api.crag_app.ainvoke")
def test_query_global_generic_exception(mock_ainvoke):
    # Simulate an unhandled exception in graph execution.
    # raise_server_exceptions=False lets the client receive the 500 response
    # instead of re-raising, matching real production behavior.
    mock_ainvoke.side_effect = Exception("System database crash!")
    safe_client = TestClient(app, raise_server_exceptions=False)

    response = safe_client.post(
        "/query",
        json={"question": "What is SGD?"},
        headers={"X-API-KEY": "test-secret-token"}
    )

    assert response.status_code == 500
    json_data = response.json()
    # Confirm error trace is masked from exposure
    assert json_data == {"error": "InternalServerError"}

def test_ui_not_included_in_public_build():
    # The console HTML is a local-only artifact; /ui must fail cleanly with a
    # 503 JSON payload, not 404/500 on a file that is not shipped.
    response = client.get("/ui")
    assert response.status_code == 503
    assert response.json()["detail"] == "UI not included in public build"

def test_query_stream_sse():
    with client.stream(
        "POST",
        "/query/stream",
        json={"question": "What is SGD?"},
        headers={"X-API-KEY": "test-secret-token"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
