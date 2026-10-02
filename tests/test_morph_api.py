import os
import sys
import pytest
import requests
from dotenv import load_dotenv

load_dotenv()

# Add workspace root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def run_openrouter_test(prompt: str) -> bool:
    """Sends a standard HTTP POST request to OpenRouter using native requests."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    
    if not api_key:
        print("Missing OPENROUTER_API_KEY in environment variables.")
        return False
        
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "openrouter/free", 
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    
    print(f"\n--- Routing request to OpenRouter Free Gateway ---")
    response = requests.post(url, headers=headers, json=payload)
    
    if response.status_code != 200:
        print(f"OpenRouter Error Status: {response.status_code}")
        print(f"Details: {response.text}")
        return False
        
    data = response.json()
    model_used = data.get("model", "Unknown Free Model")
    content = data["choices"][0]["message"]["content"]
    
    print(f"Successfully processed by: {model_used}")
    print(f"Response snippet: {content[:60]}...")
    return True


@pytest.mark.anyio
async def test_morph_direct_http():
    """Live smoke check against the Morph endpoint.

    Skips unless MORPH_API_KEY is set, so an ordinary unit-test run makes no
    network call. Previously this ran unconditionally with an empty key, had no
    request timeout, and swallowed every non-200 status and every exception, so
    it could never fail while still making a live call to a third-party host.
    """
    morph_key = os.environ.get("MORPH_API_KEY", "").strip()
    if not morph_key:
        pytest.skip("MORPH_API_KEY not set in the environment")
    if not os.getenv("RUN_LIVE_API_TESTS"):
        pytest.skip("set RUN_LIVE_API_TESTS=1 to make live provider calls")

    morph_url = os.getenv("MORPH_API_BASE_URL", "https://api.morphllm.com/v1")

    headers = {
        "Authorization": f"Bearer {morph_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "morph-dsv4flash",
        "messages": [{"role": "user", "content": "Fix code format"}]
    }

    response = requests.post(
        f"{morph_url}/chat/completions",
        headers=headers,
        json=payload,
        timeout=30,
    )
    if response.status_code == 200:
        return
    if response.status_code == 402:
        pytest.fail(
            "Morph API quota exhausted (402). The OpenRouter fallback is a "
            "paid call and must be exercised deliberately, not from the suite: "
            "run python tests/test_morph_api.py with RUN_LIVE_API_TESTS=1."
        )
    pytest.fail(f"Morph API returned unexpected status {response.status_code}: {response.text[:200]}")
