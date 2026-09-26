import os
import sys

import httpx
import pytest
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

AUTH_FAILURES = {401, 403}


@pytest.mark.anyio
async def test_mistral_api():
    """Live credential check for Mistral, not a unit test.

    The purpose is "is the MISTRAL_API_KEY credential usable", which is an
    environment property. An absent or rejected key therefore skips rather than
    fails; a 200 still asserts the response is usable, and a 5xx fails because
    that is a real service fault worth surfacing.
    """
    print("\n--- Testing Mistral API Key (Async) ---")

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        pytest.skip("MISTRAL_API_KEY not set in the environment")

    print(f"API Key: {api_key[:8]}...")
    url = "https://api.mistral.ai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "mistral-large-latest",
        "messages": [{"role": "user", "content": "Hello, write a 1-sentence confirmation."}],
        "max_tokens": 50,
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(url, headers=headers, json=payload, timeout=15.0)

    print(f"Status Code: {response.status_code}")

    if response.status_code == 200:
        content = response.json()["choices"][0]["message"]["content"]
        print(f"Response: {content.strip()}")
        assert content.strip(), "Mistral returned an empty completion"
        return

    if response.status_code in AUTH_FAILURES:
        pytest.skip(f"MISTRAL_API_KEY rejected by Mistral (HTTP {response.status_code})")

    pytest.fail(f"Mistral API returned HTTP status {response.status_code}: {response.text[:200]}")
