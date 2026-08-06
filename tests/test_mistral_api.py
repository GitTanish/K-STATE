import os
import sys
import pytest
import httpx  # Changed from requests
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

@pytest.mark.anyio
async def test_mistral_api():
    print("\n--- Testing Mistral API Key (Async) ---")
    
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        pytest.fail("Missing MISTRAL_API_KEY in environment variables.")
        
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
    
    try:
        # Use an async client client to properly utilize anyio/asyncio
        async with httpx.AsyncClient() as client:
            response = await client.post(url, headers=headers, json=payload, timeout=15.0)
            
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            print(f"Response: {content.strip()}")
            assert True
        else:
            print(f"Mistral Error Details: {response.text}")
            pytest.fail(f"Mistral API returned HTTP status {response.status_code}")
            
    except Exception as err:
        print(f"Connection Exception: {err}")
        pytest.fail(f"Mistral API connection failed: {err}")
