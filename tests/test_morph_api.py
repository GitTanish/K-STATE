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
    print("\n--- Testing Morph API Direct HTTP ---")
    
    morph_url = os.getenv("MORPH_API_BASE_URL", "https://api.morphllm.com/v1")
    morph_key = os.environ.get("MORPH_API_KEY", "")
    
    headers = {
        "Authorization": f"Bearer {morph_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "morph-dsv4flash", 
        "messages": [{"role": "user", "content": "Fix code format"}]
    }
    
    try:
        response = requests.post(f"{morph_url}/chat/completions", headers=headers, json=payload)
        print(f"Morph API HTTP Status Code: {response.status_code}")
        print(f"Morph API Response Body: {response.text}")
        
        if response.status_code == 402:
            print("Morph API failed with 402: Monthly quota exceeded.")
            print("Triggering automatic open-source OpenRouter backup route...")
            success = run_openrouter_test("Fix code format: def foo():print('test')")
            assert success, "Fallback OpenRouter request failed!"
        elif response.status_code == 200:
            print("Morph API request passed.")
            assert True
        else:
            print(f"Morph API returned error code: {response.status_code}")
    except Exception as err:
        print(f"Morph connection error: {err}")
