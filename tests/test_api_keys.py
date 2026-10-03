import os
import requests
from dotenv import load_dotenv

# Ensure we are loading .env relative to the project root
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(ROOT_DIR, ".env")

def check_endpoint(name: str, key_val: str, url: str, headers: dict) -> tuple[bool, str]:
    if not key_val:
        return False, "Not set in environment"
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            return True, "Success (200 OK)"
        else:
            try:
                err_msg = response.json()
            except Exception:
                err_msg = response.text
            # Truncate long error messages for readability
            err_msg_str = str(err_msg)
            if len(err_msg_str) > 120:
                err_msg_str = err_msg_str[:120] + "..."
            return False, f"Failed (status {response.status_code}): {err_msg_str}"
    except Exception as e:
        return False, f"Error: {e}"

def main():
    print(f"Loading environment from: {ENV_PATH}")
    if os.path.exists(ENV_PATH):
        load_dotenv(ENV_PATH)
    else:
        load_dotenv()
    
    # Define keys to test
    # format: display name, env var name, test url, headers generator function
    tests = [
        (
            "Groq API Key 1",
            "GROQ_API_KEY",
            "https://api.groq.com/openai/v1/models",
            lambda k: {"Authorization": f"Bearer {k}"}
        ),
        (
            "Groq API Key 2",
            "GROQ_API_KEY2",
            "https://api.groq.com/openai/v1/models",
            lambda k: {"Authorization": f"Bearer {k}"}
        ),
        (
            "Mistral API Key",
            "MISTRAL_API_KEY",
            "https://api.mistral.ai/v1/models",
            lambda k: {"Authorization": f"Bearer {k}"}
        ),
        (
            "NVIDIA API Key",
            "NVIDIA_API_KEY",
            "https://integrate.api.nvidia.com/v1/models",
            lambda k: {"Authorization": f"Bearer {k}"}
        ),
        (
            "Morph LLM API Key",
            "MORPH_API_KEY",
            "https://api.morphllm.com/v1/models",
            lambda k: {"Authorization": f"Bearer {k}"}
        ),
        (
            "Morph Cloud API Key",
            "MORPH_API_KEY",
            "https://cloud.morph.so/api/v1/models",
            lambda k: {"Authorization": f"Bearer {k}"}
        ),
        (
            "LangSmith API Key",
            "LANGCHAIN_API_KEY",
            "https://api.smith.langchain.com/api/v1/workspaces",
            lambda k: {"x-api-key": k}
        ),
    ]

    
    print("=" * 70)
    print("                      API KEY VERIFICATION")
    print("=" * 70)
    
    results = []
    for name, var_name, url, headers_fn in tests:
        key_val = os.getenv(var_name)
        if key_val:
            key_val = key_val.strip()
        # Never print any part of a credential. Previously this emitted
        # key[:8] + "..." + key[-4:], which puts real key material in CI logs.
        masked_key = "<set>" if key_val else "None"

        print(f"Testing {name:20} | {var_name:16} | {masked_key}")
        
        success, msg = check_endpoint(name, key_val, url, headers_fn(key_val))
        status_str = "[OK]    " if success else "[FAILED]"
        print(f"  Result: {status_str} - {msg}")
        print("-" * 70)
        results.append((name, var_name, success, msg))
        
    print("\nSummary of results:")
    for name, var_name, success, msg in results:
        status_str = "WORKING" if success else "NOT WORKING/MISSING"
        print(f" - {name} ({var_name}): {status_str}")
    print("=" * 70)

if __name__ == "__main__":
    main()
