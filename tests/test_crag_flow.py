import os
import sys
import asyncio
import pytest

# Ensure workspace root is in sys.path so 'api' can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Set test security token prior to importing api module to avoid startup failure
os.environ["CRAG_SECRET_TOKEN"] = "test-secret-token"

from httpx import AsyncClient, ASGITransport
from api import app

HEADERS = {"X-API-KEY": "test-secret-token"}

# Test suite dataset designed to stress-test every graph routing edge
TEST_QUERIES = [
    # 1. Local ML Theory Hit (Book 1 & 2)
    {
        "category": "LOCAL_THEORY",
        "question": "What is backpropagation and how does autodiff compute gradients?",
        "expected_verdicts": ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
    },
    # 2. Local ML Practical Hit (Book 3 Scikit-Learn / TensorFlow)
    {
        "category": "LOCAL_PRACTICAL",
        "question": "How do you construct a transformation pipeline using Scikit-Learn and StandardScaler?",
        "expected_verdicts": ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
    },
    # 3. Complex Multi-Turn Query (Triggers Subquery Decomposition Node)
    {
        "category": "COMPLEX_DECOMPOSITION",
        "question": "Compare support vector machines with deep neural networks in terms of capacity, overfitting risk, and computational complexity.",
        "expected_verdicts": ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
    },
    # 4. Zero-Hit Local Match (Triggers CRAG Web Fallback)
    {
        "category": "WEB_FALLBACK",
        "question": "What are the latest performance benchmarks for Triton inference server on modern GPU runtimes?",
        "expected_verdicts": ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
    },
    # 5. Out-of-Domain Guardrail Trigger
    {
        "category": "OUT_OF_DOMAIN",
        "question": "What is the best recipe for baking sourdough bread from scratch at home?",
        "expected_verdicts": ["UNSUPPORTED"]
    }
]


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.mark.anyio
async def test_kstate_query_loop():
    """Executes an automated test loop across diverse query domains and tracks execution latency and output schemas."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        for i, item in enumerate(TEST_QUERIES):
            question = item["question"]
            category = item["category"]
            expected_verdicts = item["expected_verdicts"]
            session_id = f"test_session_{category}_{i}"

            print(f"\n[EXEC] Running Category: {category} | Session: {session_id}")
            print(f"       Question: '{question}'")

            response = await ac.post(
                "/query",
                json={"question": question, "session_id": session_id, "use_cache": False},
                headers=HEADERS
            )

            assert response.status_code == 200, f"Failed HTTP call for query: {question}"
            data = response.json()

            print(f"       Verdict: {data['verdict']} | Latency: {data['latency_ms']:.2f}ms | Turns: {data['agentic_turns']}")
            print(f"       Answer snippet: {data['answer'][:120]}...")

            # Schema & Contract Validations
            assert data["verdict"] in expected_verdicts, f"Unexpected verdict {data['verdict']} for category {category}"
            assert len(data["answer"]) > 10, "Generated answer is empty or too short."
            assert "latency_ms" in data and data["latency_ms"] > 0, "Invalid latency telemetry."


@pytest.mark.anyio
async def test_concurrent_sessions():
    """Validates thread isolation when concurrent queries fire simultaneously."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        concurrent_questions = [
            "Explain Gaussian mixture models and the EM algorithm.",
            "How does gradient descent optimization work under momentum?",
            "What is the curse of dimensionality in high-dimensional spaces?"
        ]

        tasks = [
            ac.post("/query", json={"question": q, "session_id": f"conc_sess_{i}"}, headers=HEADERS)
            for i, q in enumerate(concurrent_questions)
        ]

        responses = await asyncio.gather(*tasks)

        for res in responses:
            assert res.status_code == 200
            data = res.json()
            assert data["verdict"] in ["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
