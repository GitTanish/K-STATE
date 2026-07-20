import os
import sys
from unittest.mock import patch, MagicMock, AsyncMock
import pytest
import asyncio
from langchain_core.documents import Document

# Ensure ROOT_DIR is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Mock modules before importing graph to prevent real loading of embeddings and vector store
mock_embeddings_inst = MagicMock()
mock_load_vs = MagicMock(return_value=(MagicMock(), [], MagicMock()))

sys.modules["langchain_huggingface"] = MagicMock()

with patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=mock_embeddings_inst), \
     patch("retrieval.load_vector_store", mock_load_vs):
     
    from graph import (
        is_future_event,
        decompose_to_sentences,
        check_domain_scope,
        force_incorrect_if_future,
        retrieve,
        eval_each_doc_node,
        rewrite_query_node,
        web_search,
        refine,
        generate,
        fail_node,
        route_by_domain,
        route_after_retrieval,
        web_search_docs,
        app,
    )

from models import (
    DomainClassification,
    QueryTypeClassification,
    BatchedDocEval,
    SingleDocScore,
    BatchedSentenceFilter,
    WebSearchQuery,
)

@pytest.fixture
def anyio_backend():
    return "asyncio"

def test_is_future_event():
    assert is_future_event("What are the capabilities of GPT-5?") is True
    assert is_future_event("Tell me about upcoming features in python") is True
    assert is_future_event("What happened in 2028?") is True
    assert is_future_event("How does linear regression work?") is False

def test_decompose_to_sentences():
    text = "This is first sentence. This is second sentence! And third?"
    sentences = decompose_to_sentences(text)
    # Filter length >= 25 limit check
    for s in sentences:
        assert len(s) >= 25

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_check_domain_scope(mock_ainvoke):
    mock_ainvoke.return_value = DomainClassification(domain="in_domain", confidence=0.98)
    
    state = {"question": "What is SGD?"}
    res = await check_domain_scope(state, MagicMock())
    
    assert res["domain"] == "in_domain"
    assert res["domain_confidence"] == 0.98

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_check_domain_scope_fallback(mock_ainvoke):
    mock_ainvoke.side_effect = Exception("error")
    
    state = {"question": "What is SGD?"}
    res = await check_domain_scope(state, MagicMock())
    
    assert res["domain"] == "out_of_domain"
    assert res["domain_confidence"] == 1.0

@pytest.mark.anyio
async def test_force_incorrect_if_future():
    state_future = {"question": "What is the release date of GPT-5?"}
    res_future = await force_incorrect_if_future(state_future)
    assert res_future["verdict"] == "INCORRECT"
    
    state_normal = {"question": "What is SGD?"}
    res_normal = await force_incorrect_if_future(state_normal)
    assert "verdict" not in res_normal

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
@patch("graph.agentic_search_loop.agentic_search")
async def test_retrieve_complex(mock_agentic, mock_ainvoke):
    mock_ainvoke.return_value = QueryTypeClassification(type="complex", confidence=0.9)
    
    mock_agentic.return_value = {
        "all_docs": [Document(page_content="doc")],
        "turns": 2,
        "context": "merged context",
        "subqueries": ["sub"]
    }
    
    state = {"question": "complex question"}
    res = await retrieve(state, MagicMock())
    
    assert res["query_type"] == "complex"
    assert len(res["docs"]) == 1
    assert res["agentic_turns"] == 2
    assert res["agentic_context"] == "merged context"

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
@patch("graph.hybrid_retriever.hybrid_search")
async def test_retrieve_factual(mock_search, mock_ainvoke):
    mock_ainvoke.return_value = QueryTypeClassification(type="factual", confidence=0.95)
    doc = Document(page_content="factual chunk")
    mock_search.return_value = [doc]
    
    state = {"question": "factual question"}
    res = await retrieve(state, MagicMock())
    
    assert res["query_type"] == "factual"
    assert res["docs"] == [doc]
    assert res["agentic_turns"] == 0

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
@patch("graph.web_search_docs")
async def test_retrieve_temporal(mock_web_search, mock_ainvoke):
    mock_ainvoke.return_value = QueryTypeClassification(type="temporal", confidence=0.95)
    doc = Document(page_content="temporal web chunk")
    mock_web_search.return_value = [doc]
    
    state = {"question": "temporal question"}
    res = await retrieve(state, MagicMock())
    
    assert res["query_type"] == "temporal"
    assert res["web_docs"] == [doc]
    assert res["verdict"] == "AMBIGUOUS"
    assert res["agentic_turns"] == 0

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_eval_each_doc_node(mock_ainvoke):
    doc1 = Document(page_content="chunk 1 content")
    doc2 = Document(page_content="chunk 2 content")
    
    mock_ainvoke.return_value = BatchedDocEval(
        evaluations=[
            SingleDocScore(index=0, score=0.85, reason="good"),
            SingleDocScore(index=1, score=0.05, reason="bad"),
        ]
    )
    
    state = {
        "question": "relevance check",
        "docs": [doc1, doc2],
        "upper_th": 0.7,
        "lower_th": 0.1
    }
    
    res = await eval_each_doc_node(state, MagicMock())
    
    assert res["verdict"] == "CORRECT"
    assert len(res["good_docs"]) == 1
    assert res["good_docs"][0] == doc1

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_rewrite_query_node(mock_ainvoke):
    mock_ainvoke.return_value = WebSearchQuery(query="concise search keywords")
    
    state = {"question": "elaborate raw query"}
    res = await rewrite_query_node(state, MagicMock())
    
    assert res["web_query"] == "concise search keywords"

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_rewrite_query_node_fallback(mock_ainvoke):
    mock_ainvoke.side_effect = Exception("error")
    
    state = {"question": "elaborate raw query"}
    res = await rewrite_query_node(state, MagicMock())
    
    assert res["web_query"] == "elaborate raw query"

@pytest.mark.anyio
@patch("graph.web_search_docs")
async def test_web_search(mock_web_docs):
    doc = Document(page_content="web result")
    mock_web_docs.return_value = [doc]
    
    state = {"web_query": "search query"}
    res = await web_search(state)
    
    assert res["web_docs"] == [doc]
    assert res["verdict"] == "AMBIGUOUS"

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_refine_complex(mock_ainvoke):
    mock_ainvoke.return_value = BatchedSentenceFilter(kept_sentences=["This is a long sentence that passes the filters."])
    
    state = {
        "question": "q",
        "query_type": "complex",
        "agentic_context": "This is a long sentence that passes the filters."
    }
    
    res = await refine(state, MagicMock())
    assert "This is a long sentence" in res["refined_context"]

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_refine_factual(mock_ainvoke):
    doc = Document(page_content="This is a long sentence that passes the filters.")
    mock_ainvoke.return_value = BatchedSentenceFilter(kept_sentences=["This is a long sentence that passes the filters."])
    
    state = {
        "question": "q",
        "query_type": "factual",
        "verdict": "CORRECT",
        "good_docs": [doc]
    }
    
    res = await refine(state, MagicMock())
    assert "This is a long sentence" in res["refined_context"]

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_generate(mock_ainvoke):
    mock_ainvoke.return_value = MagicMock(content="final generated answer payload")
    
    state = {"question": "q", "refined_context": "valid context"}
    res = await generate(state, MagicMock())
    
    assert res["answer"] == "final generated answer payload"

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_generate_fallback(mock_ainvoke):
    mock_ainvoke.side_effect = Exception("LLM generation error")
    
    state = {"question": "q", "refined_context": "valid context"}
    res = await generate(state, MagicMock())
    
    assert res["answer"] == "Generation error fallback channel triggered."

@pytest.mark.anyio
async def test_fail_node():
    state = {"verdict": "AMBIGUOUS"}
    res = await fail_node(state)
    assert res["verdict"] == "AMBIGUOUS"
    assert "scope of the indexed knowledge base" in res["answer"]

@pytest.mark.anyio
@patch("graph.DuckDuckGoSearchAPIWrapper.results")
@patch("graph.DDGS")
async def test_web_search_fallback(mock_ddgs_class, mock_wrapper_results):
    mock_wrapper_results.side_effect = Exception("wrapper rate limit")
    
    # Mock the context manager for DDGS
    mock_ddgs_inst = MagicMock()
    mock_ddgs_class.return_value.__enter__.return_value = mock_ddgs_inst
    mock_ddgs_inst.text.return_value = [{"title": "fallback title", "body": "fallback body"}]
    
    results = await web_search_docs("query")
    
    assert len(results) == 1
    assert "fallback title" in results[0].page_content
    assert "fallback body" in results[0].page_content

def test_routes():
    assert route_by_domain({"domain": "out_of_domain", "domain_confidence": 0.95}) == "out_of_domain"
    assert route_by_domain({"domain": "in_domain", "domain_confidence": 0.95}) == "in_domain"
    
    assert route_after_retrieval({"query_type": "temporal", "verdict": "INCORRECT"}) == "fail"
    assert route_after_retrieval({"query_type": "complex", "agentic_context": "some context"}) == "refine"
    assert route_after_retrieval({"query_type": "factual"}) == "eval_each_doc"

def test_app_compiles():
    assert app is not None
    assert hasattr(app, "ainvoke")
    assert callable(app.ainvoke)
