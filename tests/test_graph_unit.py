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
        decompose_to_sentences,
        check_domain_scope,
        retrieve,
        eval_each_doc_node,
        rewrite_query_node,
        web_search,
        refine,
        generate,
        fail_node,
        route_by_domain,
        route_by_retrieval_quality,
        route_agentic_turn,
        route_by_evaluation_verdict,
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

def test_decompose_to_sentences():
    text = "This is first sentence. This is second sentence! And third?"
    sentences = decompose_to_sentences(text)
    # Filter length >= 25 limit check
    for s in sentences:
        assert len(s) >= 25

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_check_domain_scope(mock_ainvoke):
    mock_ainvoke.return_value = DomainClassification(domain="AI_THEORY", confidence=0.98)
    
    state = {"question": "What is SGD?"}
    res = await check_domain_scope(state, MagicMock())
    
    assert res["domain"] == "AI_THEORY"
    assert res["domain_confidence"] == 0.98

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_check_domain_scope_fallback(mock_ainvoke):
    mock_ainvoke.side_effect = Exception("error")
    
    state = {"question": "What is SGD?"}
    res = await check_domain_scope(state, MagicMock())
    
    assert res["domain"] == "OUT_OF_SCOPE"
    assert res["domain_confidence"] == 1.0
    assert res["reason"] == "classification_error"

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
@patch("graph.hybrid_retriever.hybrid_search")
async def test_retrieve_temporal(mock_search, mock_ainvoke):
    mock_ainvoke.return_value = QueryTypeClassification(type="temporal", confidence=0.9)
    doc = Document(page_content="temporal chunk")
    mock_search.return_value = [doc]

    state = {"question": "What is the release date of GPT-6?"}
    res = await retrieve(state, MagicMock())

    assert res["query_type"] == "temporal"
    assert res["docs"] == [doc]
    assert res["agentic_turns"] == 0

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
@patch("graph.hybrid_retriever.hybrid_search")
async def test_retrieve_complex(mock_search, mock_ainvoke):
    mock_ainvoke.return_value = QueryTypeClassification(type="complex", confidence=0.9)
    doc = Document(page_content="complex chunk")
    mock_search.return_value = [doc]

    state = {"question": "complex question"}
    res = await retrieve(state, MagicMock())

    # Complex queries are flagged here; decomposition happens downstream
    # via route_by_retrieval_quality -> decompose_subqueries node.
    assert res["query_type"] == "complex"
    assert res["docs"] == [doc]
    assert res["agentic_turns"] == 0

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
@patch("graph.router.astream_text")
async def test_generate(mock_astream):
    async def _fake_stream(*args, **kwargs):
        yield "final generated "
        yield "answer payload"
    mock_astream.side_effect = _fake_stream

    state = {"question": "q", "refined_context": "valid context"}
    res = await generate(state, MagicMock())

    assert res["answer"] == "final generated answer payload"

@pytest.mark.anyio
@patch("graph.router.astream_text")
async def test_generate_fallback(mock_astream):
    async def _boom(*args, **kwargs):
        raise Exception("LLM generation error")
        yield  # pragma: no cover - makes this an async generator
    mock_astream.side_effect = _boom

    state = {"question": "q", "refined_context": "valid context"}
    res = await generate(state, MagicMock())

    assert res["answer"] == "Generation error fallback channel triggered."

@pytest.mark.anyio
async def test_fail_node():
    state_err = {"verdict": "UNSUPPORTED", "reason": "classification_error"}
    res_err = await fail_node(state_err)
    assert "temporarily unable to determine" in res_err["answer"]

    state = {"verdict": "AMBIGUOUS", "domain": "OUT_OF_SCOPE"}
    res = await fail_node(state)
    assert res["verdict"] == "AMBIGUOUS"
    assert "outside my supported AI domain" in res["answer"]
    
    state_future = {"reason": "future released"}
    res_future = await fail_node(state_future)
    assert res_future["verdict"] == "UNSUPPORTED"
    assert "future or unreleased AI horizons" in res_future["answer"]

@pytest.mark.anyio
@patch("graph.DDGS")
async def test_web_search_fallback(mock_ddgs_class):
    # Primary 'auto' backend dies; secondary 'html' backend recovers.
    mock_ddgs_inst = MagicMock()
    mock_ddgs_class.return_value.__enter__.return_value = mock_ddgs_inst
    mock_ddgs_inst.text.side_effect = [
        Exception("primary backend rate limit"),
        [{"title": "fallback title", "body": "fallback body", "href": ""}],
    ]

    results = await web_search_docs("query")

    assert len(results) == 1
    assert "fallback title" in results[0].page_content
    assert "fallback body" in results[0].page_content

@pytest.mark.anyio
@patch("graph.web_search_docs")
async def test_web_search_temporal_recency(mock_web_docs):
    # Temporal-classified queries search with a recency window (verified via
    # the node passing timelimit through); factual queries search all time.
    doc = Document(page_content="web result")
    mock_web_docs.return_value = [doc]

    state = {"web_query": "search query", "query_type": "temporal"}
    res = await web_search(state)
    assert res["web_docs"] == [doc]
    _, kwargs = mock_web_docs.call_args
    assert kwargs.get("timelimit") == "m"

    mock_web_docs.reset_mock()
    state = {"web_query": "search query", "query_type": "factual"}
    await web_search(state)
    _, kwargs = mock_web_docs.call_args
    assert kwargs.get("timelimit") == ""

def test_web_cache_key_includes_timelimit():
    # Regression: the cache key ignored timelimit, so a temporal query cached
    # under a recency window was served for an identical all-time query.
    # EVALUATION.md 8.6.
    import graph as graph_mod

    assert graph_mod._cache_key("what is x", "") != graph_mod._cache_key("what is x", "m")
    assert graph_mod._cache_key("what is x", "m") == graph_mod._cache_key("  WHAT   IS   x ", "m")

def test_web_cache_does_not_cross_contaminate_timelimit():
    import graph as graph_mod

    monthly = [Document(page_content="recency-windowed result")]
    all_time = [Document(page_content="all-time result")]
    graph_mod._search_cache.clear()
    try:
        graph_mod._cache_set("shared query", monthly, "m")
        graph_mod._cache_set("shared query", all_time, "")
        assert graph_mod._cache_get("shared query", "m") is monthly
        assert graph_mod._cache_get("shared query", "") is all_time
    finally:
        graph_mod._search_cache.clear()

@pytest.mark.anyio
async def test_fetch_page_text_applies_char_cap():
    # Regression: char_cap was accepted and discarded, so config.web_page_chars
    # was dead config and full pages entered the context (~8.7k tokens per
    # search measured). EVALUATION.md 8.6.
    import graph as graph_mod

    long_html = "<html><body>" + ("filler text about pooling. " * 500) + "</body></html>"

    class _Resp:
        text = long_html

        def raise_for_status(self):
            return None

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            return _Resp()

    original = graph_mod.httpx.AsyncClient
    graph_mod.httpx.AsyncClient = _Client
    try:
        text = await graph_mod._fetch_page_text("http://example.test", 1500)
    finally:
        graph_mod.httpx.AsyncClient = original

    assert len(text) <= 1500, f"char_cap not applied: got {len(text)} chars"

@pytest.mark.anyio
async def test_fetch_page_text_under_cap_is_untouched():
    import graph as graph_mod

    short_html = "<html><body>short page</body></html>"

    class _Resp:
        text = short_html

        def raise_for_status(self):
            return None

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            return _Resp()

    original = graph_mod.httpx.AsyncClient
    graph_mod.httpx.AsyncClient = _Client
    try:
        text = await graph_mod._fetch_page_text("http://example.test", 1500)
    finally:
        graph_mod.httpx.AsyncClient = original

    assert "short page" in text

def test_routes():
    assert route_by_domain({"domain": "OUT_OF_SCOPE"}) == "out_of_domain"
    assert route_by_domain({"domain": "AI_THEORY"}) == "in_domain"

    assert route_by_retrieval_quality({"verdict": "UNSUPPORTED"}) == "fail"
    assert route_by_retrieval_quality({"query_type": "complex"}) == "decompose_subqueries"
    assert route_by_retrieval_quality({"query_type": "factual"}) == "eval_each_doc"

    assert route_agentic_turn({"agentic_turns": 0, "subqueries": ["a", "b"]}) == "execute_agentic_turn"
    assert route_agentic_turn({"agentic_turns": 2, "subqueries": ["a", "b"]}) == "eval_each_doc"

    assert route_by_evaluation_verdict({"verdict": "CORRECT"}) == "refine"
    assert route_by_evaluation_verdict({"verdict": "AMBIGUOUS"}) == "rewrite_query"
    # INCORRECT triggers the corrective web-search fallback, not a hard fail
    assert route_by_evaluation_verdict({"verdict": "INCORRECT"}) == "rewrite_query"

def test_app_compiles():
    assert app is not None
    assert hasattr(app, "ainvoke")
    assert callable(app.ainvoke)


# --- synthesis configuration (EVALUATION.md 8.9) ----------------------------

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_refine_skips_llm_when_disabled(mock_ainvoke):
    # refine_enabled defaults to False because abstractive refinement compressed
    # context to a median of 6% and dropped 20.2% of required facts. The path
    # must return the raw context AND make no LLM call, since that is where the
    # cost saving comes from.
    import graph as graph_mod
    from config import config as settings

    original = settings.refine_enabled
    settings.refine_enabled = False
    try:
        doc = Document(page_content="Alpha fact one. Beta fact two. Gamma fact three.")
        state = {"question": "q", "good_docs": [doc], "web_docs": []}
        res = await refine(state, MagicMock())
        assert "Alpha fact one" in res["refined_context"]
        assert mock_ainvoke.call_count == 0, "disabled refine must not call the LLM"
    finally:
        settings.refine_enabled = original

@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_refine_calls_llm_when_enabled(mock_ainvoke):
    import graph as graph_mod
    from config import config as settings

    original = settings.refine_enabled
    settings.refine_enabled = True
    try:
        mock_ainvoke.return_value = BatchedSentenceFilter(kept_sentences=["Kept sentence."])
        doc = Document(page_content="A long sentence that passes the filters entirely.")
        state = {"question": "q", "good_docs": [doc], "web_docs": []}
        res = await refine(state, MagicMock())
        assert mock_ainvoke.call_count == 1
        assert "Kept sentence" in res["refined_context"]
    finally:
        settings.refine_enabled = original

@pytest.mark.anyio
async def test_generate_uses_enumerate_prompt_by_default():
    from config import config as settings

    assert settings.final_prompt_style == "enumerate", (
        "the measured configuration requires the enumerate prompt by default"
    )
    import graph as graph_mod
    assert set(graph_mod.enumerate_answer_prompt.input_variables) == {"question", "refined_context"}


@pytest.mark.anyio
@patch("graph.router.ainvoke_prompt")
async def test_refine_survives_missing_config_flag(mock_ainvoke):
    # config.py is gitignored, so a deployment can carry an older copy with
    # none of the synthesis flags. graph.py must fall back to the MEASURED
    # defaults rather than raising AttributeError on the request path.
    from config import config as settings

    had = hasattr(settings, "refine_enabled")
    original = getattr(settings, "refine_enabled", None)
    if had:
        delattr(settings, "refine_enabled")
    try:
        doc = Document(page_content="Alpha fact. Beta fact.")
        res = await refine({"question": "q", "good_docs": [doc], "web_docs": []}, MagicMock())
        assert "Alpha fact" in res["refined_context"]
        assert mock_ainvoke.call_count == 0
    finally:
        if had:
            settings.refine_enabled = original


def test_stage_policy_defaults_to_4o_mini():
    # Owner decision 2026-09-27: production runs aicredits:openai/gpt-4o-mini.
    # These defaults previously read groq:qwen/qwen3.8-27b, so every quality number
    # in the project was measured on a model the system did not ship with, and the
    # Groq key was expired (401), so the graph could not run at all.
    from policy import DEFAULT_STAGE_MODEL, WORKFLOW_POLICY

    assert DEFAULT_STAGE_MODEL == "aicredits:openai/gpt-4o-mini"
    for stage, model in WORKFLOW_POLICY.items():
        assert model == "aicredits:openai/gpt-4o-mini", f"{stage} drifted to {model}"


def test_fact_preservation_prompt_is_registered():
    # Owner-supplied prompt targeting the measured omission pattern: 23 perfect /
    # 19 acceptable at a 0.0000 contradiction rate means detail is being dropped,
    # not fabricated. Must be selectable and must not fall back to the terse
    # prompt, which is the one that drops it.
    import graph as graph_mod
    from config import config as settings

    for style in ("concise", "enumerate", "fact_preservation", "fact_preservation_slim", "evidence_bound"):
        assert style in graph_mod.ANSWER_PROMPTS, f"{style} not registered"
    body = graph_mod.fact_preservation_prompt.messages[0].prompt.template
    for required in ("equations", "numerical values", "named methods",
                     "parameter counts", "complexity statements", "Do not invent"):
        assert required in body, f"fact-preservation prompt is missing {required!r}"
    assert set(graph_mod.fact_preservation_prompt.input_variables) == {"question", "refined_context"}
