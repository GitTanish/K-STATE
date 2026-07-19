import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import List

from ddgs import DDGS
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from config import config
from evaluation.router_optimizer import RouterOptimizer
from model_router import ModelRouter
from models import State
from retrieval import AgenticSearchLoop, HybridRetriever, load_vector_store

logger = logging.getLogger("k_state.graph")

embeddings = HuggingFaceEmbeddings(
    model_name=config.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vector_store, all_chunks, bm25 = load_vector_store(embeddings)
hybrid_retriever = HybridRetriever(vector_store, all_chunks, bm25)

llm_router = ModelRouter(config.llm_model_pool, temperature=config.llm_temperature)
router_optimizer = RouterOptimizer()

search_wrapper = DuckDuckGoSearchAPIWrapper(
    max_results=5,
    region="wt-wt",
    safesearch="moderate",
    time="m",
    backend="api",
)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def web_search_docs(query: str) -> List[Document]:
    try:
        raw_results = search_wrapper.results(query, num_results=5)
        web_docs: List[Document] = []
        for r in raw_results:
            title = r.get("title", "N/A")
            url = r.get("link", "N/A")
            snippet = r.get("snippet", "No content available")
            formatted_content = f"[SOURCE: {title}]\n{url}\n\n{snippet}"
            web_docs.append(
                Document(
                    page_content=formatted_content,
                    metadata={
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                        "source": "duckduckgo",
                        "original_query": query,
                        "rewritten_query": query,
                    },
                )
            )
        if web_docs:
            return web_docs
        raise RuntimeError("DuckDuckGo API returned zero results")
    except Exception:
        web_docs = []
        with DDGS() as ddgs:
            results = ddgs.text(
                query,
                region="wt-wt",
                safesearch="moderate",
                max_results=5,
            )
            for r in results:
                title = r.get("title", "N/A")
                url = r.get("href", "N/A")
                snippet = r.get("body", "No content available")
                formatted_content = (
                    f"TITLE: {title}\n"
                    f"SOURCE: {url}\n"
                    f"CONTENT: {snippet}"
                )
                web_docs.append(
                    Document(
                        page_content=formatted_content,
                        metadata={
                            "title": title,
                            "url": url,
                            "snippet": snippet,
                            "source": "duckduckgo",
                            "original_query": query,
                            "rewritten_query": query,
                            "fallback": True,
                        },
                    )
                )
        return web_docs


agentic_search_loop = AgenticSearchLoop(
    hybrid_retriever=hybrid_retriever,
    web_search_func=web_search_docs,
    llm_router=llm_router,
    max_turns=config.max_agentic_turns,
)


class DocEvalScore(BaseModel):
    score: float
    reason: str


CALIBRATION_EXAMPLES = (
    "CALIBRATION EXAMPLES:\n"
    "Q: What is batch normalization?\n"
    "Chunk: Batch normalization normalizes layer inputs by re-centering and re-scaling...\n"
    "Expected score: 0.95\n\n"
    "Q: What is attention?\n"
    "Chunk: Attention mechanisms allow models to focus on relevant parts of the input...\n"
    "Expected score: 0.90"
)


doc_eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n\n"
            "SCORING GUIDELINES:\n"
            "- 0.9-1.0: Chunk directly and completely answers the question\n"
            "- 0.7-0.9: Chunk contains most of the answer\n"
            "- 0.5-0.7: Chunk is somewhat related but missing key info\n"
            "- 0.3-0.5: Chunk is tangentially related at best\n"
            "- 0.1-0.3: Chunk mentions related terms but does not answer\n"
            "- 0.0-0.1: Chunk is irrelevant OR question asks about future events\n\n"
            "CRITICAL RULES:\n"
            "1. If the question asks about future events (2025+, upcoming, future, next year), score MAXIMUM 0.1\n"
            "2. If the question asks about events that have not happened yet, score 0.0\n"
            "3. If the chunk is about a different topic entirely, score 0.0\n"
            "4. Be conservative with high scores. When in doubt, score lower.\n\n"
            f"{CALIBRATION_EXAMPLES}\n\n"
            "Return JSON only: {{\"score\": float, \"reason\": \"string\"}}",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)


def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) >= 25]


class KeepOrDrop(BaseModel):
    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that decides whether to keep or drop a sentence based on its relevance to the question.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)


class WebQuery(BaseModel):
    query: str


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6-14 words).\n"
            "- If the question implies recency (e.g., recent/latest/last week/last month), add a constraint like (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)


answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Synthesize a concise summary from the context.\n"
            "If the context contains multiple news items, group them by theme.\n"
            "If the context is empty or insufficient, say: 'I don't know based on the provided books.'",
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}"),
    ]
)


class QueryType(BaseModel):
    type: str
    confidence: float


query_type_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Classify the question as one of: factual, complex, temporal.\n"
            "- factual: direct fact lookup or definition\n"
            "- complex: requires multiple steps or synthesis\n"
            "- temporal: time-sensitive, recent, latest, or current events\n"
            "Return JSON with: type, confidence (0.0-1.0).",
        ),
        ("human", "Question: {question}"),
    ]
)


class DomainClassification(BaseModel):
    domain: str
    confidence: float


domain_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Evaluate if the user's core question maps to standard machine learning, "
            "deep learning, data science, or pattern recognition textbook literature domains.\n"
            "Return JSON only: {{\"domain\": \"in_domain|out_of_domain\", \"confidence\": 0.0-1.0}}",
        ),
        ("human", "Question: {question}"),
    ]
)


def check_domain_scope(state: State) -> State:
    try:
        result = llm_router.invoke_prompt(
            domain_prompt,
            {"question": state["question"]},
            structured_model=DomainClassification,
        )
        domain_val = result.domain if result.domain in {"in_domain", "out_of_domain"} else "out_of_domain"
        return {
            **state,
            "domain": domain_val,
            "domain_confidence": result.confidence,
        }
    except Exception:
        # Fail CLOSED, not open: route_by_domain only rejects when
        # domain == "out_of_domain" AND confidence > 0.90. A previous
        # confidence of 0.0 here meant a classifier failure silently
        # let every query through as if it were in-domain. Use a
        # confidence above the rejection threshold so a classification
        # failure is treated conservatively (reject) rather than
        # permissively (allow).
        #
        # exc_info=True (not the generic message alone) so the actual
        # underlying error is visible in logs -- e.g. structured-output
        # parsing failure, router/model outage, timeout, etc. Without
        # this, every classification failure looks identical regardless
        # of cause, which is what let this go unnoticed while the
        # fail-open bug was masking it.
        logger.warning("Domain classification failed; defaulting to out_of_domain (fail-closed)", exc_info=True)
        return {
            **state,
            "domain": "out_of_domain",
            "domain_confidence": 1.0,
        }


def classify_query(question: str) -> QueryType:
    try:
        result = llm_router.invoke_prompt(
            query_type_prompt,
            {"question": question},
            structured_model=QueryType,
        )
        if result.type not in {"factual", "complex", "temporal"}:
            return QueryType(type="complex", confidence=0.5)
        return result
    except Exception:
        return QueryType(type="complex", confidence=0.5)


def is_future_event(question: str) -> bool:
    q = question.lower()
    if "gpt-5" in q or "gpt5" in q:
        return True

    future_indicators = [
        "upcoming",
        "future",
        "next year",
        "will be",
        "hasn't been released",
        "latest",
        "newest",
        "just released",
        "super bowl",
        "world cup",
        "olympics",
    ]

    if any(indicator in q for indicator in future_indicators):
        return True

    future_years = re.findall(r"20(2[5-9]|3[0-9])", q)
    return bool(future_years)


def force_incorrect_if_future(state: State) -> State:
    if is_future_event(state["question"]):
        return {
            **state,
            "verdict": "INCORRECT",
            "reason": "Question about future/unreleased event - cannot answer",
            "answer": "This question appears to be outside the scope of the indexed knowledge base.",
            "good_docs": [],
            "doc_scores": [0.0, 0.0, 0.0, 0.0],
        }
    return state


def retrieve(state: State) -> State:
    q = state["question"]
    classification = classify_query(q)
    query_type = classification.type

    if query_type == "temporal":
        web_docs = web_search_docs(q)
        return {
            **state,
            "query_type": query_type,
            "query_confidence": classification.confidence,
            "retrieval_route": "web",
            "docs": [],
            "web_docs": web_docs,
            "verdict": "AMBIGUOUS" if web_docs else "INCORRECT",
            "reason": "Temporal query routed directly to web-first retrieval assets",
            "agentic_turns": 0,
            "agentic_context": "",
            "subqueries": [],
        }

    route = router_optimizer.route_retriever(q, query_type)
    if route == "sparse":
        initial_docs = hybrid_retriever.sparse_search(q)
    elif route == "dense":
        initial_docs = hybrid_retriever.dense_search(q)
    else:
        initial_docs = hybrid_retriever.hybrid_search(q)

    if query_type == "complex":
        agentic_result = agentic_search_loop.agentic_search_sync(q, initial_docs)
        return {
            **state,
            "query_type": query_type,
            "query_confidence": classification.confidence,
            "retrieval_route": route,
            "docs": agentic_result["all_docs"],
            "agentic_turns": agentic_result["turns"],
            "agentic_context": agentic_result["context"],
            "subqueries": agentic_result["subqueries"],
        }

    return {
        **state,
        "query_type": query_type,
        "query_confidence": classification.confidence,
        "retrieval_route": route,
        "docs": initial_docs,
        "agentic_turns": 0,
        "agentic_context": "",
        "subqueries": [],
    }


def eval_each_doc_node(state: State) -> State:
    q = state["question"]
    docs_to_eval = state.get("docs", [])

    if not docs_to_eval:
        result = {
            **state,
            "good_docs": [],
            "doc_scores": [],
            "verdict": "INCORRECT",
            "reason": "No document chunks provided for context evaluation.",
        }
        log_evaluator_calibration(result)
        return result

    thresholds = router_optimizer.adaptive_threshold(q, [])
    upper_th = thresholds["upper_th"]
    lower_th = thresholds["lower_th"]

    scores: List[float] = []
    good: List[Document] = []
    for d in docs_to_eval:
        raw = llm_router.invoke_text(
            doc_eval_prompt,
            {"question": q, "chunk": d.page_content},
        )
        try:
            data = json.loads(raw)
            score = float(data.get("score", 0.0))
        except Exception:
            score = 0.0

        scores.append(score)
        if score > lower_th:
            good.append(d)

    result = {
        **state,
        "good_docs": good,
        "doc_scores": scores,
        "upper_th": upper_th,
        "lower_th": lower_th,
    }

    log_evaluator_calibration(result)

    if any(s > upper_th for s in scores):
        result["verdict"] = "CORRECT"
        result["reason"] = f"At least one retrieved chunk scored > {upper_th}."
        return result

    if all(s < lower_th for s in scores):
        result["verdict"] = "INCORRECT"
        result["good_docs"] = []
        result["reason"] = f"All retrieved chunks scored < {lower_th}."
        return result

    result["verdict"] = "AMBIGUOUS"
    result["reason"] = f"Some chunks scored above {lower_th} but none reached {upper_th}."
    return result


def log_evaluator_calibration(state: State) -> None:
    scores = state.get("doc_scores", [])
    if not scores:
        return

    calibration_log = Path("metrics/calibration.jsonl")
    calibration_log.parent.mkdir(exist_ok=True)

    entry = {
        "timestamp": datetime.now().isoformat(),
        "question": state.get("question", ""),
        "max_score": max(scores),
        "min_score": min(scores),
        "scores": scores,
        "verdict": state.get("verdict", ""),
    }

    with open(calibration_log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")

    question = state.get("question", "").lower()
    if "batch normalization" in question and max(scores) < 0.7:
        logger.warning("Basic ML question scored low; check index quality")


def rewrite_query_node(state: State) -> State:
    raw = llm_router.invoke_text(rewrite_prompt, {"question": state["question"]})
    try:
        data = json.loads(raw)
        query = str(data.get("query", "")).strip()
    except Exception:
        query = ""
    return {**state, "web_query": query or state["question"]}


def refine(state: State) -> State:
    agentic_ctx = state.get("agentic_context", "")

    if state.get("query_type") == "complex" and agentic_ctx:
        context = agentic_ctx.strip()
    elif state.get("verdict") == "CORRECT":
        source_docs = state.get("good_docs", [])
        context = "\n\n".join(d.page_content for d in source_docs).strip()
    else:
        source_docs = state.get("web_docs", [])
        if state.get("verdict") == "AMBIGUOUS":
            source_docs = state.get("good_docs", []) + state.get("web_docs", [])
        context = "\n\n".join(d.page_content for d in source_docs).strip()

    if not context:
        return {
            **state,
            "strips": [],
            "kept_strips": [],
            "refined_context": "",
        }

    strips = decompose_to_sentences(context)
    kept: List[str] = []
    for s in strips:
        try:
            result = llm_router.invoke_prompt(
                filter_prompt,
                {"question": state["question"], "sentence": s},
                structured_model=KeepOrDrop,
            )
            if result.keep:
                kept.append(s)
        except Exception:
            kept.append(s)

    refined_context = "\n".join(kept).strip() or "\n".join(strips).strip()

    return {
        **state,
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }


def web_search(state: State) -> State:
    question = state.get("web_query") or state["question"]
    web_docs = web_search_docs(question)

    return {
        **state,
        "web_docs": web_docs,
        "verdict": "AMBIGUOUS" if web_docs else "INCORRECT",
        "reason": "Web results added to execution context" if web_docs else "Search returned zero results",
    }


def generate(state: State) -> State:
    refined = state.get("refined_context", "")
    if not refined:
        return {
            "answer": "This question appears to be outside the scope of the indexed knowledge base.",
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    out = llm_router.invoke_response(
        answer_prompt,
        {"question": state["question"], "refined_context": refined},
    )
    metadata = getattr(out, "response_metadata", {}) or {}
    usage = metadata.get("usage", {}) if isinstance(metadata, dict) else {}
    total_tokens = int(usage.get("total_tokens", 0) or 0)
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)

    return {
        "answer": out.content,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def fail_node(state: State) -> State:
    # `fail` is reached from two paths: the domain gate (out_of_domain,
    # which never sets `verdict`) and force_incorrect_if_future (which
    # already sets verdict="INCORRECT"). QueryResponse.verdict is a strict
    # Literal["CORRECT", "AMBIGUOUS", "INCORRECT"] with no empty-string
    # member, so any terminal state reaching END must have a valid verdict
    # or response serialization will raise a validation error. Default to
    # "INCORRECT" only if nothing upstream already set it.
    return {
        **state,
        "verdict": state.get("verdict") or "INCORRECT",
        "reason": state.get("reason") or "Question rejected as out-of-domain before context evaluation.",
        "answer": "This question appears to be outside the scope of the indexed knowledge base.",
    }


def route_by_domain(state: State) -> str:
    """Gates out-of-domain queries when the classifier maintains high certainty thresholds (>0.90)."""
    if state.get("domain") == "out_of_domain" and state.get("domain_confidence", 0.0) > 0.90:
        return "out_of_domain"
    return "in_domain"


def route_after_retrieval(state: State) -> str:
    """Branches temporal and agentic-complex paths away from the per-document
    evaluator to optimize latency and avoid discarded LLM calls.

    - temporal queries with no web results short-circuit straight to `fail`,
      matching how domain/future rejections are handled, instead of silently
      falling through to `refine`/`generate` with an empty context.
    - complex queries that already produced non-empty agentic context skip
      `eval_each_doc`/`rewrite_query`/`web_search` entirely, since `refine()`
      always prefers `agentic_context` over anything those nodes would
      produce for a complex query. Running them was pure wasted LLM/network
      work whose output was thrown away. If the agentic loop produced no
      context (e.g. it failed or found nothing), we still fall through to
      `eval_each_doc` as a fallback scoring path.
    """
    if state.get("query_type") == "temporal":
        if state.get("verdict") == "INCORRECT":
            return "fail"
        return "refine"
    if state.get("query_type") == "complex" and state.get("agentic_context"):
        return "refine"
    return "eval_each_doc"


def route_after_eval(state: State) -> str:
    """Decides operational control actions strictly based on context evaluation states."""
    if state.get("verdict") == "CORRECT":
        return "refine"
    return "rewrite_query"


def build_graph():
    g = StateGraph(State)
    g.add_node("check_domain_scope", check_domain_scope)
    g.add_node("force_incorrect", force_incorrect_if_future)
    g.add_node("retrieve", retrieve)
    g.add_node("eval_each_doc", eval_each_doc_node)
    g.add_node("rewrite_query", rewrite_query_node)
    g.add_node("refine", refine)
    g.add_node("generate", generate)
    g.add_node("fail", fail_node)
    g.add_node("web_search", web_search)

    g.add_edge(START, "check_domain_scope")
    g.add_conditional_edges(
        "check_domain_scope",
        route_by_domain,
        {
            "out_of_domain": "fail",
            "in_domain": "force_incorrect",
        },
    )

    g.add_conditional_edges(
        "force_incorrect",
        lambda state: "end" if state.get("verdict") == "INCORRECT" else "retrieve",
        {
            "end": END,
            "retrieve": "retrieve",
        },
    )

    g.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "eval_each_doc": "eval_each_doc",
            "refine": "refine",
            "fail": "fail",
        },
    )

    g.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {
            "refine": "refine",
            "rewrite_query": "rewrite_query",
        },
    )
    g.add_edge("rewrite_query", "web_search")
    g.add_edge("refine", "generate")
    g.add_edge("web_search", "refine")
    g.add_edge("generate", END)
    g.add_edge("fail", END)

    return g.compile()


app = build_graph()


def build_initial_state(question: str) -> State:
    return {
        "question": question,
        "query_type": "",  # Empty initial string proxy variant mirrors non-classified reality
        "query_confidence": 0.0,
        "domain": "",
        "domain_confidence": 0.0,
        "retrieval_route": "",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "upper_th": config.upper_th,
        "lower_th": config.lower_th,
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        # NOTE: "refined_strips" was previously initialized here but no node
        # in this graph ever reads or writes it (refine() only produces
        # "strips", "kept_strips", and "refined_context"). Removed as dead
        # state. If models.State still declares this field, it can be
        # dropped there too, or re-added here if a consumer outside this
        # file depends on it.
        "web_docs": [],
        "web_query": "",
        "answer": "",
        "agentic_turns": 0,
        "agentic_context": "",
        "subqueries": [],
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "doc_scores": [],
    }