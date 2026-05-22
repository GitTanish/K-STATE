from typing import List, Optional, TypedDict
from pydantic import BaseModel
from langchain_core.documents import Document


class State(TypedDict):
    question: str
    query_type: str
    query_confidence: float
    retrieval_route: str
    docs: List[Document]
    good_docs: List[Document]
    verdict: str
    reason: str
    upper_th: float
    lower_th: float
    strips: List[str]
    kept_strips: List[str]
    refined_context: str
    refined_strips: List[str]
    web_docs: List[Document]
    web_query: str
    answer: str
    agentic_turns: int
    agentic_context: str
    subqueries: List[str]
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    doc_scores: List[float]


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    use_cache: bool = True
    max_turns: Optional[int] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    verdict: str
    reason: str
    agentic_turns: int
    cached: bool
    latency_ms: float
    tokens_used: Optional[int] = None
