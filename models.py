from typing import List, Optional, TypedDict, Literal
from pydantic import BaseModel
from langchain_core.documents import Document

# Concurrency Primitive Bound: Not applicable (pure data structures, 0 concurrent operations).
# Loop Iteration Audit: Not applicable (no iterative processing logic present).

class State(TypedDict, total=False):
    """Represents the complete incremental state machine data schema.

    Setting total=False allows individual nodes to update subset fields
    without requiring all fields to be populated at START.
    """
    question: str
    query_type: Literal["factual", "complex", "temporal", ""]  # Supports empty initial state
    query_confidence: float
    domain: Literal["in_domain", "out_of_domain", ""]  # Required for check_domain_scope state retention
    domain_confidence: float  # Required for high-confidence threshold gates in route_by_domain
    retrieval_route: Literal["sparse", "dense", "hybrid", "web", ""]
    docs: List[Document]
    good_docs: List[Document]
    verdict: Literal["CORRECT", "AMBIGUOUS", "INCORRECT", ""]  # Strict tracking of context quality
    reason: str
    upper_th: float
    lower_th: float
    strips: List[str]
    kept_strips: List[str]
    refined_context: str  # Pruned dead refined_strips field to eliminate unused channels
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
    verdict: Literal["CORRECT", "AMBIGUOUS", "INCORRECT"]  # Enforces strict API serialization limits
    reason: str
    agentic_turns: int
    cached: bool
    latency_ms: float
    tokens_used: Optional[int] = None