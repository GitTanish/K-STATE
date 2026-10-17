from typing import List, Optional, TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_core.documents import Document

class State(TypedDict, total=False):
    """Represents the complete incremental state machine data schema."""
    question: str
    query_type: Literal["factual", "complex", "temporal", ""]
    query_confidence: float
    domain: Literal["AI_THEORY", "AI_INFRASTRUCTURE", "OUT_OF_SCOPE", ""]
    domain_confidence: float
    retrieval_route: Literal["sparse", "dense", "hybrid", "web", ""]
    docs: List[Document]
    good_docs: List[Document]
    verdict: Literal["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED", ""]
    reason: str
    upper_th: float
    lower_th: float
    refined_context: str
    web_docs: List[Document]
    web_query: str
    answer: str
    agentic_turns: int
    max_turns: Optional[int]
    agentic_context: str
    subqueries: List[str]
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    doc_scores: List[float]
    retrieval_confidence: float
    grader_certainty: float
    gate_noul: Optional[float]
    gate_state_sha256: str
    gate_detail: dict
    answer_valid: bool


# --- FastAPI Request/Response Enforcements ---

class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    use_cache: bool = True
    # Per-request overrides. None means "use the server config default", so an
    # omitted field is behaviourally identical to the pre-override endpoints.
    max_turns: Optional[int] = Field(None, ge=1, le=20)
    upper_th: Optional[float] = Field(None, ge=0.0, le=1.0)
    lower_th: Optional[float] = Field(None, ge=0.0, le=1.0)

class QueryResponse(BaseModel):
    question: str
    answer: str
    verdict: Literal["CORRECT", "AMBIGUOUS", "INCORRECT", "UNSUPPORTED"]
    reason: str
    agentic_turns: int
    cached: bool
    latency_ms: float
    tokens_used: Optional[int] = None


# --- Pydantic LLM Validation Schemas ---

class DomainClassification(BaseModel):
    """Gating classification schema for standard ML literature domain verification."""
    domain: Literal[
        "AI_THEORY",
        "AI_INFRASTRUCTURE",
        "OUT_OF_SCOPE"
    ]
    confidence: float = Field(..., ge=0.0, le=1.0)

class QueryTypeClassification(BaseModel):
    """Routes query logic pipelines by target complexity profile."""
    type: Literal["factual", "complex", "temporal"]
    confidence: float = Field(..., ge=0.0, le=1.0)

class WebSearchQuery(BaseModel):
    """Terse optimized query generated for web engine fallbacks."""
    query: str

class DecomposedSubqueries(BaseModel):
    """Deconstruction target schema for multi-turn agentic planning."""
    subqueries: List[str] = Field(..., description="List of 2-3 specific, searchable sub-questions.")

class ContextEvaluationStatus(BaseModel):
    """Agentic loop termination gate metadata check."""
    status: Literal["COMPLETE", "PARTIAL", "INSUFFICIENT"]
    missing: str = Field(..., description="Detailed description of what facts are missing.")
    confidence: float = Field(..., ge=0.0, le=1.0)


class FactVerdict(BaseModel):
    """Per-fact support judgement for the production abstention gate."""
    fact: str = Field(..., description="The required fact exactly as derived from the question.")
    supported: bool = Field(..., description="Does the supplied evidence state or entail this fact?")
    contradicted: bool = Field(..., description="Does the evidence state the opposite of this fact?")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in this fact's judgement.")
    reason: str = Field(..., max_length=120, description="Short justification, under 15 words.")


class FactSupportReport(BaseModel):
    """Evidence-set judgement used by the abstention rule ladder.

    The classification lexicon matches the D-050 interface so the same rule
    semantics apply whether the grader is the eval judge or the production model.
    """
    verdicts: List[FactVerdict]
    classification: Literal["SUFFICIENT", "INSUFFICIENT", "IRRELEVANT", "UNKNOWN", "CONTRADICTED"]
    answerable: bool = Field(..., description="Is the answerable-from-this-evidence answer, not support of absence?")
    certainty: float = Field(..., ge=0.0, le=1.0)


class RequiredFacts(BaseModel):
    """Atomic facts a question requires before an answer can be trusted.

    Derived at inference from the question alone. The abstention rules (router
    TR8/TR11) operate on these statements, so their quality bounds how well the
    production path can abstain; never populate this from dataset labels.
    """
    facts: List[str] = Field(
        ...,
        description=(
            "2-4 atomic, self-contained factual statements the answer must rest on. "
            "Each states what is being asked, not the answer. Include a negative "
            "requirement when the question asks for a specific value, record, or "
            "comparison."
        ),
    )


# --- Batched Performance Optimization Schemas ---

class SingleDocScore(BaseModel):
    """Individual relevance score tracking for a chunk index mapping."""
    index: int = Field(..., description="Zero-based index of the target document chunk.")
    score: float = Field(..., ge=0.0, le=1.0, description="Strict chunk relevance score.")
    reason: str = Field(..., description="Direct factual justification for the score assignment.")

class BatchedDocEval(BaseModel):
    """Batches all document chunk lookups into one LLM execution window."""
    evaluations: List[SingleDocScore]
    certainty: float = Field(
        0.75, ge=0.0, le=1.0,
        description="Grader's overall confidence in this batch of judgments."
    )

class BatchedSentenceFilter(BaseModel):
    """Batches sentence reduction to prevent row-by-row iteration bottlenecks."""
    kept_sentences: List[str] = Field(
        ..., 
        description="List of exact strings from the input sentence pool that are relevant to keep."
    )