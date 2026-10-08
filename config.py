import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Central Observability Configurations
# Do NOT overwrite these with literals. This block previously forced
# LANGCHAIN_PROJECT='K-state' AFTER load_dotenv(), so an operator's .env project
# name was silently discarded on every run (traces split across 'K-state' and
# whatever .env said) and the configured endpoint was never read at all.
# Defaults only; .env wins.
os.environ.setdefault('LANGCHAIN_PROJECT', 'K-state')
os.environ['LANGCHAIN_TRACING_V2'] = os.getenv('LANGCHAIN_TRACING_V2', 'false')
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY', '')
# LangSmith SaaS is the default endpoint; self-hosted needs this set in .env.
os.environ.setdefault('LANGCHAIN_ENDPOINT', os.getenv('LANGCHAIN_ENDPOINT', 'https://api.smith.langchain.com'))


@dataclass
class Config:
    upper_th: float = 0.7
    lower_th: float = 0.1

    top_k: int = 4
    hybrid_candidates: int = 60
    # Cap on chunks formatted into the batched doc-grading prompt. RRF fusion
    # still retrieves `hybrid_candidates`, but only the top-N survive into the
    # LLM payload - keeps a single grading call within tight TPM budgets.
    doc_grade_top_n: int = 12
    # Character budget for the grading payload - chunk sizes vary by ingestion
    # backend (pymupdf_md sections are fatter than pypdf slices), so a hard
    # count cap alone let requests exceed tight TPM pools (observed 11.4k).
    doc_grade_char_budget: int = 22000

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    cache_ttl_hot: int = 3600
    cache_ttl_warm: int = 86400
    cache_ttl_cold: int = 604800

    max_agentic_turns: int = 3
    # Deduped ceiling on documents accumulated across agentic subquery turns;
    # prevents unbounded context growth feeding downstream prompts.
    max_agentic_docs: int = 30
    # Hard character ceiling on refined_context handed to the FINAL stage
    # (~16k chars ~= 4k tokens) so synthesis stays inside tight TPM budgets.
    max_refined_chars: int = 16000

    # --- Synthesis configuration (measured 2026-09-26, see EVALUATION.md 8.9) ---
    # Abstractive sentence-filtering refinement compressed the retrieved context
    # to a median of 6% of its original length and dropped 20.2% of required
    # facts before generation ever saw them. Disabling it is both CHEAPER and
    # BETTER at matched context size, because it removes an entire LLM call.
    # Measured per query at k=10: 2,471 -> 2,166 tokens (no-refine) or 2,348
    # (no-refine + enumerate), with full-fact coverage 0.4545 -> 0.6136 / 0.6818.
    # Flip to True to restore the old summarising behaviour in one edit.
    refine_enabled: bool = os.getenv("KSTATE_REFINE", "0") == "1"
    # "concise" = the original synthesis prompt. "enumerate" = demand explicit
    # coverage of every part of the question. The two interact: enumerate HURTS
    # when the context is compressed, and helps once it is not.
    final_prompt_style: str = os.getenv("KSTATE_FINAL_PROMPT", "enumerate")

    # Web search budget (efficiency-first): snippets are the cheap base layer,
    # only the top-N result pages get fetched, each capped, so an entire web
    # merge costs roughly one local chunk-batch of tokens.
    web_max_results: int = 5
    web_fetch_top_pages: int = 3
    web_page_chars: int = 1500
    web_timeout_s: int = 10
    web_cache_ttl_s: int = 3600

    faiss_persist_dir: str = "./faiss_index"
    bm25_persist_path: str = "./bm25_index.pkl"
    chunks_persist_path: str = "./chunks.pkl"
    books_dir: str = "books"

    # Ingestion backend: "pypdf" (legacy PyPDFLoader) or "pymupdf_md"
    # (PyMuPDF4LLM markdown + heading-aware section chunking).
    # Cutover 2026-08-22: pymupdf_md bake-off won decisively
    # (R@3+ = 100%, MRR .924 vs .506) - see DECISION.md D-030.
    ingest_backend: str = "pymupdf_md"

    # LangGraph thread persistence: makes thread_id real across requests and
    # process restarts. Single-file SQLite; swap for Postgres at scale-out.
    checkpoint_db_path: str = "./kstate_checkpoints.sqlite"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_temperature: float = 0.0
    eval_page_window: int = 2

    # Stage-level LLM response cache (content-addressed, disk-backed).
    # Keys hash stage + model matrix + messages + schema, so any upstream
    # change misses naturally and no TTL is required. Set KSTATE_STAGE_CACHE=0
    # to force live calls (e.g. measuring true provider latency).
    stage_cache_enabled: bool = os.getenv("KSTATE_STAGE_CACHE", "1") == "1"
    stage_cache_dir: str = "./metrics/stage_cache"

    # Pacing ceilings in requests-per-minute, applied BEFORE the request so a
    # single-key provider never discovers its ceiling through 429s. Set a
    # provider's value below its documented limit to leave burst headroom
    # (NVIDIA NIM free tier is 40 RPM; default to 30).
    # Format: "provider=rpm,provider=rpm". Unlisted providers are unthrottled.
    provider_rpm: str = os.getenv("KSTATE_PROVIDER_RPM", "nvidia=30")

    domain_name: str = os.getenv("KSTATE_DOMAIN_NAME", "Machine Learning & AI")
    domain_scope: str = os.getenv(
        "KSTATE_DOMAIN_SCOPE", 
        "AI theory, algorithms, software frameworks, vector databases, deployment systems, and hardware acceleration."
    )


config = Config()
