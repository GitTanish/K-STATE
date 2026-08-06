import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Central Observability Configurations
os.environ['LANGCHAIN_PROJECT'] = 'K-state'
os.environ['LANGCHAIN_TRACING_V2'] = os.getenv('LANGCHAIN_TRACING_V2', 'false')
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY', '')


@dataclass
class Config:
    upper_th: float = 0.7
    lower_th: float = 0.1

    top_k: int = 4
    hybrid_candidates: int = 60

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    cache_ttl_hot: int = 3600
    cache_ttl_warm: int = 86400
    cache_ttl_cold: int = 604800

    max_agentic_turns: int = 3

    faiss_persist_dir: str = "./faiss_index"
    bm25_persist_path: str = "./bm25_index.pkl"
    chunks_persist_path: str = "./chunks.pkl"
    books_dir: str = "books"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_temperature: float = 0.0
    eval_page_window: int = 2

    domain_name: str = os.getenv("KSTATE_DOMAIN_NAME", "Machine Learning & AI")
    domain_scope: str = os.getenv(
        "KSTATE_DOMAIN_SCOPE", 
        "AI theory, algorithms, software frameworks, vector databases, deployment systems, and hardware acceleration."
    )


config = Config()
