import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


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
    llm_model: str = "llama-3.1-8b-instant"
    llm_temperature: float = 0.0
    llm_model_pool: tuple[str, ...] = ()


config = Config()


def _parse_model_pool(default_model: str) -> tuple[str, ...]:
    raw = os.getenv("GROQ_MODEL_POOL", "").strip()
    if raw:
        models = tuple(m.strip() for m in raw.split(",") if m.strip())
        if models:
            return models
    return (default_model,)


if not config.llm_model_pool:
    config.llm_model_pool = _parse_model_pool(config.llm_model)
